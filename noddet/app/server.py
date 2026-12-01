"""Browser GUI for nod detection (KCreg): upload or pick a video, run detection, review on a timeline,
adjust thresholds / people, download CSV and ELAN .eaf.

  uv run python -m noddet.app.server [--port 8765] [--host 127.0.0.1] [--data-dir work/app]

Then open http://localhost:8765 (from another machine: ssh -L 8765:localhost:8765 <server>).
Jobs run one at a time in a background thread; each job keeps its features and model output in
<data-dir>/jobs/<id>/, so re-thresholding and export are instant and jobs survive a restart.
"""
import argparse
import json
import mimetypes
import os
import queue
import re
import shutil
import threading
import time
import traceback
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlparse

import numpy as np
import torch

from . import export, pipeline

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


class App:
    def __init__(self, data_dir, device, model_dir, workers):
        self.data_dir, self.device, self.model_dir, self.workers = data_dir, device, model_dir, workers
        self.jobs_dir = os.path.join(data_dir, "jobs")
        self.upload_dir = os.path.join(data_dir, "uploads")
        os.makedirs(self.jobs_dir, exist_ok=True)
        os.makedirs(self.upload_dir, exist_ok=True)
        self.lock = threading.Lock()
        self.status = {}  # live status of queued / running jobs
        self.results = {}  # job id -> (meta, preds) cache
        self.models = None
        self.q = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()

    # ---- jobs ----
    def job_dir(self, jid):
        if not re.fullmatch(r"[0-9a-f]{12}", jid or ""):
            raise KeyError(jid)
        return os.path.join(self.jobs_dir, jid)

    def submit(self, video, opts):
        if not os.path.isfile(video):
            raise ValueError(f"no such file on the server: {video}")
        jid = uuid.uuid4().hex[:12]
        os.makedirs(self.job_dir(jid))
        info = dict(id=jid, video=os.path.abspath(video), name=os.path.basename(video), opts=opts,
                    created=time.strftime("%Y-%m-%d %H:%M:%S"), state="queued", stage="queued", progress=0.0)
        self._save(jid, info)
        with self.lock:
            self.status[jid] = info
        self.q.put(jid)
        return info

    def _save(self, jid, info):
        with open(os.path.join(self.job_dir(jid), "job.json"), "w") as f:
            json.dump(info, f, ensure_ascii=False, indent=1)

    def info(self, jid):
        with self.lock:
            if jid in self.status:
                return dict(self.status[jid])
        with open(os.path.join(self.job_dir(jid), "job.json")) as f:
            return json.load(f)

    def list_jobs(self):
        out = []
        for jid in os.listdir(self.jobs_dir):
            try:
                out.append(self.info(jid))
            except (KeyError, OSError, ValueError):
                pass
        return sorted(out, key=lambda j: j["created"], reverse=True)

    def _worker(self):
        while True:
            jid = self.q.get()
            info = self.info(jid)

            def progress(stage, frac):
                with self.lock:
                    info.update(stage=stage, progress=round(frac, 3))
                    self.status[jid] = dict(info)

            try:
                info["state"] = "running"
                progress("loading the model", 0.0)
                if self.models is None:
                    self.models = pipeline.load_models(self.model_dir, self.device)
                o = info["opts"]
                audio = {int(k): v for k, v in (o.get("audio") or {}).items() if v}
                meta, _ = pipeline.detect(info["video"], self.job_dir(jid), self.models, int(o.get("num_faces", 4)),
                                          float(o.get("min_track_sec", 2.0)), float(o["max_seconds"]) if o.get("max_seconds") else None, audio,
                                          self.device, workers=self.workers, progress=progress)
                info.update(state="done", stage="done", progress=1.0, people=meta["people"])
            except Exception as e:  # report to the page
                traceback.print_exc()
                info.update(state="error", error=f"{type(e).__name__}: {e}")
            self._save(jid, info)
            with self.lock:
                self.status.pop(jid, None)

    def result(self, jid):
        if jid not in self.results:
            self.results[jid] = pipeline.load_result(os.path.join(self.job_dir(jid), "result.npz"))
        return self.results[jid]

    def delete(self, jid):
        if self.info(jid)["state"] in ("queued", "running"):
            raise ValueError("job is still running")
        self.results.pop(jid, None)
        shutil.rmtree(self.job_dir(jid))


def decode_params(q):
    pr = dict(pipeline.PRESETS[q.get("preset", ["detect"])[0]])
    for k in ("on", "off", "alpha"):
        if k in q and q[k][0] != "":
            pr[k] = float(q[k][0])
    sel = [int(s) for s in q["persons"][0].split(",") if s != ""] if "persons" in q else None
    names = {i: n for i, n in enumerate(q["names"][0].split("\t"))} if "names" in q else None
    return pr, sel, names


class Handler(BaseHTTPRequestHandler):
    app: App = None
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        if "/api/jobs/" in self.path and self.command == "GET" and "status" in self.path:
            return
        super().log_message(fmt, *args)

    # ---- helpers ----
    def send(self, code, body=b"", ctype="application/json", headers=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def error(self, code, msg):
        self.send(code, {"error": msg})

    def send_file(self, path, ctype=None, download=None):
        """With HTTP Range support (video seeking)."""
        size = os.path.getsize(path)
        ctype = ctype or mimetypes.guess_type(path)[0] or "application/octet-stream"
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        m = re.match(r"bytes=(\d*)-(\d*)", rng or "")
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            else:
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1)
            if start > end:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if download:
            self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(download)}")
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            try:
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def body_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    # ---- routes ----
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        parts = [unquote(p) for p in u.path.strip("/").split("/")]
        try:
            if u.path in ("/", "/index.html"):
                return self.send_file(os.path.join(STATIC, "index.html"), "text/html; charset=utf-8")
            if parts[:2] == ["api", "config"]:
                return self.send(200, dict(presets=pipeline.PRESETS, device=self.app.device,
                                           n_models=len(pipeline.glob.glob(os.path.join(self.app.model_dir, "*", "best.pt")))))
            if parts == ["api", "jobs"]:
                return self.send(200, self.app.list_jobs())
            if parts[:2] == ["api", "jobs"] and len(parts) >= 3:
                jid = parts[2]
                what = parts[3] if len(parts) > 3 else "status"
                if what == "status":
                    return self.send(200, self.app.info(jid))
                if what == "video":
                    return self.send_file(self.app.info(jid)["video"])
                if what == "thumb":
                    return self.send_file(os.path.join(self.app.job_dir(jid), f"p{int(parts[4])}.jpg"), "image/jpeg")
                if what == "segments":
                    meta, preds = self.app.result(jid)
                    pr, _, _ = decode_params(q)
                    people = []
                    for i, p in enumerate(preds):
                        segs = pipeline.segments(p, pr["on"], pr["off"], pr["alpha"], meta["merge"])
                        people.append(dict(segments=[[s / pipeline.FPS, e / pipeline.FPS, round(sc, 3)] for s, e, sc in segs],
                                           prob=np.round(p[:, 0], 3).tolist()))
                    return self.send(200, dict(fps=pipeline.FPS, params=pr, people=people))
                if what in ("csv", "eaf"):
                    info = self.app.info(jid)
                    meta, preds = self.app.result(jid)
                    pr, sel, names = decode_params(q)
                    rows = pipeline.to_rows(meta, preds, pr["on"], pr["off"], pr["alpha"], sel, names)
                    persons = [(names or {}).get(i) or f"P{i}" for i in range(len(preds)) if sel is None or i in sel]
                    base = os.path.splitext(info["name"])[0] + "_nods"
                    if what == "csv":
                        path = os.path.join(self.app.job_dir(jid), base + ".csv")
                        export.write_csv(path, rows)
                        return self.send_file(path, "text/csv; charset=utf-8", base + ".csv")
                    body = export.eaf_string(rows, persons, info["video"])
                    return self.send(200, body, "application/xml; charset=utf-8",
                                     {"Content-Disposition": f"attachment; filename*=UTF-8''{quote(base + '.eaf')}"})
            return self.error(404, "not found")
        except (KeyError, FileNotFoundError) as e:
            return self.error(404, f"not found: {e}")
        except (ValueError, IndexError) as e:
            return self.error(400, str(e))

    def do_POST(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == "/api/upload":
                name = os.path.basename(q.get("name", ["video.mp4"])[0]) or "video.mp4"
                n = int(self.headers.get("Content-Length") or 0)
                d = os.path.join(self.app.upload_dir, uuid.uuid4().hex[:8])
                os.makedirs(d)
                path = os.path.join(d, name)
                with open(path, "wb") as f:
                    left = n
                    while left > 0:
                        chunk = self.rfile.read(min(1 << 20, left))
                        if not chunk:
                            break
                        f.write(chunk)
                        left -= len(chunk)
                if left:
                    raise ValueError("upload interrupted")
                return self.send(200, dict(path=path))
            if u.path == "/api/jobs":
                b = self.body_json()
                return self.send(200, self.app.submit(os.path.expanduser(b["video"]), b.get("opts", {})))
            return self.error(404, "not found")
        except (KeyError, ValueError) as e:
            return self.error(400, str(e))

    def do_DELETE(self):
        parts = urlparse(self.path).path.strip("/").split("/")
        try:
            if parts[:2] == ["api", "jobs"] and len(parts) == 3:
                self.app.delete(parts[2])
                return self.send(200, {"ok": True})
            return self.error(404, "not found")
        except (KeyError, FileNotFoundError) as e:
            return self.error(404, str(e))
        except ValueError as e:
            return self.error(400, str(e))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 exposes the server (and its files) to the network")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--data-dir", default=os.path.join(pipeline.ROOT, "work", "app"))
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--model-dir", default=pipeline.MODEL_DIR)
    ap.add_argument("--workers", type=int, default=None, help="parallel feature-extraction processes")
    a = ap.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    Handler.app = App(a.data_dir, device, a.model_dir, a.workers)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"nod detection GUI: http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host}:{a.port}"
          f"  (device {device}, data {a.data_dir})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
