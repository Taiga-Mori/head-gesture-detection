"""CSV and ELAN (.eaf) output of detected nods."""
import csv
import datetime
import os
from xml.sax.saxutils import escape

MIME = {".mp4": "video/mp4", ".mov": "video/quicktime", ".avi": "video/x-msvideo", ".mkv": "video/x-matroska",
        ".webm": "video/webm", ".mpg": "video/mpeg", ".mpeg": "video/mpeg", ".wav": "audio/x-wav"}


def write_csv(path, rows):
    """rows: dicts with person, start, end, score -> CSV person,start,end,duration,score,label (seconds)."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["person", "start", "end", "duration", "score", "label"])
        for r in sorted(rows, key=lambda r: (r["person"], r["start"])):
            w.writerow([r["person"], f"{r['start']:.3f}", f"{r['end']:.3f}", f"{r['end'] - r['start']:.3f}",
                        f"{r['score']:.3f}", "nod"])


def eaf_string(rows, persons, video=None, tier_suffix=".nod"):
    """ELAN 3.0 document: one tier per person (<name><tier_suffix>) with the value "nod"."""
    slots, ann = [], []
    tiers = {p: [] for p in persons}
    for r in sorted(rows, key=lambda r: r["start"]):
        a, b = len(slots) + 1, len(slots) + 2
        slots += [(a, int(round(r["start"] * 1000))), (b, int(round(r["end"] * 1000)))]
        tiers.setdefault(r["person"], []).append((len(ann) + 1, a, b))
        ann.append(r)
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           f'<ANNOTATION_DOCUMENT AUTHOR="noddet" DATE="{now}" FORMAT="3.0" VERSION="3.0" '
           'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
           'xsi:noNamespaceSchemaLocation="http://www.mpi.nl/tools/elan/EAFv3.0.xsd">',
           '  <HEADER MEDIA_FILE="" TIME_UNITS="milliseconds">']
    if video:
        url = "file://" + os.path.abspath(video)
        mime = MIME.get(os.path.splitext(video)[1].lower(), "video/mp4")
        out.append(f'    <MEDIA_DESCRIPTOR MEDIA_URL="{escape(url)}" MIME_TYPE="{mime}" '
                   f'RELATIVE_MEDIA_URL="./{escape(os.path.basename(video))}"/>')
    out += ['    <PROPERTY NAME="lastUsedAnnotationId">%d</PROPERTY>' % len(ann), "  </HEADER>", "  <TIME_ORDER>"]
    out += [f'    <TIME_SLOT TIME_SLOT_ID="ts{i}" TIME_VALUE="{v}"/>' for i, v in slots]
    out.append("  </TIME_ORDER>")
    for p, items in tiers.items():
        out.append(f'  <TIER LINGUISTIC_TYPE_REF="default-lt" TIER_ID="{escape(str(p) + tier_suffix, {chr(34): "&quot;"})}">')
        for aid, a, b in items:
            out += ["    <ANNOTATION>", f'      <ALIGNABLE_ANNOTATION ANNOTATION_ID="a{aid}" TIME_SLOT_REF1="ts{a}" '
                    f'TIME_SLOT_REF2="ts{b}">', "        <ANNOTATION_VALUE>nod</ANNOTATION_VALUE>",
                    "      </ALIGNABLE_ANNOTATION>", "    </ANNOTATION>"]
        out.append("  </TIER>")
    out += ['  <LINGUISTIC_TYPE GRAPHIC_REFERENCES="false" LINGUISTIC_TYPE_ID="default-lt" TIME_ALIGNABLE="true"/>',
            '  <CONSTRAINT DESCRIPTION="Time subdivision of parent annotation\'s time interval, no time gaps allowed '
            'within this interval" STEREOTYPE="Time_Subdivision"/>',
            '  <CONSTRAINT DESCRIPTION="Symbolic subdivision of a parent annotation. Annotations refering to the same '
            'parent are ordered" STEREOTYPE="Symbolic_Subdivision"/>',
            '  <CONSTRAINT DESCRIPTION="1-1 association with a parent annotation" STEREOTYPE="Symbolic_Association"/>',
            '  <CONSTRAINT DESCRIPTION="Time alignable annotations within the parent annotation\'s time interval, gaps '
            'are allowed" STEREOTYPE="Included_In"/>',
            "</ANNOTATION_DOCUMENT>", ""]
    return "\n".join(out)


def write_eaf(path, rows, persons, video=None):
    with open(path, "w", encoding="utf-8") as f:
        f.write(eaf_string(rows, persons, video))
