#!/bin/bash
# Usage: run_extract_head.sh N_PARALLEL [OUT_SUBDIR [extra extract_head.py args...]]
# Workers on several hosts share the job list; a job is claimed atomically with mkdir.
# Each video is processed on a fixed crop around the face (work/crops.json, from a first full-frame pass).
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DATA=/n/work6/inoue/maai-data/maai-f2f-jp-2025/data
SUB=${2:-head}
EXTRA="${@:3}"
OUT=$ROOT/work/features/$SUB
LOCKS=$ROOT/work/locks/$SUB
mkdir -p "$OUT" "$LOCKS" "$ROOT/work/logs"
export ROOT OUT LOCKS EXTRA SUB
ls $DATA/2*/2*_??/2*_video_s[12].mp4 | grep -v _raw/ | xargs -P "$1" -I{} bash -c '
  name=$(basename {} .mp4); name=${name/_video/}
  [ -e "$OUT/$name.npz" ] && exit 0
  mkdir "$LOCKS/$name" 2>/dev/null || exit 0
  cd "$ROOT"
  crop=$(python3 -c "import json; print(*json.load(open(\"work/crops.json\"))[\"$name\"])")
  "$ROOT/.venv/bin/python" scripts/extract_head.py {} "$OUT/$name.npz" --crop $crop $EXTRA 2>&1 \
    | grep -vE "^(W0000|I0000|INFO|WARNING|E0000)" >> "$ROOT/work/logs/${SUB}_$(hostname).log"
'
