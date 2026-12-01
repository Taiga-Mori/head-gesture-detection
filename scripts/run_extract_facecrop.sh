#!/bin/bash
# Usage: run_extract_facecrop.sh N_PARALLEL  (needs work/features/head/*.npz for crops and face boxes)
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DATA=/n/work6/inoue/maai-data/maai-f2f-jp-2025/data
OUT=$ROOT/work/features/facecrop
LOCKS=$ROOT/work/locks/facecrop
mkdir -p "$OUT" "$LOCKS" "$ROOT/work/logs"
export ROOT OUT LOCKS
ls $DATA/2*/2*_??/2*_video_s[12].mp4 | grep -v _raw/ | xargs -P "$1" -I{} bash -c '
  name=$(basename {} .mp4); name=${name/_video/}
  [ -e "$OUT/$name.npz" ] && exit 0
  mkdir "$LOCKS/$name" 2>/dev/null || exit 0
  "$ROOT/.venv/bin/python" "$ROOT/scripts/extract_facecrop.py" {} "$ROOT/work/features/head/$name.npz" "$OUT/$name.npz" \
    >> "$ROOT/work/logs/facecrop_$(hostname).log" 2>&1
'
