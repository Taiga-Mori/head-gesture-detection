#!/bin/bash
# Usage: run_extract_openface.sh N_PARALLEL   (our corpus first, then Chiba3Party; job claiming via mkdir locks)
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LOCKS=$ROOT/work/locks/openface
mkdir -p "$LOCKS" "$ROOT/work/logs" "$ROOT/work/features/openface" "$ROOT/work/features_chiba/openface"
export ROOT LOCKS
{
  ls /n/work6/inoue/maai-data/maai-f2f-jp-2025/data/2*/2*_??/2*_video_s[12].mp4 | grep -v _raw/ \
    | while read v; do n=$(basename $v .mp4); echo "$v $ROOT/work/features/openface/${n/_video/}.npz"; done
  ls /n/work6/mori/Data/Chiba3Party/MP4 | grep -E '^[0-9]{4}[ABC]\.mp4$' \
    | while read f; do echo "/n/work6/mori/Data/Chiba3Party/MP4/$f $ROOT/work/features_chiba/openface/${f%.mp4}.npz"; done
} | xargs -P "$1" -L 1 bash -c '
  [ -e "$1" ] && exit 0
  mkdir "$LOCKS/$(basename $1 .npz)" 2>/dev/null || exit 0
  "$ROOT/.venv/bin/python" "$ROOT/scripts/extract_openface.py" "$0" "$1" >> "$ROOT/work/logs/openface_$(hostname).log" 2>&1
'
