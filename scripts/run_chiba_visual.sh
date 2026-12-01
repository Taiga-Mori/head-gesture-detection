#!/bin/bash
# Usage: run_chiba_visual.sh STAGE N_PARALLEL   (STAGE: head | head_all | flow | flowhr; flow stages need head first)
# Chiba3Party person videos -> work/features_chiba/STAGE/<sess><A|B|C>.npz; crops from work/chiba/crops.json
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
VID=/n/work6/mori/Data/Chiba3Party/MP4
STAGE=$1
OUT=$ROOT/work/features_chiba/$STAGE
LOCKS=$ROOT/work/locks/chiba_$STAGE
mkdir -p "$OUT" "$LOCKS" "$ROOT/work/logs"
export ROOT OUT LOCKS STAGE VID
ls $VID | grep -E '^[0-9]{4}[ABC]\.mp4$' | sed 's/\.mp4//' | xargs -P "$2" -I{} bash -c '
  name={}
  [ -e "$OUT/$name.npz" ] && exit 0
  mkdir "$LOCKS/$name" 2>/dev/null || exit 0
  HEAD=$ROOT/work/features_chiba/head/$name.npz
  case $STAGE in
    head) "$ROOT/.venv/bin/python" "$ROOT/scripts/extract_head.py" "$VID/$name.mp4" "$OUT/$name.npz" \
            --crop $("$ROOT/.venv/bin/python" -c "import json; print(*json.load(open(\"$ROOT/work/chiba/crops.json\"))[\"$name\"])") ;;
    head_all) "$ROOT/.venv/bin/python" "$ROOT/scripts/extract_head.py" "$VID/$name.mp4" "$OUT/$name.npz" --all-landmarks \
            --crop $("$ROOT/.venv/bin/python" -c "import json; print(*json.load(open(\"$ROOT/work/chiba/crops.json\"))[\"$name\"])") ;;
    head5_f32) "$ROOT/.venv/bin/python" "$ROOT/scripts/extract_head.py" "$VID/$name.mp4" "$OUT/$name.npz" --head5 \
            --crop $("$ROOT/.venv/bin/python" -c "import json; print(*json.load(open(\"$ROOT/work/chiba/crops.json\"))[\"$name\"])") ;;
    flow) "$ROOT/.venv/bin/python" "$ROOT/scripts/extract_flow.py" "$VID/$name.mp4" "$HEAD" "$OUT/$name.npz" ;;
    flowhr) "$ROOT/.venv/bin/python" "$ROOT/scripts/extract_flowhr.py" "$VID/$name.mp4" "$HEAD" "$OUT/$name.npz" ;;
  esac >> "$ROOT/work/logs/chiba_${STAGE}_$(hostname).log" 2>&1
'
