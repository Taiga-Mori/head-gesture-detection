#!/bin/bash
# MaAI offline bleed removal for every session (ours: 2 mics, Chiba3Party: 3 mics). N parallel workers per host,
# sessions claimed with mkdir locks so several hosts can share the work.  bash scripts/run_bleed_all.sh N
cd /n/work6/mori/head-gesture-detection
C=/n/work6/inoue/maai-data/maai-f2f-jp-2025/data
OUT=work/audio_bleed_new; OUTC=work/chiba/audio_bleed_new; L=work/locks/bleed
mkdir -p $OUT $OUTC $L work/logs
jobs_list() {
  for f in $C/audio_bleedfree_v2_16k/*_audio_s1.wav; do s=$(basename $f _audio_s1.wav); echo "ours $s"; done
  for f in /n/work6/mori/Data/Chiba3Party/wav/chiba*-A.wav; do s=$(basename $f -A.wav); echo "chiba ${s#chiba}"; done
}
worker() {
  jobs_list | while read kind s; do
    mkdir $L/${kind}_$s 2>/dev/null || continue
    if [ $kind = ours ]; then
      d=$(ls -d $C/${s:0:8}/$s)
      uv run python scripts/run_bleed_offline.py $d/${s}_audio_s1.wav $d/${s}_audio_s2.wav --out_dir $OUT --prefix $s
    else
      W=/n/work6/mori/Data/Chiba3Party/wav/chiba$s
      uv run python scripts/run_bleed_offline.py $W-A.wav $W-B.wav $W-C.wav --out_dir $OUTC --prefix $s
    fi
    echo "$(date +%T) $kind $s exit $?"
  done
}
for i in $(seq 1 ${1:-4}); do worker & sleep 2; done; wait
