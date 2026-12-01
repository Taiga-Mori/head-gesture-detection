"""Audio variants for the bleed study, named <sess>_audio_s{1,2}.wav (16 kHz) for scripts/extract_mimi.py:
work/audio_variants/raw (synced mic, 44.1k -> 16k, no bleed removal) and work/audio_variants/maai_new
(links to the MaAI bleed_offline outputs in work/audio_bleed_new)."""
import glob
import os

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = "/n/work6/inoue/maai-data/maai-f2f-jp-2025/data"
for v in ("raw", "maai_new"):
    os.makedirs(f"{ROOT}/work/audio_variants/{v}", exist_ok=True)
for f in sorted(glob.glob(f"{C}/audio_bleedfree_v2_16k/*_audio_s[12].wav")):
    name = os.path.basename(f)
    sess, spk = name[:11], name[-6:-4]
    out = f"{ROOT}/work/audio_variants/raw/{name}"
    if not os.path.exists(out):
        x, sr = sf.read(glob.glob(f"{C}/{sess[:8]}/{sess}/{sess}_audio_{spk}.wav")[0], dtype="float32")
        sf.write(out, resample_poly(x, 160, sr // 100).astype(np.float32), 16000, subtype="PCM_16")
    src, link = f"{ROOT}/work/audio_bleed_new/{sess}_{spk}.wav", f"{ROOT}/work/audio_variants/maai_new/{name}"
    if os.path.exists(src) and not os.path.lexists(link):
        os.symlink(src, link)
