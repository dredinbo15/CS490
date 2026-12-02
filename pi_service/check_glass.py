"""Run ESC-50 fold-5 clips through the real classifier, the same way the service does."""
import glob, os, random, wave
from math import gcd
import numpy as np
import yaml
from hub.classifier import make_classifier

ESC = os.path.expanduser("~/ESC-50-master/audio")

def load(path):
    with wave.open(path) as w:
        sr, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        try:
            from scipy.signal import resample_poly
            g = gcd(sr, 16000)
            x = resample_poly(x, 16000 // g, sr // g)
        except ImportError:  # rougher fallback if scipy isn't installed
            n = int(len(x) * 16000 / sr)
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    return x.astype(np.float32)

cfg = yaml.safe_load(open("config.yaml"))
clf = make_classifier(cfg)
print("threshold:", cfg["classifier"]["glass_threshold"])

glass = sorted(glob.glob(f"{ESC}/5-*-39.wav"))
other = [p for p in glob.glob(f"{ESC}/5-*.wav") if not p.endswith("-39.wav")]
random.seed(0)
clips = [(p, True) for p in glass] + [(p, False) for p in random.sample(other, 12)]

caught = false_alarms = 0
for path, is_glass in clips:
    r = clf.classify(load(path))
    caught += is_glass and r.is_glass
    false_alarms += (not is_glass) and r.is_glass
    tag = "GLASS" if is_glass else "other"
    print(f"{tag:5} {os.path.basename(path):18} score={r.glass_score:.3f} alert={str(r.is_glass):5} "
          f"source={r.source} heard={r.label}")
print(f"\nGlass caught: {caught}/{len(glass)}   False alarms: {false_alarms}/12")
