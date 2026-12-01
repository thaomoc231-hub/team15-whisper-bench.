"""Ghép ~4 phút từ tập test của Zeroth-Korean (CC BY 4.0) thành 1 file WAV + ground truth."""
import io
import os
import numpy as np
import soundfile as sf
from datasets import load_dataset, Audio

TARGET_SECONDS = 240   # độ dài mong muốn
GAP_SECONDS = 0.4      # khoảng lặng giữa các câu
SR = 16000

ds = load_dataset("Bingsu/zeroth-korean", split="test", streaming=True)
ds = ds.cast_column("audio", Audio(decode=False))

gap = np.zeros(int(GAP_SECONDS * SR), dtype="float32")
chunks, lines, total = [], [], 0.0

for i, ex in enumerate(ds):
    data, rate = sf.read(io.BytesIO(ex["audio"]["bytes"]), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if rate != SR:
        raise RuntimeError(f"Sample rate {rate} != {SR} (cau {i})")
    chunks += [data, gap]
    lines.append(ex["text"].strip())
    total += len(data) / SR + GAP_SECONDS
    if total >= TARGET_SECONDS:
        break

os.makedirs("data/audio", exist_ok=True)
sf.write("data/audio/zeroth_subset.wav", np.concatenate(chunks), SR, subtype="PCM_16")
with open("data/ground_truth.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print(f"Da ghep {len(lines)} cau, dai {total:.1f} giay")
