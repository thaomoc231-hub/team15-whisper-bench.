"""Tổng hợp results/results.csv thành results/summary.csv."""

import csv
import statistics as st
from collections import defaultdict

with open("results/results.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

groups = defaultdict(list)

for r in rows:
    if r["Run"] == "0":
        continue

    key = (r["Model"], r["Size"], r["Compute"], r["Threads"])
    groups[key].append(r)


def mean_sd(values):
    numbers = [float(x) for x in values]
    mean = st.mean(numbers)
    sd = st.stdev(numbers) if len(numbers) > 1 else 0.0
    return mean, sd


header = [
    "Model", "Size", "Compute", "Threads", "N",
    "Load_N", "Load_Sec", "Load_SD",
    "Transcribe_Sec", "Transcribe_SD",
    "Peak_RAM_MB", "RAM_SD", "WER", "CER"
]

out = [header]

for (model, size, compute, threads), group in groups.items():
    load, load_sd = mean_sd([r["Load_Sec"] for r in group])
    trans, trans_sd = mean_sd([r["Transcribe_Sec"] for r in group])
    ram, ram_sd = mean_sd([r["Peak_RAM_MB"] for r in group])
    wer, _ = mean_sd([r["WER"] for r in group])
    cer, _ = mean_sd([r["CER"] for r in group])

    out.append([
        model, size, compute, threads,
        len(group),
        len(group),
        round(load, 2),
        round(load_sd, 2),
        round(trans, 2),
        round(trans_sd, 2),
        round(ram, 1),
        round(ram_sd, 1),
        round(wer, 4),
        round(cer, 4)
    ])

with open("results/summary.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerows(out)

for row in out:
    print(row)
