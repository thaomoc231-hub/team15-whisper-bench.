"""Tổng hợp results/results.csv thành results/summary.csv (trung bình, độ lệch chuẩn)."""
import csv
import statistics as st
from collections import defaultdict

rows = list(csv.DictReader(open("results/results.csv", encoding="utf-8")))
groups = defaultdict(list)
for r in rows:
    if r["Run"] == "0":          # bỏ lần chạy khởi động
        continue
    groups[(r["Model"], r["Size"], r["Compute"], r["Threads"])].append(r)


def mean_sd(values):
    v = [float(x) for x in values]
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)


header = ["Model", "Size", "Compute", "Threads", "N", "Load_Sec", "Transcribe_Sec",
          "Transcribe_SD", "Peak_RAM_MB", "RAM_SD", "WER", "CER"]
out = [header]
for (m, s, c, t), g in groups.items():
    # Load_Sec: bỏ lần 1 vì có thể gồm thời gian tải model từ mạng
    load = [r["Load_Sec"] for r in g if r["Run"] != "1"] or [r["Load_Sec"] for r in g]
    tr, tr_sd = mean_sd([r["Transcribe_Sec"] for r in g])
    ram, ram_sd = mean_sd([r["Peak_RAM_MB"] for r in g])
    out.append([m, s, c, t, len(g), round(mean_sd(load)[0], 2), round(tr, 2),
                round(tr_sd, 2), round(ram, 1), round(ram_sd, 1),
                round(mean_sd([r["WER"] for r in g])[0], 4),
                round(mean_sd([r["CER"] for r in g])[0], 4)])

with open("results/summary.csv", "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows(out)
for row in out:
    print(row)
