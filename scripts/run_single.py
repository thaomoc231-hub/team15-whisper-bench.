"""Chạy 1 mô hình, 1 lần, trong tiến trình riêng; ghi 1 dòng vào CSV."""
import argparse, csv, os, re, resource, time, unicodedata
import jiwer


def normalize(text):
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def run_whisper(audio, size, threads):
    import torch, whisper
    torch.set_num_threads(threads)
    t0 = time.perf_counter()
    model = whisper.load_model(size, device="cpu")
    load = time.perf_counter() - t0
    t1 = time.perf_counter()
    result = model.transcribe(audio, language="ko", fp16=False, beam_size=5, temperature=0.0, condition_on_previous_text=False)
    return result["text"], load, time.perf_counter() - t1


def run_faster(audio, size, threads, compute):
    from faster_whisper import WhisperModel
    t0 = time.perf_counter()
    model = WhisperModel(size, device="cpu", compute_type=compute, cpu_threads=threads)
    load = time.perf_counter() - t0
    t1 = time.perf_counter()
    segments, _ = model.transcribe(audio, language="ko", beam_size=5, temperature=0.0, condition_on_previous_text=False)
    text = " ".join(s.text for s in segments)
    return text, load, time.perf_counter() - t1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["whisper", "faster-whisper"], required=True)
    p.add_argument("--size", default="small")
    p.add_argument("--compute", default="float32")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--run", type=int, default=1)
    p.add_argument("--audio", default="data/audio/zeroth_subset.wav")
    p.add_argument("--truth", default="data/ground_truth.txt")
    p.add_argument("--out", default="results/results.csv")
    a = p.parse_args()

    if a.model == "whisper":
        hyp, load, trans = run_whisper(a.audio, a.size, a.threads)
    else:
        hyp, load, trans = run_faster(a.audio, a.size, a.threads, a.compute)

    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    ref = normalize(open(a.truth, encoding="utf-8").read())
    hyp_n = normalize(hyp)
    wer, cer = jiwer.wer(ref, hyp_n), jiwer.cer(ref, hyp_n)

    os.makedirs("results/hyp", exist_ok=True)
    with open(f"results/hyp/{a.model}_{a.size}_{a.compute}_run{a.run}.txt", "w", encoding="utf-8") as f:
        f.write(hyp)

    row = [a.run, a.model, a.size, a.compute, a.threads, os.path.basename(a.audio),
           round(load, 2), round(trans, 2), round(peak_mb, 1), round(wer, 4), round(cer, 4)]
    header = ["Run", "Model", "Size", "Compute", "Threads", "Audio",
              "Load_Sec", "Transcribe_Sec", "Peak_RAM_MB", "WER", "CER"]
    new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    with open(a.out, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)
    print(row)


if __name__ == "__main__":
    main()
