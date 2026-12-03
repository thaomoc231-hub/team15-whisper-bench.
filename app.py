import os
import subprocess
import tempfile
import time
from pathlib import Path

import pandas as pd
import psutil
import streamlit as st

st.set_page_config(
    page_title="Team 15 - Lecture Subtitle Benchmark",
    page_icon="🎙️",
    layout="wide",
)

st.title("🎙️ 자동 자막 생성 및 성능 측정 도구 (Whisper vs. faster-whisper)")
st.caption("오픈소스기초설계 03분반 15조 | Linux CPU 환경 기반 강의 영상 자막 생성 및 성능 비교")

with st.sidebar:
    st.header("⚙️ 실험 설정 (Configuration)")
    model_size = st.selectbox("모델 크기 (Model Size)", ["tiny", "base", "small"], index=1)
    compute_type = st.selectbox("faster-whisper 연산 정밀도", ["int8", "float32"], index=0)
    language = st.selectbox("강의 언어 (Language)", ["ko", "en", "auto"], index=0)
    st.divider()
    st.info(
        "**측정 지표:**\n"
        "- 처리 시간 (Execution Time, sec)\n"
        "- 최대 RAM 증가량 (Peak RSS, MB)\n"
        "- 단어 오류율 (WER, 정답 텍스트 입력 시)"
    )

col_input, col_gt = st.columns([1, 1])

with col_input:
    uploaded_file = st.file_uploader(
        "1. 강의 영상 또는 음성 파일 업로드 (.mp4, .mkv, .wav, .mp3, .flac)",
        type=["mp4", "mkv", "avi", "wav", "mp3", "flac", "m4a"],
    )

with col_gt:
    ground_truth = st.text_area(
        "2. 정답 스크립트 입력 (선택 사항 - WER 계산용)",
        height=115,
        placeholder="정답 텍스트를 입력하면 Whisper와 faster-whisper의 WER(단어 오류율)을 자동으로 비교합니다.",
    )


def extract_audio_with_ffmpeg(input_path: str, output_wav: str) -> float:
    t0 = time.perf_counter()
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        output_wav,
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return time.perf_counter() - t0


def format_srt_timestamp(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def build_srt(segments: list[dict]) -> str:
    lines = []
    for idx, seg in enumerate(segments, start=1):
        start_ts = format_srt_timestamp(seg["start"])
        end_ts = format_srt_timestamp(seg["end"])
        lines.append(f"{idx}\n{start_ts} --> {end_ts}\n{seg['text'].strip()}\n")
    return "\n".join(lines)


def run_openai_whisper(audio_path: str, model_name: str, lang: str) -> dict:
    import whisper

    proc = psutil.Process(os.getpid())
    ram_before = proc.memory_info().rss / (1024 * 1024)

    t0 = time.perf_counter()
    model = whisper.load_model(model_name, device="cpu")
    load_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    options = {"fp16": False, "beam_size": 1, "temperature": 0.0}
    if lang != "auto":
        options["language"] = lang
    result = model.transcribe(audio_path, **options)
    infer_time = time.perf_counter() - t1

    ram_after = proc.memory_info().rss / (1024 * 1024)
    segments = [
        {"start": s["start"], "end": s["end"], "text": s["text"]}
        for s in result.get("segments", [])
    ]
    return {
        "engine": "openai-whisper",
        "model": f"{model_name} (fp32)",
        "load_sec": round(load_time, 3),
        "infer_sec": round(infer_time, 3),
        "total_sec": round(load_time + infer_time, 3),
        "ram_delta_mb": round(max(0.0, ram_after - ram_before), 1),
        "text": result.get("text", "").strip(),
        "srt": build_srt(segments),
    }


def run_faster_whisper(audio_path: str, model_name: str, comp_type: str, lang: str) -> dict:
    from faster_whisper import WhisperModel

    proc = psutil.Process(os.getpid())
    ram_before = proc.memory_info().rss / (1024 * 1024)

    t0 = time.perf_counter()
    model = WhisperModel(model_name, device="cpu", compute_type=comp_type)
    load_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    lang_arg = None if lang == "auto" else lang
    raw_segments, _ = model.transcribe(
        audio_path, language=lang_arg, beam_size=1, temperature=0.0
    )
    segments = []
    texts = []
    for seg in raw_segments:
        segments.append({"start": seg.start, "end": seg.end, "text": seg.text})
        texts.append(seg.text.strip())
    infer_time = time.perf_counter() - t1

    ram_after = proc.memory_info().rss / (1024 * 1024)
    return {
        "engine": "faster-whisper",
        "model": f"{model_name} ({comp_type})",
        "load_sec": round(load_time, 3),
        "infer_sec": round(infer_time, 3),
        "total_sec": round(load_time + infer_time, 3),
        "ram_delta_mb": round(max(0.0, ram_after - ram_before), 1),
        "text": " ".join(texts).strip(),
        "srt": build_srt(segments),
    }


def compute_wer_score(reference: str, hypothesis: str) -> float | None:
    if not reference.strip():
        return None
    from jiwer import wer
    return round(wer(reference.strip(), hypothesis.strip()) * 100, 2)


if uploaded_file is not None:
    if st.button("🚀 자막 생성 및 성능 벤치마크 실행", type="primary"):
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_path = os.path.join(tmpdir, uploaded_file.name)
            wav_path = os.path.join(tmpdir, "extracted_16k.wav")
            with open(raw_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            with st.status("1/3단계: FFmpeg로 음성 추출 중 (16kHz Mono WAV)...", expanded=True) as status:
                ffmpeg_sec = extract_audio_with_ffmpeg(raw_path, wav_path)
                st.write(f"✅ FFmpeg 전처리 완료 ({ffmpeg_sec:.3f}초)")

                st.write("2/3단계: OpenAI Whisper 실행 중...")
                res_w = run_openai_whisper(wav_path, model_size, language)

                st.write("3/3단계: faster-whisper 실행 중...")
                res_fw = run_faster_whisper(wav_path, model_size, compute_type, language)
                status.update(label="✅ 모든 측정이 완료되었습니다!", state="complete")

            results = [res_w, res_fw]
            for r in results:
                r["wer_percent"] = compute_wer_score(ground_truth, r["text"])

            st.subheader("📊 성능 비교 결과 (Performance Comparison)")
            df = pd.DataFrame([
                {
                    "엔진 (Engine)": r["engine"],
                    "모델 설정": r["model"],
                    "모델 로딩 (초)": r["load_sec"],
                    "추론 시간 (초)": r["infer_sec"],
                    "총 소요 시간 (초)": r["total_sec"],
                    "RAM 증가량 (MB)": r["ram_delta_mb"],
                    "WER (%)": r["wer_percent"] if r["wer_percent"] is not None else "N/A",
                }
                for r in results
            ])
            st.dataframe(df, use_container_width=True, hide_index=True)

            speedup = round(res_w["infer_sec"] / max(res_fw["infer_sec"], 0.001), 2)
            st.success(f"💡 **분석 요약:** 동일 CPU 환경에서 `faster-whisper`가 `openai-whisper`보다 추론 속도가 약 **{speedup}배** 빠릅니다.")

            st.subheader("📝 생성된 자막 및 다운로드 (.srt)")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**OpenAI Whisper 결과**")
                st.text_area("Whisper Transcript", res_w["text"], height=160, label_visibility="collapsed")
                st.download_button(
                    "⬇️ Whisper 자막 다운로드 (.srt)",
                    data=res_w["srt"],
                    file_name=f"{Path(uploaded_file.name).stem}_whisper.srt",
                    mime="text/plain",
                )
            with c2:
                st.markdown("**faster-whisper 결과**")
                st.text_area("faster-whisper Transcript", res_fw["text"], height=160, label_visibility="collapsed")
                st.download_button(
                    "⬇️ faster-whisper 자막 다운로드 (.srt)",
                    data=res_fw["srt"],
                    file_name=f"{Path(uploaded_file.name).stem}_faster_whisper.srt",
                    mime="text/plain",
                )
