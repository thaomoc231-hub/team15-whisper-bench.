# 개발 및 실험 과정 트러블슈팅 기록 (Troubleshooting & Issue Log)

본 문서는 Linux(Ubuntu) CPU 환경에서 OpenAI Whisper와 faster-whisper를 설치, 재현 및 성능 비교 도구를 개발하면서 발생한 주요 오류와 해결 과정을 기록합니다.

---

## Issue #1. OpenAI Whisper 실행 시 `FP16 is not supported on CPU` 경고 및 실행 불일치
* **발생 상황:** Ubuntu CPU 환경에서 기본 설정(`whisper.transcribe()`)으로 음성을 변환할 때 `UserWarning: FP16 is not supported on CPU; using FP32 instead` 경고가 출력되며, `faster-whisper`의 기본 연산(`int8`/`float32`)과 조건이 일치하지 않아 공정한 성능 비교가 어려웠음.
* **원인 분석:** OpenAI Whisper는 GPU(CUDA) 환경을 기본 가정으로 설계되어 `fp16=True`가 기본값이지만, CPU 환경에서는 반정밀도(FP16) 연산을 지원하지 않아 자동으로 FP32로 폴백(Fallback)됨. 반면 `faster-whisper`(CTranslate2 백엔드)는 `compute_type`을 명시하지 않으면 환경에 따라 다른 양자화 타입을 선택함.
* **해결 방법:**
  * `openai-whisper` 실행 시 명시적으로 `fp16=False` 옵션을 고정.
  * `faster-whisper`는 `compute_type="float32"`(동일 정밀도 대조군)와 `compute_type="int8"`(CPU 최적화 실험군)을 분리하여 측정하도록 벤치마크 파이프라인 수정 (`results/archive_default_decoding/`에 기존 실험 보관 후 재측정 완료).

---

## Issue #2. 동일 오디오에 대해 두 엔진 간 WER(단어 오류율) 편차 발생
* **발생 상황:** 동일한 `small` 모델을 사용했음에도 초기 실험에서 `openai-whisper`와 `faster-whisper`의 출력 문장 및 WER 수치가 다르게 나타남.
* **원인 분석:** 두 라이브러리의 기본 디코딩(Decoding) 하이퍼파라미터가 서로 다름을 확인.
  * `openai-whisper` 기본값: `temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)` (온도 폴백 활성화), `beam_size=None`
  * `faster-whisper` 기본값: `beam_size=5`, `vad_filter=False`
* **해결 방법:** 두 엔진의 디코딩 조건을 `beam_size=1`, `temperature=0.0`, `condition_on_previous_text=False`로 통일하여 순수 추론 엔진(PyTorch vs. CTranslate2)의 속도와 메모리 차이를 객관적으로 비교할 수 있도록 프로토콜 정립 (`docs/MEASUREMENT_PROTOCOL.md`에 반영).

---

## Issue #3. 동일 프로세스 내 연속 실행 시 RAM 사용량 누적 측정 오류
* **발생 상황:** 하나의 Python 스크립트에서 `whisper`를 실행한 직후 `faster-whisper`를 실행했을 때, 앞선 모델이 점유한 메모리가 완전히 해제되지 않아 두 번째 모델의 Peak RAM이 실제보다 높거나 0에 가깝게 왜곡 측정됨.
* **원인 분석:** PyTorch 및 CTranslate2의 C++ 레벨 메모리 할당자(Allocator)는 Python 객체(`del model`)와 `gc.collect()`를 호출하더라도 OS에 즉시 RSS 메모리를 반환하지 않는 특성이 있음.
* **해결 방법:** 각 벤치마크 실행(Run)을 독립된 자식 프로세스(`subprocess` / `src/subtitle_bench/worker.py`)로 격리하여 실행하고, 자식 프로세스 종료 시 OS 커널 레벨의 최대 메모리 점유율(`ru_maxrss` / `psutil`)을 측정하도록 아키텍처 개선.

---

## Issue #4. 강의 영상(`.mp4`) 입력 시 오디오 샘플레이트 불일치 및 FFmpeg 누락 오류
* **발생 상황:** 다양한 코덱(AAC, Opus, MP3) 및 샘플레이트(44.1kHz, 48kHz 스테레오)를 가진 강의 영상 파일을 직접 입력할 때 전처리 지연 또는 `FileNotFoundError: [Errno 2] No such file or directory: 'ffmpeg'` 오류 발생.
* **원인 분석:** Whisper 계열 모델은 내부적으로 **16kHz, 1채널(Mono), PCM 16-bit WAV** 포맷을 요구하며, 최소 설치된 Ubuntu 또는 Docker 슬림 이미지에는 `ffmpeg` 바이너리가 기본 포함되어 있지 않음.
* **해결 방법:**
  * 벤치마크 실행 전 FFmpeg를 통해 표준 포맷(`-ar 16000 -ac 1 -c:a pcm_s16le`)으로 사전 변환하는 전처리 단계를 통합하고, FFmpeg 전처리 시간과 AI 모델 추론 시간을 분리 측정.
  * `Dockerfile` 및 `README.md`의 사전 요구사항에 `apt-get install -y ffmpeg` 명시.
