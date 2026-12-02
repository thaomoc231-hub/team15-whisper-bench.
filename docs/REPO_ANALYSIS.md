# 원본 저장소 구조 분석 (Whisper, faster-whisper)

우리 프로젝트가 사용하는 두 오픈소스 저장소의 구조와 음성 인식 처리 흐름을 정리한 문서입니다.
측정 설정(`docs/MEASUREMENT_PROTOCOL.md`)이 왜 그렇게 정해졌는지 설명하는 근거로도 사용합니다.

> 분석 범위: 두 저장소를 `git clone --depth 1`로 받아 디렉터리 구성, 의존성 파일, README, 주요 모듈의
> 클래스·함수 이름과 호출 경로를 읽었습니다. 모든 코드를 한 줄씩 읽은 것은 아닙니다.

## 1. 분석한 버전

| 저장소 | 커밋 | 날짜 | 버전 표기 |
|---|---|---|---|
| [openai/whisper](https://github.com/openai/whisper) | `8609812` | 2026-08-31 | 20250625 (`whisper/version.py`) |
| [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper) | `6cb639e` | 2026-11-12 | 1.2.1 (`faster_whisper/version.py`) |

두 저장소 모두 라이선스는 MIT입니다.

---

## 2. openai/whisper

### 2.1 디렉터리 구조

```
whisper/
├── whisper/                 # 핵심 파이썬 패키지
│   ├── __init__.py          # load_model(): 체크포인트 다운로드·로드
│   ├── __main__.py          # 명령줄 진입점
│   ├── audio.py             # 오디오 로드, 멜 스펙트로그램
│   ├── model.py             # 인코더·디코더 신경망 (PyTorch)
│   ├── decoding.py          # 디코딩 옵션, 빔 서치, 토큰 필터
│   ├── transcribe.py        # 긴 오디오를 30초 구간으로 나눠 인식하는 상위 함수
│   ├── tokenizer.py, timing.py, utils.py, triton_ops.py, version.py
│   ├── normalizers/         # 텍스트 정규화 (평가용)
│   └── assets/              # 토크나이저 어휘, 멜 필터 (gpt2.tiktoken, multilingual.tiktoken, mel_filters.npz)
├── tests/                   # 단위 테스트 (audio, tokenizer, timing, transcribe, normalizer)
├── notebooks/, data/        # 예제와 데이터
├── pyproject.toml, requirements.txt, MANIFEST.in
├── README.md, model-card.md, CHANGELOG.md, LICENSE
└── .github/, .pre-commit-config.yaml, .flake8
```

### 2.2 주요 모듈과 규모

| 파일 | 줄 수 | 역할 |
|---|---|---|
| `decoding.py` | 826 | `DecodingOptions`, `GreedyDecoder`, `BeamSearchDecoder`, `DecodingTask`, 토큰 필터 |
| `transcribe.py` | 623 | `transcribe()`: 30초 윈도를 이동하며 인식, 온도 폴백, 이전 텍스트 조건 |
| `tokenizer.py` | 395 | 토크나이저 |
| `timing.py` | 388 | 단어 단위 타임스탬프 |
| `model.py` | 352 | `AudioEncoder`, `TextDecoder`, `Whisper` |
| `utils.py` | 329 | 출력 형식(txt, srt 등)과 보조 함수 |
| `__init__.py` | 161 | `load_model()`, 모델 크기별 다운로드 주소 |
| `audio.py` | 157 | `load_audio()`, `pad_or_trim()`, `log_mel_spectrogram()` |

(줄 수는 `wc -l` 결과입니다.)

### 2.3 의존성 (`requirements.txt`)

`numba`, `numpy`, `torch`, `tqdm`, `more-itertools`, `tiktoken`, 그리고 Linux x86_64에서는 `triton`.
**FFmpeg 명령줄 프로그램이 별도로 필요합니다.** `audio.py`의 `load_audio()`가 `ffmpeg`를 하위 프로세스로 실행해
모노·16 kHz로 변환합니다.

### 2.4 모델 가중치

`__init__.py`의 `_MODELS` 딕셔너리에 크기별(tiny, base, small, …) `.pt` 파일 다운로드 주소가 있고,
기본 저장 위치는 `~/.cache/whisper`입니다. (우리 환경에서 `base.pt` 139 MB, `small.pt` 462 MB가 이곳에 저장되었습니다.)
README의 표에 따르면 small 모델은 파라미터 244 M, 필요 VRAM 약 2 GB입니다.

### 2.5 처리 흐름

```
오디오 파일
  └─ load_audio()               ffmpeg 하위 프로세스로 16 kHz mono 변환 (audio.py)
      └─ log_mel_spectrogram()  멜 스펙트로그램 (PyTorch)
          └─ 30초 구간마다 반복 (transcribe.py)
              └─ decode_with_fallback()   온도 목록을 차례로 시도
                  └─ model.decode()       인코더 → 디코더(빔 서치) (decoding.py, model.py)
          └─ 구간별 텍스트·타임스탬프 결합 → 결과
```

`transcribe()`의 기본값 중 측정과 관련된 것:

- `temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)`: 품질 기준(압축률 2.4, 로그확률 -1.0)을 못 넘으면 더 높은 온도로 **다시 디코딩**합니다.
- `condition_on_previous_text=True`: 앞 구간 텍스트를 다음 구간의 프롬프트로 사용합니다.

---

## 3. SYSTRAN/faster-whisper

### 3.1 디렉터리 구조

```
faster-whisper/
├── faster_whisper/          # 핵심 파이썬 패키지
│   ├── __init__.py
│   ├── audio.py             # PyAV로 오디오 디코딩
│   ├── feature_extractor.py # 멜 스펙트로그램 (NumPy)
│   ├── transcribe.py        # WhisperModel, BatchedInferencePipeline
│   ├── tokenizer.py, vad.py, utils.py, version.py
│   └── assets/              # VAD 모델 등
├── tests/                   # test_transcribe, test_tokenizer, test_utils
├── benchmark/               # 속도·메모리·WER 측정 스크립트
├── docker/                  # Dockerfile, 예제 infer.py
├── requirements.txt, requirements.conversion.txt, setup.py, setup.cfg
└── README.md, CONTRIBUTING.md, LICENSE
```

### 3.2 주요 모듈과 규모

| 파일 | 줄 수 | 역할 |
|---|---|---|
| `transcribe.py` | 1985 | `WhisperModel`(인식 본체), `BatchedInferencePipeline`(배치 처리), 폴백·단어 타임스탬프 |
| `vad.py` | 390 | Silero VAD 기반 무음 구간 제거 |
| `tokenizer.py` | 326 | 토크나이저 (Hugging Face `tokenizers` 사용) |
| `feature_extractor.py` | 230 | `FeatureExtractor`: 멜 스펙트로그램 |
| `utils.py` | 151 | 모델 다운로드와 이름 매핑 (`_MODELS`) |
| `audio.py` | 129 | `decode_audio()` |

### 3.3 의존성 (`requirements.txt`)

`ctranslate2>=4.0,<5`, `huggingface_hub>=0.23`, `tokenizers>=0.13,<1`, `onnxruntime>=1.14,<2`, `av>=11`, `tqdm`.
**PyTorch가 필요 없고, FFmpeg를 따로 설치하지 않아도 됩니다.** PyAV 패키지에 FFmpeg 라이브러리가 들어 있어
`audio.py`가 직접 디코딩합니다. (`setup.py` 기준 Python 3.9 이상)

### 3.4 모델 가중치

`utils.py`의 `_MODELS`가 `"small": "Systran/faster-whisper-small"`처럼 Hugging Face 저장소 이름에 연결됩니다.
Whisper 원본 가중치를 CTranslate2 형식으로 변환한 것이며, 처음 사용할 때 Hugging Face Hub에서 내려받습니다.

### 3.5 처리 흐름

```
오디오 파일
  └─ decode_audio()             PyAV로 디코딩·리샘플 (audio.py)
      └─ FeatureExtractor()     멜 스펙트로그램 (NumPy, feature_extractor.py)
          └─ WhisperModel.transcribe()   (transcribe.py)
              └─ generate_segments() → generate_with_fallback()
                  └─ ctranslate2.models.Whisper.generate()   C++ 추론 엔진
          └─ 결과는 제너레이터로 반환
```

**제너레이터 반환:** `transcribe()`는 `(segments, info)`를 돌려주며, `segments`를 순회할 때 실제 인식이 진행됩니다.
그래서 우리 측정 스크립트는 제너레이터를 끝까지 순회하는 시간까지 처리 시간에 포함합니다.

`WhisperModel(...)` 생성자의 측정 관련 인자: `compute_type`(기본 `"default"`, 예: `float32`, `int8`),
`cpu_threads`(0이면 라이브러리 기본값, 문서 설명에는 CPU에서 4).
`transcribe()`의 `temperature` 기본값도 목록(폴백)이고, `condition_on_previous_text` 기본값은 `True`입니다.

### 3.6 `benchmark/` 폴더

| 파일 | 내용 (코드에서 확인한 것) |
|---|---|
| `speed_benchmark.py` | `timeit`으로 반복 측정하고 최솟값을 출력 |
| `memory_benchmark.py` | `memory_profiler`로 메모리 측정, 옵션으로 GPU 메모리(`py3nvml`) |
| `wer_benchmark.py` | LibriSpeech 영어 데이터, `large-v3`, `device="cuda"`로 WER 계산 |
| `evaluate_yt_commons.py`, `utils.py`, `normalizer.json` | 보조 |

---

## 4. 두 도구 비교

| 항목 | openai/whisper | faster-whisper |
|---|---|---|
| 추론 엔진 | PyTorch | CTranslate2 (C++ 추론 엔진) |
| 오디오 디코딩 | `ffmpeg` 명령줄 (별도 설치) | PyAV (FFmpeg 라이브러리 내장) |
| 멜 스펙트로그램 | PyTorch | NumPy |
| 가중치 형식 | OpenAI `.pt` | CTranslate2 변환본 (Hugging Face) |
| 정밀도 선택 | fp32/fp16 | `compute_type`으로 float32, int8 등 |
| 결과 반환 | 리스트(딕셔너리) | 제너레이터 |
| 주요 의존성 | torch, numba, tiktoken | ctranslate2, onnxruntime, av |
| 이 프로젝트에서의 영향 | 프로세스에 PyTorch가 올라가 RAM 사용량이 큼 | PyTorch 불필요, RAM이 적음 |

faster-whisper의 README는 CTranslate2로 Whisper를 다시 구현해 "같은 정확도에서 최대 약 4배 빠르고 메모리를 덜 쓴다"고 설명합니다.

---

## 5. 이 분석이 측정 설계에 준 시사점

1. **디코딩 기본값이 서로 다른 동작을 만들 수 있다.** 두 도구 모두 기본값이 온도 폴백 목록과
   `condition_on_previous_text=True`이므로, 기본값으로 실행하면 일부 구간을 다시 디코딩해 시간과 결과가 흔들릴 수 있다.
   그래서 최종 측정은 `temperature=0.0`, `condition_on_previous_text=False`, `beam_size=5`로 고정했다.
   (처음의 기본값 측정과 최종 측정의 시간 차이가 이 때문인지는 확인하지 못했다.)
2. **제너레이터를 끝까지 순회해야 한다.** 그렇지 않으면 faster-whisper의 처리 시간이 과소 측정된다.
3. **FFmpeg 의존성이 다르다.** Whisper는 시스템 FFmpeg, faster-whisper는 PyAV 내장 라이브러리를 쓴다.
   우리는 입력을 미리 16 kHz mono WAV로 맞춰서 오디오 디코딩 조건 차이를 줄였다.
4. **RAM 비교에는 PyTorch 적재 비용이 포함된다.** Whisper 프로세스는 PyTorch를 불러오므로 그만큼의 메모리가 들어간다.
   이는 실제 사용 시 비용이므로 그대로 포함했고, 프로세스를 도구마다 새로 시작해 값이 섞이지 않게 했다.
5. **PyAV 19 호환성 문제.** 설치된 PyPI 1.2.1에서는 `metadata_errors` 오류가 발생했다. 현재 main 브랜치의
   `audio.py`에는 "PyAV 19에서 `metadata_errors`가 제거되어, 이전 버전에서만 전달한다"는 주석과 함께
   이를 피하는 코드(`_AV_OPEN_KWARGS`)가 있다. 즉 원본 프로젝트에서도 이 문제를 수정했다.
   우리는 릴리스 버전을 쓰므로 `av==18.1.1`로 고정해 해결했다.

---

## 6. 원본의 측정 자료와 우리 측정의 차이

faster-whisper의 README에는 13분 길이 오디오를 대상으로 한 비교표가 있다. CPU(small 모델) 표는 다음과 같다.
(Intel Core i7-12700K, 8스레드, 표에 쓰인 버전은 openai/whisper v20240930, faster-whisper v1.1.0)

| 구현 | 정밀도 | beam | 시간 | RAM |
|---|---|---|---|---|
| openai/whisper | fp32 | 5 | 6분 58초 | 2335 MB |
| faster-whisper | fp32 | 5 | 2분 37초 | 2257 MB |
| faster-whisper | int8 | 5 | 1분 42초 | 1477 MB |

이 표의 fp32 시간 비율은 약 2.7배(418초 / 157초)다. 우리 측정(248초 오디오, 4스레드, VMware)은 약 3.4배였다.
README의 "최대 약 4배"는 이 표의 CPU 값과도 다르다. 환경과 버전이 다르므로 값을 직접 비교할 수는 없고,
**공개 수치를 그대로 적용하기 어렵다**는 우리 프로젝트의 문제의식을 뒷받침한다.

| 구분 | 원본 `benchmark/` 스크립트 | 이 프로젝트 |
|---|---|---|
| 장치 | GPU 중심 (WER 스크립트는 `device="cuda"`) | CPU만 사용 |
| 언어·데이터 | 영어 (LibriSpeech) | 한국어 (Zeroth-Korean) |
| 비교 대상 | faster-whisper 단독 | Whisper와 faster-whisper를 같은 조건으로 |
| 지표 | 시간, 메모리, WER (각각 별도 스크립트) | 시간, 최대 RAM, WER, CER를 한 번의 실행에서 CSV로 기록 |
| 프로세스 | 같은 프로세스에서 반복 | 측정마다 새 프로세스 (RAM 오염 방지) |

---

## 7. 원본 대비 팀의 추가·수정 요약

- 원본 소스는 수정하지 않았다. 두 도구를 라이브러리로 호출한다.
- 직접 만든 부분: `scripts/run_single.py`(측정), `scripts/summarize.py`(요약), `scripts/prepare_zeroth_subset.py`(데이터),
  `src/subtitle_bench/`(영상 → WAV → 자막 파이프라인), 통합 계약서와 측정 절차 문서.

## 8. 한계

- 코드를 모두 읽은 것이 아니라 구조, README, 주요 함수의 호출 경로 중심으로 분석했다.
- 분석한 커밋은 main 최신이며, 우리가 설치한 릴리스(whisper 20250625, faster-whisper 1.2.1)와 정확히 같은 코드가 아닐 수 있다.
