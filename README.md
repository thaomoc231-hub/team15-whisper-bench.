# team15-whisper-bench

Linux CPU 환경에서 **Whisper**와 **faster-whisper**를 동일 조건으로 비교 측정하는 도구
(Whisper vs faster-whisper benchmark on Linux CPU)

- 과목: 오픈소스기초설계 03분반, 팀 15
- 팀원: 응웬 티 후에 (20243542), 레꽝흥 (20233408)

---

## 1. 프로젝트 개요 (Overview)

**문제.** 강의 영상의 자막을 직접 받아 적으면 시간이 많이 걸립니다. GPU가 없는 일반 PC에서
Whisper와 faster-whisper 중 어느 쪽이 적합한지 비교한 자료는 부족하고, 공개된 속도 수치는
측정 환경이 달라 그대로 적용하기 어렵습니다.

**해결.** FFmpeg로 음성을 추출하고, 두 도구를 같은 오디오·같은 모델·같은 설정으로 실행하여
**처리 시간, 최대 RAM, 단어 오류율(WER), 문자 오류율(CER)** 을 측정하고 CSV로 저장하는 도구를 만들었습니다.

```
영상/오디오 ── FFmpeg ──▶ 16 kHz mono WAV ──┬─▶ Whisper ────────┐
                                            └─▶ faster-whisper ─┴─▶ 측정(시간·RAM·WER·CER) ─▶ CSV
```

---

## 2. 측정 결과 요약 (Results)

조건: small 모델, fp32, CPU 4스레드, beam_size 5, temperature 0, 각 도구 3회 반복 측정,
오디오 1개(약 248초, 한국어 낭독 음성). 값은 평균 ± 표준편차입니다.

| 항목 | faster-whisper | Whisper |
|---|---|---|
| 처리 시간 (초) | **51.95 ± 0.24** | 176.82 ± 7.6 |
| 최대 RAM (MB) | **1403.0 ± 4.1** | 1697.0 ± 0.1 |
| 모델 로드 시간 (초) | 1.53 ± 0.06 | 2.21 ± 0.03 |
| WER | 0.2916 | 0.2941 |
| CER | 0.0977 | 0.0970 |

- faster-whisper는 Whisper보다 약 **3.4배 빠르고**, 최대 RAM을 약 **17% 적게** 사용했습니다.
  오디오 길이(248초) 대비 처리 시간은 faster-whisper 약 0.21배, Whisper 약 0.71배입니다.
- 두 도구의 WER·CER 차이(WER 0.25%p)는 매우 작아, 이 데이터에서는 **인식 품질이 비슷하다**고 해석합니다.
  오디오가 1개뿐이므로 어느 쪽이 더 정확하다고 결론짓지는 않습니다.

### 추가 실험: faster-whisper int8

faster-whisper의 int8 설정을 추가로 측정한 결과는 다음과 같습니다.

| 항목 | faster-whisper int8 |
|---|---:|
| 처리 시간 (초) | 130.06 ± 1.8 |
| 최대 RAM (MB) | 655.7 ± 0.3 |
| 모델 로드 시간 (초) | 3.76 ± 3.91 |
| WER | 0.2941 |
| CER | 0.0963 |

- fp32와 비교했을 때 최대 RAM 사용량은 약 53.3% 감소했지만, 처리 시간은 약 2.5배 길었습니다.
- WER은 0.2916에서 0.2941로, CER은 0.0977에서 0.0963으로 나타났습니다. 따라서 이 실험만으로 인식 정확도가 개선되거나 저하되었다고 단정할 수 없습니다.
- int8은 faster-whisper의 추가 실험이며, Whisper와의 직접적인 정밀도 비교는 아닙니다.
- int8의 모델 로드 시간은 실행 간 편차가 크므로 해석에 주의해야 합니다.

- 공개 자료의 "최대 약 4배 빠름"은 특정 CPU(i7-12700K)에서 측정된 값이며, 이 프로젝트의 환경
  (VMware 가상 머신, AMD Ryzen 5 150, 4스레드)에서는 약 3.4배였습니다.
- 원본 측정 파일: [`results/results.csv`](results/results.csv),
  요약: [`results/summary.csv`](results/summary.csv)

> 측정 방법과 정의는 [`docs/MEASUREMENT_PROTOCOL.md`](docs/MEASUREMENT_PROTOCOL.md)를 참고하세요.

---

## 3. 저장소 구조 (Repository structure)

```
team15-whisper-bench./
├── README.md
├── LICENSE                      # MIT
├── THIRD_PARTY_NOTICES.md       # 사용한 오픈소스의 라이선스 고지
├── requirements.txt             # 직접 사용하는 패키지 (버전 고정)
├── requirements-lock.txt        # 측정에 사용한 환경 전체 (pip freeze)
├── pyproject.toml
├── benchmark.py                 # 초기 측정 함수 모음 (현재 측정은 scripts/run_single.py 사용)
├── data/
│   ├── ground_truth.txt         # 정답 문장 22줄 (Zeroth-Korean)
│   └── README.md                # 데이터 출처·라이선스
├── scripts/
│   ├── prepare_zeroth_subset.py # Zeroth-Korean에서 약 248초 오디오와 정답 생성
│   ├── run_single.py            # 모델 1개를 1회 실행하고 측정값을 CSV에 기록
│   ├── summarize.py             # 반복 측정의 평균·표준편차 계산
│   └── acceptance.py
├── src/subtitle_bench/          # 영상 → WAV → 자막 생성 (FFmpeg + Whisper CPU)
├── docs/
│   ├── MEASUREMENT_PROTOCOL.md  # 측정 절차와 지표 정의
│   ├── HUNG_CONTRACT.md         # 두 구성 요소 사이의 통합 계약서
│   └── HUNG_SETUP_KO.md
├── examples/
├── tests/
└── results/
    ├── results.csv              # 측정 원본 (실행마다 한 줄)
    ├── summary.csv              # 평균·표준편차
    ├── hyp/                     # 각 실행의 인식 결과 텍스트
    ├── hung_whisper_small/      # Hung의 subtitle_bench 결과 (교차 검증용)
    ├── archive_default_decoding/# 기본 디코딩 설정으로 측정한 이전 결과 (보관)
    ├── environment_doctor.json  # 측정 환경 정보
    └── smoke_test_base.csv      # 파이프라인 점검용 (base 모델, 정식 결과 아님)
```

---

## 4. 팀의 기여와 사용한 오픈소스 (Contributions)

| 구분 | 담당 | 내용 |
|---|---|---|
| 측정·CSV | 응웬 티 후에 | `scripts/run_single.py`, `scripts/summarize.py`, 데이터 준비, 측정 결과 |
| 음성 추출·자막 생성 | 레꽝흥 | `src/subtitle_bench`, FFmpeg 음성 추출, Whisper CPU 실행, 통합 계약서, 테스트 |
| 공동 | 두 사람 | README, 문서, 결과 검토 |

**팀이 직접 만든 부분:** 두 도구를 같은 설정으로 실행하고 시간·최대 RAM·WER·CER을 재는 스크립트,
CSV 저장·요약, 데이터 준비 스크립트, 영상에서 자막까지 만드는 `subtitle_bench`.
**그대로 사용한 부분:** Whisper, faster-whisper, CTranslate2, FFmpeg, jiwer의 기존 기능.

---

## 5. 설치 (Installation, Ubuntu)

```bash
sudo apt update
sudo apt install -y ffmpeg python3-venv git

git clone https://github.com/thaomoc231-hub/team15-whisper-bench..git
cd team15-whisper-bench.        # 저장소 이름 끝에 점(.)이 있어 폴더 이름에도 점이 붙습니다

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

- 측정에 사용한 정확한 버전은 [`requirements-lock.txt`](requirements-lock.txt)에 있습니다.
- `av`는 반드시 19 미만이어야 합니다. (9절 참고)
- CPU 전용 PyTorch를 사용하므로 `requirements.txt` 맨 위에 PyTorch CPU 저장소 주소가 들어 있습니다.

---

## 6. 사용 방법 (Usage)

모든 명령은 저장소 루트에서 가상환경을 켠 상태(`source venv/bin/activate`)로 실행합니다.

### 6.1 데이터 준비

```bash
pip install datasets soundfile      # 이미 requirements.txt에 포함되어 있으면 생략
python3 scripts/prepare_zeroth_subset.py
```

Zeroth-Korean 테스트셋의 앞부분 22문장을 이어 붙여 `data/audio/zeroth_subset.wav`(16 kHz, mono)와
`data/ground_truth.txt`를 만듭니다. WAV 파일은 용량 때문에 Git에 올리지 않고 위 스크립트로 다시 만듭니다.


### 6.2 모델 미리 받기 (측정 시간에 다운로드가 섞이지 않도록)

```bash
python3 -c "import whisper; whisper.load_model('small')"
python3 -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='float32')"
python3 -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8')"
```

### 6.3 측정 실행

다른 프로그램을 모두 닫고, 세 가지 설정을 번갈아 3회 실행합니다.

```bash
for r in 1 2 3; do
  python3 scripts/run_single.py --model faster-whisper --size small --compute float32 --threads 4 --run $r
  python3 scripts/run_single.py --model whisper --size small --compute float32 --threads 4 --run $r
  python3 scripts/run_single.py --model faster-whisper --size small --compute int8 --threads 4 --run $r
done
python3 scripts/summarize.py
```

- 한 번의 측정은 **새 프로세스**에서 실행합니다. (같은 프로세스에서 두 모델을 실행하면 최대 RAM 값이 섞입니다.)
- `results/results.csv`는 계속 이어서 기록되므로, 새로 측정하기 전에 파일을 옮기거나 지우세요.
- CSV 열: `Run, Model, Size, Compute, Threads, Audio, Load_Sec, Transcribe_Sec, Peak_RAM_MB, WER, CER`

### 6.4 영상에서 자막 만들기 (`subtitle_bench`)

```bash
PYTHONPATH=src python3 -m subtitle_bench --help      # prepare, transcribe, run, verify, doctor, fetch-model
PYTHONPATH=src python3 -m subtitle_bench doctor      # 환경 정보 출력

PYTHONPATH=src python3 -m subtitle_bench transcribe \
  --audio data/audio/zeroth_subset.wav \
  --model ~/.cache/whisper/small.pt \
  --language ko --threads 4 --beam-size 5 \
  --output results/hung_whisper_small               # 출력 폴더는 미리 존재하면 안 됩니다

PYTHONPATH=src python3 -m subtitle_bench verify results/hung_whisper_small
```

각 하위 명령의 자세한 옵션은 `--help`와 [`docs/HUNG_CONTRACT.md`](docs/HUNG_CONTRACT.md)를 참고하세요.
`pyproject.toml`의 Python 버전 범위 때문에 Python 3.14에서는 `pip install -e .`가 거부되어
`PYTHONPATH=src`로 실행합니다. (9절 참고)

### 6.5 교차 검증

같은 오디오를 `subtitle_bench transcribe`(Whisper small)로 처리하고 같은 방식으로 WER을 계산한 결과
**WER 0.2941, CER 0.0970**으로, `scripts/run_single.py`의 Whisper 결과와 일치했습니다.
서로 독립적으로 만든 두 구현에서 같은 값이 나왔다는 점이 측정 방법의 신뢰성 근거입니다.

---

## 7. 실행 환경 (Environment)

| 항목 | 값 |
|---|---|
| OS | Ubuntu 26.04.1 LTS (VMware 가상 머신) |
| CPU | AMD Ryzen 5 150 with Radeon Graphics, 4스레드 사용 |
| RAM | 약 7.2 GiB |
| Python | 3.14.4 |
| 주요 패키지 | faster-whisper 1.2.1, CTranslate2 4.8.5, openai-whisper 20250625, torch 2.15.0+cpu, av 18.1.1, jiwer 4.0.0 |
| FFmpeg | 8.0.1 |

자세한 정보는 [`results/environment_doctor.json`](results/environment_doctor.json)에 있습니다.

---

## 8. 한계 (Limitations)

- 가상 머신에서 측정했습니다. 실제 PC(물리 머신)에서는 값이 달라질 수 있습니다.
- 오디오는 **낭독 음성 1개(약 248초)** 입니다. 실제 강의 영상이 아니며, 화자·잡음·말 속도가 다양한 경우는 다루지 못했습니다.
- small 모델, CPU 4스레드 환경에서 Whisper fp32와 faster-whisper fp32 및 int8만 측정했습니다. 다른 모델 크기와 GPU 환경은 다루지 않았습니다.
- 반복 횟수는 3회입니다. 일부 값(Whisper 처리 시간)은 편차가 있습니다.
- 정답 문장은 숫자를 한글로 표기하고 띄어쓰기가 다르기 때문에 WER이 높게 나옵니다.
  이 영향은 두 도구에 동일하게 적용되며, 띄어쓰기의 영향을 덜 받는 CER을 함께 보고합니다.
- 이전 측정(기본 디코딩 설정)과 현재 측정(계약서의 디코딩 설정)의 처리 시간이 모두 달랐지만 원인은 확인하지 못했습니다.
  이전 결과는 `results/archive_default_decoding/`에 보관되어 있습니다.

---

## 9. 문제 해결 기록 (Troubleshooting log)

| 문제 | 원인 | 해결 |
|---|---|---|
| faster-whisper 실행 시 `TypeError: open() got an unexpected keyword argument 'metadata_errors'` | PyAV 19에서 `metadata_errors` 인자가 제거되었는데 faster-whisper 1.2.1이 아직 사용함 | `pip install "av<19"` 후 `av==18.1.1`로 고정 |
| `pip install -e .`가 `requires a different Python` 오류 | `pyproject.toml`의 Python 범위가 3.14를 포함하지 않음 | `PYTHONPATH=src`로 실행 (범위 조정은 팀 협의 필요) |
| 첫 Whisper 실행의 모델 로드 시간이 비정상적으로 큼 | 첫 실행에서 모델 가중치를 다운로드함 | 6.2처럼 모델을 미리 받고, 요약 시 첫 실행의 로드 시간은 제외 |
| 한국어 환경에서 `lscpu` 출력에서 `Model name`을 찾는 `grep`이 빈 결과 | `lscpu`가 한국어로 출력됨 | `LC_ALL=C lscpu` 사용, 또는 `subtitle_bench doctor` 사용 |
| 푸시한 코드가 GitHub에 보이지 않음 | 저장소 이름 끝의 점(.) 때문에 점이 없는 다른 URL로 푸시함 | `git remote -v`로 URL 확인 후 올바른 주소로 변경 |
| `git push` 시 URL에 토큰 자리표시자가 남아 있음 | 원격 주소에 임시 문자열을 넣음 | `git remote set-url`로 정상 주소 설정, 토큰은 URL에 넣지 않음 |

---

## 10. 라이선스와 출처 (License and credits)

이 저장소의 코드는 [MIT License](LICENSE)입니다. 사용한 오픈소스와 데이터는 다음과 같습니다.
자세한 고지는 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)를 참고하세요.

| 구성 요소 | 용도 | 라이선스 | 출처 |
|---|---|---|---|
| Whisper | 음성 인식 | MIT | https://github.com/openai/whisper |
| faster-whisper | 음성 인식 | MIT | https://github.com/SYSTRAN/faster-whisper |
| CTranslate2 | faster-whisper 추론 엔진 | MIT | https://github.com/OpenNMT/CTranslate2 |
| FFmpeg | 음성 추출 | LGPL 2.1+ (일부 GPL) | https://ffmpeg.org/legal.html |
| jiwer | WER·CER 계산 | Apache 2.0 | https://github.com/jitsi/jiwer |
| Zeroth-Korean (OpenSLR SLR40) | 측정용 음성과 정답 | CC BY 4.0 | https://www.openslr.org/40 |

Zeroth-Korean: Lucas Jo (Atlas Guide Inc.), Wonkyum Lee (Gridspace Inc.).

---

## 11. 향후 계획 (Future work)

- 다른 모델 크기(base, medium) 측정
- 서로 다른 화자·잡음 조건의 오디오를 추가하고 실제 강의 영상으로 확장
- `subtitle_bench`에서 faster-whisper도 지원하도록 통합
- Docker 실행 환경
- 물리 머신에서의 재측정

---

## Web UI 실행 (Streamlit Demo)
CLI 환경뿐만 아니라 웹 브라우저에서 강의 영상(`.mp4`)이나 음성을 업로드하고 자막(`.srt`) 생성 및 성능 비교 결과를 시각적으로 확인할 수 있습니다.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Docker 실행 환경
다른 PC나 서버에서도 동일한 Linux + FFmpeg + Python 환경을 즉시 재현할 수 있습니다.

```bash
git clone [https://github.com/lequanghung2003/team15-whisper-bench..git](https://github.com/lequanghung2003/team15-whisper-bench..git)
cd team15-whisper-bench.

# 1. Docker 이미지 빌드 (이미지 이름에는 마침표 제외)
docker build -t team15-whisper-bench .

# 2. Web UI 컨테이너 실행
docker run --rm -p 8501:8501 team15-whisper-bench streamlit run app.py --server.address=0.0.0.0
```

## Docker
The Docker image uses Python 3.12 (torch 2.15.0+cpu is not available for Python 3.10).

    docker build -t team15-whisper-bench .
    docker run --rm -p 8501:8501 team15-whisper-bench streamlit run app.py --server.address=0.0.0.0

Verified: image build, 13 unit tests inside the container, and Streamlit web UI.
