# 측정 절차 (Measurement Protocol)

Whisper와 faster-whisper의 처리 시간, 최대 RAM, WER, CER을 같은 조건에서 비교하기 위한
측정 절차와 지표 정의입니다. `docs/HUNG_CONTRACT.md`에서 "팀이 정해야 할 사항"으로 남겨 둔
항목을 이 문서에서 정리합니다. (`[확인 필요]` 표시는 두 팀원의 합의가 필요한 항목입니다.)

---

## 1. 목적과 범위

- 목적: GPU 없는 Linux CPU 환경에서 두 도구를 같은 입력·같은 설정으로 비교하여 도구 선택의 근거를 제공한다.
- 범위: 한국어 음성 1개, small 모델, CPU 4스레드 환경에서 Whisper fp32, faster-whisper fp32 및 faster-whisper int8을 비교한다.
- 제외: GPU, 다른 모델 크기, 모델 다운로드 시간, FFmpeg 음성 추출 시간.
---

## 2. 고정 설정

두 도구에 아래 설정을 동일하게 적용한다. 비교 실험 중에는 바꾸지 않는다.

| 항목 | 값 | 비고 |
|---|---|---|
| 모델 크기 | small | base는 한국어 인식률이 낮아 점검용으로만 사용 |
| 장치 | CPU | GPU 사용 안 함 |
| 정밀도 | fp32 / int8 | Whisper는 fp32만 측정하고, faster-whisper는 fp32와 int8을 각각 측정한다. |
| 스레드 수 | 4 | Whisper는 `torch.set_num_threads(4)`, faster-whisper는 `cpu_threads=4` |
| 언어 | ko | 자동 감지를 쓰지 않는다 |
| beam_size | 5 | 두 도구 모두 명시 |
| temperature | 0.0 | 계약서 기본값 |
| condition_on_previous_text | False | 계약서 기본값 |
| 작업 | transcribe | 번역하지 않는다 |

설정을 맞춰도 두 도구의 디코더 내부 구현까지 같다는 보장은 없다. (계약서에도 같은 내용이 있다.)

---

## 3. 데이터

- 출처: Zeroth-Korean (OpenSLR SLR40), CC BY 4.0, 테스트셋의 앞 22문장
- 생성: `python3 scripts/prepare_zeroth_subset.py`
  - 문장 사이에 0.4초 무음을 넣어 이어 붙이고, 약 240초가 넘으면 멈춘다.
  - 결과: `data/audio/zeroth_subset.wav` (16 kHz, mono, PCM 16-bit, 약 248초), `data/ground_truth.txt` (22줄)
- WAV는 Git에 올리지 않고 위 스크립트로 다시 만든다. 정답 파일은 Git에 포함한다.
- 정답은 제3자가 만든 것이며, Whisper가 만든 자막을 정답으로 쓰지 않았다. (계약서 요구사항)
- 한계: 실제 강의 영상이 아니라 낭독 음성이다.

---

## 4. 지표 정의

### 4.1 처리 시간

한 번의 측정은 **새 Python 프로세스 1개**에서 이루어지며 두 값을 따로 기록한다.

| 열 | 정의 |
|---|---|
| `Load_Sec` | 모델을 메모리에 올리는 데 걸린 시간 (`perf_counter`) |
| `Transcribe_Sec` | `transcribe` 호출에 걸린 시간 (`perf_counter`) |

- Whisper의 `Transcribe_Sec`에는 오디오 읽기와 디코딩이 포함된다.

계약서에서는 프로세스 전체 시간(Python 시작, import, 모델 로드, 인식, 해시 계산, 출력 기록)을 측정하도록 제안했으나, 본 프로젝트에서는 모델 로드 시간(`Load_Sec`)과 음성 인식 시간(`Transcribe_Sec`)을 구분하여 측정했다. 따라서 본 보고서의 처리 시간은 전체 프로세스 실행 시간이 아닌 음성 인식 단계의 시간이며, 이 측정 범위의 차이를 고려하여 결과를 해석한다.
- faster-whisper는 결과가 제너레이터로 반환되므로, 모든 구간을 끝까지 순회하는 시간까지 `Transcribe_Sec`에 포함한다.
  (순회하지 않으면 실제 인식이 일어나지 않아 시간이 과소 측정된다.)
- 제외: Python 시작과 `import` 시간, 모델 다운로드, FFmpeg 음성 추출, WER 계산.
- 요약에서 `Load_Sec`은 Run 0을 제외한 모든 실행의 평균과 표준편차를 사용한다. `Load_N`은 실제 계산에 사용한 실행 횟수를 나타낸다.

### 4.2 최대 RAM

- 측정: `resource.getrusage(RUSAGE_SELF).ru_maxrss` (Linux에서 KB 단위) ÷ 1024 → MB
- 대상: 측정 프로세스 전체의 최대 상주 메모리(import, 모델, 오디오 포함)
- 프로세스를 도구마다 새로 시작하므로 이전 실행의 값이 섞이지 않는다. (한 프로세스에서 두 모델을 연달아 실행하면 `ru_maxrss`는 줄지 않아 값이 오염된다.)
- 주의: Whisper는 PyTorch를 불러오므로 그만큼의 메모리가 포함된다. faster-whisper는 PyTorch가 필요 없다.
  이 차이도 실제 사용 시의 비용으로 보고 그대로 포함한다.

### 4.3 WER과 CER

- 계산: `jiwer.wer`, `jiwer.cer`
- 비교 대상: 정답 문장 22줄을 공백으로 이은 하나의 텍스트와 인식 결과 전체
- 정규화(정답과 인식 결과 모두 동일하게 적용):
  1. 유니코드 NFC 정규화
  2. 소문자로 변환
  3. 글자·숫자·밑줄·공백이 아닌 문자(구두점 등)를 공백으로 치환
  4. 연속된 공백과 줄바꿈을 공백 하나로 합침
- 정규화하지 않는 것: 숫자 표기(한글 ↔ 아라비아 숫자), 띄어쓰기 차이
  - 정답은 숫자를 한글로 적고(예: "삼 월"), 모델은 아라비아 숫자로 출력하는 경우가 있어 WER이 높게 나온다.
  - 한국어는 띄어쓰기만 달라도 단어 오류로 계산되므로, 문자 단위인 CER을 함께 보고한다.
  - 이 영향은 두 도구에 같게 작용하므로 비교의 공정성은 유지되지만 절대값은 높게 나온다.

---

## 5. 측정 절차

1. 다른 프로그램(브라우저 등)을 모두 닫는다. 두 도구를 동시에 실행하지 않는다.
2. 모델을 미리 내려받는다. (README 6.2)
3. 아래 순서로 **번갈아** 3회 반복한다. (온도·백그라운드 부하의 영향을 두 도구에 고르게 나눈다.)

```bash
for r in 1 2 3; do
  python3 scripts/run_single.py --model faster-whisper --size small --threads 4 --run $r
  python3 scripts/run_single.py --model whisper --size small --threads 4 --run $r
done
python3 scripts/summarize.py
```

4. 실패한 실행(0이 아닌 종료 코드)은 통계에서 제외하고 원인을 기록한다. 계약서의 규칙과 같다.
5. `--run 0`은 점검(워밍업)용이며, `summarize.py`는 `Run == 0`인 행을 계산에서 뺀다.
6. 측정 후 환경 정보를 저장한다.

```bash
PYTHONPATH=src python3 -m subtitle_bench doctor > results/environment_doctor.json
```

---

## 6. 산출물

| 파일 | 내용 |
|---|---|
| `results/results.csv` | 실행마다 한 줄: `Run, Model, Size, Compute, Threads, Audio, Load_Sec, Transcribe_Sec, Peak_RAM_MB, WER, CER` |
| `results/summary.csv` | 도구별 평균과 표준편차 (`N`, `Load_N`, `Load_SD`, `Transcribe_SD`, `RAM_SD` 포함) |
| `results/hyp/` | 각 실행의 인식 결과 텍스트 (`<모델>_<크기>_<정밀도>_run<번호>.txt`) |
| `results/environment_doctor.json` | CPU, OS, 패키지 버전 등 환경 정보 |
| `results/hung_whisper_small/` | `subtitle_bench`로 처리한 교차 검증 결과 |
| `results/archive_default_decoding/` | 기본 디코딩 설정으로 측정한 이전 결과 |
| `results/smoke_test_base.csv` | base 모델 점검 결과 (정식 결과 아님) |

---

## 7. 검증

- 교차 검증: 같은 오디오를 `subtitle_bench transcribe`(Whisper small)로 처리해 같은 정규화로 WER을 계산했다.
  **WER 0.2941, CER 0.0970**으로 `run_single.py`의 Whisper 결과와 일치했다.
- 결과 파일의 무결성은 `subtitle_bench verify <출력 폴더>`로 확인할 수 있다. (SHA-256 해시 검사)
- 설정 변경 이력: 처음 측정은 라이브러리 기본 디코딩 설정이었고, 계약서의 `temperature=0`,
  `condition_on_previous_text=False`에 맞춰 다시 측정했다. 두 측정은 같은 폴더 구조로 보관한다.

### 7.1 최종 결과와 이전 결과 비교
최종 fp32 비교에서 faster-whisper는 Whisper보다 처리 시간이 짧고 최대 RAM 사용량도 적었다. 추가로 faster-whisper의 int8을 측정한 결과, fp32보다 최대 RAM 사용량은 약 53.3% 감소했지만 처리 시간은 약 2.5배 길었다. WER과 CER은 두 정밀도 사이에 큰 차이가 없었다.

| 구분 | 도구 | 정밀도 | 처리 시간(초) | 최대 RAM(MB) | WER | CER |
|---|---|---|---|---|---|---|
| 최종(계약서 설정) | faster-whisper | fp32 | 51.95 ± 0.24 | 1403.0 ± 4.1 | 0.2916 | 0.0977 |
| 최종(계약서 설정) | Whisper | fp32 | 176.82 ± 7.6 | 1697.0 ± 0.1 | 0.2941 | 0.0970 |
| 추가 실험 | faster-whisper | int8 | 130.06 ± 1.8 | 655.7 ± 0.3 | 0.2941 | 0.0963 |
| 이전(기본 설정) | faster-whisper | fp32 | 69.25 ± 5.66 | 1478.0 ± 0.2 | 0.3069 | 0.0998 |
| 이전(기본 설정) | Whisper | fp32 | 214.37 ± 3.63 | 1868.9 ± 8.2 | 0.3069 | 0.0998 |

int8은 faster-whisper의 추가 실험이며, Whisper와의 직접적인 정밀도 비교는 아니다. 따라서 최종 fp32 비교와 int8 추가 실험을 구분하여 제시한다.

최종 설정과 이전 기본 설정을 비교했을 때 faster-whisper가 더 빠르고 RAM을 적게 사용하는 경향은 동일했다. 다만 두 측정 사이의 절대 시간 차이가 디코딩 설정 때문인지, 측정 당시의 시스템 부하 때문인지는 확인하지 못했다. 보고서에는 최종 결과를 사용한다.

---

## 8. 알려진 한계

- 가상 머신(VMware)에서 측정했다. 물리 머신에서는 값이 달라질 수 있다.
- 오디오 1개(약 248초)의 낭독 음성이다. 실제 강의 영상은 아니다.
- small 모델, CPU 4스레드 환경에서 Whisper fp32와 faster-whisper fp32 및 int8만 측정했다.
- 3회 반복이므로 표준편차는 참고용이다. (Whisper 처리 시간은 실행 간 편차가 비교적 크다.)
- 두 도구의 WER 차이(0.25%p)는 이 데이터 규모에서 의미 있는 차이로 보지 않는다.
- 계약서의 시간 측정 경계(4.1)와 현재 측정 방식이 다르다.

---

## 9. 합의가 필요한 사항

| 항목 | 현재 상태 |
|---|---|
| 시간 측정 경계 (프로세스 전체 vs 구간 분리) | `[확인 필요]` 현재는 구간 분리 |
| faster-whisper 실행기 담당 | `scripts/run_single.py`에 구현됨. 계약서 갱신 필요 |
| 최종 모델 크기와 평가 오디오 | small과 Zeroth-Korean 22문장으로 진행 중 |
| 정답 문장 검토 | 제3자 데이터를 사용. 공동 검토 기록은 아직 없음 |
| 반복 횟수와 워밍업 | 3회, `--run 0`은 제외 |
| RAM 측정 방법 | `ru_maxrss` (`/usr/bin/time -v`로 교차 확인은 선택 사항) |
| `pyproject.toml`의 Python 버전 범위 | 3.14에서 `pip install -e .`가 거부됨. 범위 조정 협의 필요 |
