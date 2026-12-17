# sorimd 실전 사용 가이드

일상적인 회의·강의 `.m4a` 녹음 변환, GUI 녹음, 다중 파일 일괄 처리, LLM 후처리 연동까지 자주 쓰는 흐름만 모은 가이드입니다.

---

## 1. 상황별 바로 쓰는 명령어 (치트시트)

> 아래 예시는 `sorimd` 프로젝트 폴더 기준입니다. (`uv tool install --editable .` 등록 시 앞의 `uv run ` 생략 가능)

### ① 회의/강의 `.m4a` 1개 변환 (Cohere Transcribe 2 · 오프라인 자동 기본)
```powershell
uv run sorimd transcribe "C:\recordings\meeting.m4a" `
  -o ".\transcripts" `
  --glossary-file ".\glossary.txt"
```
* `--engine` 기본값이 `auto`, `--model` 기본값이 `cohere-2`, 네트워크 기본값이 `--offline`입니다. `setup-crispasr`이 완료된 PC에서는 실행 직전 가용 RAM을 확인해 **고품질 `cohere-2-q8_0`(~4.4GB)** 또는 **저메모리 `cohere-2-q5_k`(~2.9GB)**를 자동 선택하고, Vulkan GPU(미지원 시 CPU) + 완전 오프라인(HTTP 0)으로 실행합니다.
* **출력**: 별도 옵션 없이 지정한 폴더에 `meeting.transcript.md`(LLM 요약 입력용)와 `meeting.transcript.json`(세그먼트·타임스탬프 원본)이 **기본으로 함께 생성**되고, `stdout`에 실행 요약 JSON이 출력됩니다.
* `-o`를 생략하면 입력 `.m4a` 파일과 **같은 폴더**에 저장됩니다.

### ② 녹음 파일 2~3개 한 번에 순차 변환 (16GB RAM 안전)
```powershell
uv run sorimd transcribe rec1.m4a rec2.m4a rec3.m4a `
  -o ".\transcripts"
```
* 또는 폴더 통째로 지정: `uv run sorimd transcribe "C:\recordings\today\"`
* 기본이 `--skip-existing`이라 중간에 꺼져도 **이미 변환된 파일은 자동 스킵**하고 남은 파일만 이어서 처리합니다. (다시 덮어쓰려면 `--overwrite`)

### ③ GUI로 녹음부터 STT까지 한 방에 (일반 사용자용 간편 화면)
```powershell
uv run sorimd gui
```
* **기본 저장 폴더**: `~/Recordings` (예: `C:\Users\<계정>\Recordings`, OneDrive 자동 동기화 폴더 회피 / `-o` 옵션 또는 설정에서 변경 가능하며 마지막 설정 자동 기억)
* **녹음 전 `[🎤 마이크 점검]`**: 5초 테스트 녹음 → 음량(dBFS)·찢어짐(클리핑)·AI 잡음감소/개인 모드 자동 진단 + **방금 녹음 바로 들어보기** + **Windows / macOS / Linux** OS별 마이크 설정 가이드 제공
* **사고 방지 실시간 스트리밍 회의 녹음**:
  * Windows WASAPI 실제 마이크만 깔끔하게 표시(`Microsoft 사운드 매퍼` 중복 제거)
  * **화상회의 소리(PC 출력) 함께 녹음 (Windows WASAPI Loopback)**: 체크박스 하나로 내 마이크 + PC 출력(Zoom · Teams · Google Meet 상대방 소리)을 이어폰·헤드셋 착용 상태에서도 동시 믹싱 녹음 (별도 가상 케이블 불필요, 실시간 마이크/PC 출력 dB 동시 표시)
  * **실시간 디스크 스트리밍(`.wav.part`) + 백그라운드 `.m4a` 인코딩**: 녹음 중 RAM을 고정 수 MB로 유지하고, 녹음 종료 시 UI 멈춤 없이 `.m4a`로 저장합니다.
  * **비정상 종료 자동 복구**: 녹음 중 앱/PC가 갑자기 꺼져도 직전 1~5초까지 `.wav.part`로 디스크에 남으며, 다음 `sorimd gui` 실행 시 `.m4a`로 복구할지 자동으로 물어봅니다.
  * **Windows 자동 절전 방지**: 녹음 및 STT 변환(CLI·GUI) 중 OS 자동 절전 진입을 방지합니다(단, 노트북 덮개를 물리적으로 닫았을 때 동작은 Windows 전원 설정을 따름).
  * 실시간 **dBFS 미터 · 찢어짐(클리핑) 경고 · 무음/음소거(Mute)/장치 끊김 실시간 경고** (시작 후 5초 무음, 녹음 중 15초 완전 무음, 콜백 중단 즉시 알림 + 디스크 여유공간 1GB 미만 사전 경고)
  * **`⏸ 일시정지 / ▶ 이어서 녹음`** 지원 + 10초 이상 녹음 중 **`■ 녹음 종료`** 클릭 시 확인 창 표시(실수로 녹음이 끊기는 사고 방지)
* **녹음 파일 목록 & 결과 뷰어**: 저장 폴더의 녹음 파일을 최신순으로 표시하고, **`▶ 들어보기` · `✏ 이름 변경`**(`.transcript.md`/`.json` 동시 변경) · **`⚡ 선택 파일 STT 변환` · `📄 결과 열기`**를 바로 실행
  * 결과 뷰어에서 **`[HH:MM:SS]` 타임스탬프를 클릭하면 해당 시점의 녹음을 바로 재생**해 애매한 구간을 3초 만에 귀로 확인할 수 있습니다.
  * 설정에 LLM 교정표(`context.md`)를 등록해 두면 **`🤖 LLM 회의록용 복사`** 한 번으로 `정리 지침 + 교정표 + 전사 본문`이 한꺼번에 복사됩니다.
* **고급 설정 & 원클릭 상태·업데이트 (`[⚙ 설정]`)**:
  * **기본 설정 탭**: 엔진·모델·언어·용어집(`glossary.txt`)·LLM 교정표(`context.md`)·저장 폴더
  * **상태 · 업데이트 · 모델 탭**: 현재 버전/Git 커밋 및 **`🔄 최신 여부 확인`(`up-to-date`)** · 원클릭 업데이트, CrispASR 런타임 및 Cohere 2 모델(`Q8_0`/`Q5_K`/`Nano`) 원클릭 다운로드

### ④ 변환 전에 녹음 길이 & 예상 소요 시간만 미리 확인 (`probe`)
```powershell
uv run sorimd probe "C:\recordings\meeting.m4a"
```

### ⑤ 빠른 주고받기/끼어들기가 많은 회의 (발화별 촘촘한 타임스탬프)
```powershell
uv run sorimd transcribe "meeting.m4a" --layout segments
```

### ⑥ 저메모리 · 초고속 · CPU · 레거시 Whisper 모드 선택
```powershell
# 16GB 저메모리 2B Q5_K 명시 지정
uv run sorimd transcribe "meeting.m4a" --model cohere-2-q5_k

# 초고속·초경량 450M Nano (504MB, 24~35배속)
uv run sorimd transcribe "meeting.m4a" --model cohere-2-nano

# Vulkan GPU 없이 CPU로 실행 (Cohere 2 CPU도 7~24배속)
uv run sorimd transcribe "meeting.m4a" --no-gpu

# 레거시 Whisper 모델 사용 시
uv run sorimd transcribe "meeting.m4a" --model large-v3-turbo
```

---

## 2. 실행 화면 (`stdio`) 읽는 법

`transcribe` 실행 시 `stderr`로 아래 정보가 순서대로 표시됩니다:

1. **실행 설정 배너**: 엔진, 디바이스(`vulkan`/`cpu`), 모델, 언어, VAD, 오프라인 여부, 스레드, 현재 CPU/RAM
2. **파일 오픈 직후**: 오디오 길이·코덱·용량 + **초기 예상 소요 시간과 완료 예상 시각(`ETA`)**
3. **진행률 (`progress`)**: 5% 또는 15초마다 `진행률(%) · 오디오 위치 · 경과 시간 · 남은 시간(rem) · 완료 예상 시각(ETA) · CPU% · 앱/시스템 RAM`
4. **완료 요약**: 실제 소요 시간, `RTF`(실시간 대비 배율; `0.10x`면 10배속), 세그먼트 수, 글자 수, 저장 경로

---

## 3. 생성되는 파일 활용법

| 파일 | 내용 | 주요 용도 |
|---|---|---|
| `<이름>.transcript.md` | YAML frontmatter(모델·길이·일시) + `[HH:MM:SS - HH:MM:SS]` 시간대별 문단 + `*(침묵 N초)*` 마커 | **LLM에 넣어 회의록/강의노트 정리**, 사람 열람 |
| `<이름>.transcript.json` | 모든 세그먼트의 `start`, `end`, `gap_from_prev`, `avg_logprob`, `no_speech_prob` | 오인식 구간(`avg_logprob` 낮은 곳) 발굴, 포맷 재가공 |

### LLM 정리 단계 연결 팁
* STT 결과 `.transcript.md`와 사내 오인식 교정표(`context.md`)를 함께 LLM에 주면 깨진 고유명사 교정 + 안건별 요약 + 액션 아이템 추출까지 깔끔하게 마무리됩니다.
* 상세 방법: [docs/korean-tuning-and-glossary.md](korean-tuning-and-glossary.md)

---

## 4. 자주 쓰는 옵션 요약

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `-e, --engine` | `auto` | `auto`(`cohere-2*`는 `crispasr`, Whisper 모델은 `whisper-cpp`/`faster-whisper`), 또는 명시 지정 |
| `-m, --model` | `cohere-2` | 기본 `cohere-2`(실행 직전 RAM 체크로 `Q8_0`/`Q5_K` 자동 선택), `cohere-2-q8_0`, `cohere-2-q5_k`, `cohere-2-nano`, 레거시 `large-v3-turbo` 등 |
| `-l, --language` | `ko` | 한국어 고정 (자동 감지는 `auto`) |
| `-o, --output-dir` | 입력 파일 폴더 | 결과 `.transcript.md`/`.json` 저장 폴더 |
| `--glossary-file` | 없음 | 용어집 `.txt` (한 줄에 단어 1개, `#` 주석 무시) |
| `--hotwords-boost` | `1.0` | `[crispasr]` 용어집 logit boost 강도 (반복 루프 방지용 보수 기본값 `1.0`) |
| `--transcript-mode` | `verbatim` | `[crispasr]` `verbatim`(원문 유지) 또는 `clean`(영어 필러 등 정리) |
| `--prompt` | 없음 | `[whisper 계열]` 회의 주제 1줄 힌트 *(Cohere 2에서는 미지원 경고 출력)* |
| `--layout` | `paragraphs` | `paragraphs`(시간대 문단), `segments`(발화 줄 단위), `plain`(타임스탬프 없음) |
| `--paragraph-gap` | `2.5` | 새 시간대 문단을 여는 침묵 간격(초) |
| `--silence-marker-sec` | `8.0` | `*(침묵 N초)*` 표시 기준(초, `0`이면 비활성화) |
| `--no-gpu` | `False` | `[crispasr / whisper-cpp]` Vulkan GPU 대신 CPU 강제 사용 |
| `--beam-size` | `5` | `[whisper 계열]` `2`~`3`으로 낮추면 CPU 속도 20~35% 향상 |
| `--offline / --online` | `--offline` | 기본 완전 오프라인(네트워크 요청 0, 미캐시 시 종료 코드 `3`). 자동 다운로드 허용 시 `--online` |
| `--skip-existing / --overwrite` | `--skip-existing` | 기존 결과 파일 유지 vs 덮어쓰기 |

---

## 5. LLM / Agent Skill 연동 규약

* 에이전트가 `sorimd --help`와 `sorimd transcribe --help`만 읽고 바로 호출할 수 있게 설계되어 있습니다.
* `sorimd transcribe`는 **기본 오프라인**이며 **항상 `.transcript.md` + `.transcript.json`을 저장**합니다. **`stdout`에는 단일 JSON 실행 요약만**, 진행률과 로그는 모두 **`stderr`로** 분리됩니다. (조회 명령 `doctor`, `models`, `probe`는 `--json` 옵션 지원)
* 종료 코드: `0`(성공/스킵), `1`(실행 오류), `2`(인자/파일 오류), `3`(모델 미캐시 — `setup-crispasr` / `models pull` 또는 `--online` 필요).
