# sorimd 개발 환경 셋업 가이드

`sorimd`의 코드를 수정·테스트하거나 새 기능을 개발할 때 참고하는 가이드입니다.

---

## 1. 사전 요구사항

- **OS**: Windows 11 (주요 타깃; macOS / Linux 기본 호환)
- **도구**: `git`, `uv` (Python 3.13은 `uv sync` 시 자동 설치·관리됨)
- 외부 `ffmpeg`, Visual Studio, CUDA, Vulkan SDK는 **필요 없습니다.**

---

## 2. 로컬 개발 환경 초기화

```powershell
git clone https://github.com/redjade/sorimd.git
cd sorimd

# Python 3.13 전용 .venv 생성 및 의존성(dev 포함) 설치
uv sync

# 단위 테스트 실행
uv run pytest -v
```

로컬에서 실제 STT 추론까지 테스트하려면 모델 캐시를 한 번 받아둡니다:

```powershell
# 기본 Cohere Transcribe 2 테스트용 (CrispASR Vulkan/CPU + Q8_0/Q5_K GGUF)
uv run sorimd setup-crispasr --both-quant

# (선택) 레거시 Whisper 백엔드 테스트용
uv run sorimd setup-vulkan
uv run sorimd models pull large-v3-turbo --engine faster-whisper
```

---

## 3. 실사용(안정판)과 로컬 개발판 분리 운영 (권장)

평소 업무에는 GitHub에서 설치한 **안정판**을 쓰고, 코드 수정은 `sorimd` 저장소 안에서 **`uv run`**으로 격리 테스트할 수 있습니다.

| 구분 | 명령 | 실행되는 코드 |
|---|---|---|
| **안정판 (전역 실사용)** | 아무 폴더에서 `sorimd gui` / `sorimd transcribe ...` | `uv tool install git+https://...`로 설치된 격리 환경 |
| **개발판 (로컬 테스트)** | `sorimd/` 폴더 안에서 `uv run sorimd gui` / `uv run pytest` | 현재 작업 중인 `src/sorimd/` (`.venv`) |

### 안정판 설치 및 로컬 개발 후 배포 사이클
```powershell
# 1) (최초 1회) 전역 안정판 설치
uv tool install git+https://github.com/redjade/sorimd.git

# 2) 로컬에서 코드 수정 & 테스트 (전역 안정판에 영향 없음)
cd sorimd
uv run pytest -v
uv run sorimd gui

# 3) 검증 완료 후 GitHub 반영 & 안정판 갱신
git add .
git commit -m "feat: ..."
git push
uv tool upgrade sorimd
# (버전 번호 변경 없이 최신 커밋 강제 반영 시)
# uv tool install --reinstall git+https://github.com/redjade/sorimd.git
```

### 캐시와 GUI 설정까지 완전히 분리해 테스트하고 싶을 때
기본적으로 안정판과 개발판은 `~/.cache/sorimd/`(모델 캐시·`gui-prefs.json`)를 공유합니다. GUI 설정이나 초기 미설치 상태를 깨끗하게 테스트하려면 `SORIMD_HOME`만 임시 경로로 지정하세요:

```powershell
$env:SORIMD_HOME = "$env:TEMP\sorimd-dev"
uv run sorimd gui
```

---

## 4. 프로젝트 구조

```text
sorimd/
├── pyproject.toml            # 패키지 메타데이터, 의존성, CLI 엔트리포인트 (sorimd)
├── README.md                 # 일반 사용자용 소개 및 빠른 시작
├── AGENTS.md                 # 에이전트/개발자 불변 원칙 및 문서 동기화 의무
├── TODO.md                   # 완료 이력 및 향후 검토 항목
├── docs/
│   ├── usage-guide.md                # 일반 사용자용 상세 사용법
│   ├── korean-tuning-and-glossary.md # 용어집 + LLM 오인식 교정표 가이드
│   ├── setup-new-laptop.md           # 새 Windows 11 노트북(AMD/Intel) 이관 가이드
│   └── development.md                # 이 문서 (개발 환경 셋업)
├── src/sorimd/
│   ├── cli.py                # Click 기반 자기서술형 CLI (--help, stdout JSON 계약)
│   ├── gui.py                # Tkinter/ttk 일반 사용자 GUI + 마이크 점검 + 내장 뷰어
│   ├── gui_prefs.py          # GUI 설정 영구 저장, 녹음 목록 조회, 쌍 파일 이름 변경
│   ├── recorder.py           # sounddevice WASAPI + PyAudioWPatch Loopback 스트리밍 녹음, 무음/끊김 감지, 크래시 복구, 타임스탬프 탐색 재생
│   ├── power.py              # Windows SetThreadExecutionState 기반 녹음·STT 중 자동 절전 방지
│   ├── updater.py            # 로컬 Git 저장소 / 설치형 패키지 최신 여부(up-to-date) 확인·업데이트 및 런타임/모델 상태 조회
│   ├── audio.py              # PyAV 기반 .m4a 프로빙 및 16kHz 디코딩 (무설치 ffmpeg)
│   ├── formatter.py          # YAML frontmatter + 침묵 기반 시간대 마크다운/JSON 렌더러
│   ├── telemetry.py          # 초기/실시간 ETA 계산 및 psutil CPU/RAM 모니터링
│   ├── models.py             # 데이터 모델 및 GGUF/GGML/CTranslate2 로컬 캐시 · RAM 자동 모델 선택
│   ├── crispasr_runtime.py   # SHA-256 검증 CrispASR(Vulkan/CPU) 런타임 설치 및 DLL 탐색
│   ├── vulkan.py             # vulkaninfo 감지 및 SHA-256 검증 whisper.cpp Vulkan 설치
│   ├── doctor.py             # 시스템/GPU/캐시 종합 진단
│   └── engines/
│       ├── base.py           # STTEngine 프로토콜, TranscribeConfig, 커스텀 예외
│       ├── __init__.py       # 엔진 레지스트리 및 auto 선택(resolve_engine_name)
│       ├── crispasr.py       # 기본 Cohere Transcribe 2.0 (crispasr.dll 세션 + 35s 청킹 + 10ms 단어 분할)
│       ├── whisper_cpp.py    # 레거시 whisper.cpp Vulkan AMD/Intel GPU 백엔드
│       └── faster_whisper.py # 레거시 CTranslate2 CPU int8 + Silero VAD 백엔드
└── tests/
    ├── test_audio.py         # 합성 .m4a 생성, 프로빙, 16kHz 디코딩
    ├── test_crispasr.py      # RAM 자동 모델 선택, 35s 무음 청킹, 반복 루프 가드, 단어->세그먼트 분할
    ├── test_formatter.py     # 침묵 기반 문단 분리, 마커, Markdown/JSON 렌더링
    ├── test_cli.py           # --help 계약, doctor/models/probe/transcribe, 종료 코드 3
    ├── test_telemetry.py     # 초기/실시간 ETA, 리소스, .m4a 인코딩
    ├── test_vulkan.py        # GGML 모델 해석, auto 엔진 선택, 오프라인 오류
    ├── test_streaming_recorder.py # 실시간 .wav.part 스트리밍, WASAPI Loopback 믹싱, 크래시 복구, 절전 방지
    ├── test_track1_features.py    # 무음/끊김 감지, 타임스탬프 점프/LLM 복사, 로컬 Git/상태 대시보드
    └── test_gui_features.py  # 마이크 5초 분석(적정/클리핑/노이즈게이트), 이름 변경, GUI 스모크
```

---

## 5. 개발 시 반드시 지켜야 할 원칙

자세한 기준은 [AGENTS.md](../AGENTS.md)를 따릅니다.

1. **사내/개인 정보 금지**: 특정 회사·고객사·팀원 이름이나 개인 절대 경로(`C:\Users\<name>\...`)를 코드·테스트·문서에 넣지 않습니다.
2. **오프라인 & 무설치 이식성 유지**:
   - `.m4a` 디코딩·인코딩은 `PyAV`만 사용(외부 `ffmpeg` 요구 금지).
   - `transcribe`와 `gui`는 기본 `--offline`(네트워크 요청 0, 미캐시 시 종료 코드 `3`).
3. **LLM/Skill `stdio` 계약 유지**:
   - `transcribe`는 항상 `.transcript.md` + `.transcript.json`을 저장하고, `stdout`에는 단일 JSON 요약만, 배너·진행률·로그는 모두 `stderr`로 보냅니다.
4. **코드 변경 시 문서 동기화**:
   - CLI 옵션·엔진·GUI·설치 절차를 바꿨다면 같은 작업에서 `cli.py --help`, `README.md`, 관련 `docs/*.md`, `TODO.md`를 함께 갱신합니다.
5. **완료 전 검증**:
   ```powershell
   uv run pytest -v
   uv run sorimd doctor
   ```
