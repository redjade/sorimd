# sorimd

**외부 서버 전송 없이** 내 PC에서 직접 회의·강의를 녹음하고, 한국어 음성을 시간대별 마크다운(`.transcript.md`)으로 변환하는 **완전 오프라인 로컬 STT 도구**입니다.

NVIDIA GPU가 없는 일반 **Windows 11 · Intel / AMD · 16GB RAM** 노트북에서도 쾌적하게 동작하며,  
누구나 바로 쓸 수 있는 **간편 GUI**와 AI 에이전트·자동화용 **CLI**를 함께 제공합니다.

---

## 주요 특징

- **완전 오프라인 · 보안 우선**: 최초 1회 모델 다운로드 이후에는 네트워크 요청 0. 녹음 파일과 텍스트가 절대 외부로 나가지 않습니다.
- **Cohere Transcribe 2.0 기본 탑재 (CrispASR Vulkan / CPU)**:
  - AMD Radeon(780M 등)·Intel(Iris Xe / Arc) 내장 GPU에서 **18~35배속**, GPU가 없는 일반 CPU에서도 **7~24배속**으로 변환합니다.
  - 실행 직전 가용 RAM을 자동 확인해 기본 모델(`cohere-2`)을 **고품질 `Q8_0`(모델 2.3GB · 실사용 ~3~4GB)**과 **16GB 저메모리 `Q5_K`(모델 1.5GB · 실사용 ~2~3GB)** 중 적합한 쪽으로 자동 선택합니다(초경량 `cohere-2-nano`, 레거시 `whisper-cpp` / `faster-whisper`도 선택 가능).
  - `crispasr.dll` 세션 기반 35초 무음 지점 청킹으로 **실시간 진행률(%) · 남은 시간 · 완료 예상 시각(ETA)**을 매 청크마다 갱신합니다.
- **초간편 GUI (`sorimd gui`)**:
  - **5초 마이크 점검 & 다시 듣기**: 음량(dBFS), 찢어짐(클리핑), OS AI 잡음제거(개인 모드) 자동 진단 + Windows/macOS/Linux 설정 가이드
  - **사고 방지 실시간 스트리밍 녹음 & 화상회의 동시 캡처**:
    - 실시간 `.wav.part` 디스크 기록(메모리 고정 수 MB · 크래시 시 다음 실행에서 자동 복구) 및 종료 시 백그라운드 `.m4a` 저장(UI 멈춤 없음)
    - **화상회의 소리(PC 출력) 함께 녹음 (Windows WASAPI Loopback)**: 이어폰·헤드셋을 낀 상태에서도 내 마이크와 Zoom/Teams/Meet 상대방 목소리를 별도 가상 케이블 없이 동시 녹음
    - 녹음·STT 중 Windows 자동 절전 방지, 실시간 dBFS 미터, **시작 시 음소거(Mute)·장시간 무음·장치 끊김 실시간 경고**, 디스크 여유 공간 사전 점검, 일시정지/이어서 녹음, 종료 확인 창
  - **녹음 파일 관리 & 결과 뷰어**: 목록 보기, 앱 내 바로 재생, 이름 변경(전사 파일 동시 변경), 내장 결과 뷰어(**`[HH:MM:SS]` 타임스탬프 클릭 시 해당 시점 즉시 재생** · **`🤖 LLM 회의록용 복사`(교정표 `context.md` 자동 포함)**)
  - **설정 내 원클릭 상태 · 업데이트 대시보드**: 현재 앱 최신 여부(`up-to-date`, 로컬 Git 저장소/`uv tool` 모두 지원) 확인·업데이트, CrispASR 런타임 및 Cohere 2 모델 원클릭 다운로드
- **`.m4a` 무설치 지원**: 별도 `ffmpeg` 설치 없이 `.m4a`, `.mp3`, `.wav` 등을 바로 처리합니다.
- **LLM 회의록 정리 최적화**:
  - 화자 분리 대신 **침묵 간격 기반 시간대 블록**(`[HH:MM:SS - HH:MM:SS]`, `*(침묵 N초)*`)과 YAML 메타데이터를 생성
  - `--glossary-file`(용어집)으로 전문용어·고유명사 인식 강화
  - `.transcript.md`와 `.transcript.json`을 기본으로 함께 저장

---

## 일반 사용자 설치 & 시작하기 (3단계 · Windows 11 x64 기준)

### 1단계. `uv` 설치 (이미 있으면 생략)
Windows PowerShell에서 아래 명령을 한 번 실행합니다.

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
*(설치 후 PowerShell 창을 새로 열거나, 현재 세션에서 `$env:Path += ";$env:USERPROFILE\.local\bin"`으로 PATH를 갱신하세요.)*

### 2단계. `sorimd` 설치 & 기본 Cohere Transcribe 2 런타임/모델 셋업 (최초 1회)
```powershell
# 1) sorimd 설치 (Python 3.13 자동 준비)
uv tool install --python 3.13 git+https://github.com/redjade/sorimd.git
#    (PC에 git이 없다면 zip 주소로 바로 설치 가능)
# uv tool install --python 3.13 https://github.com/redjade/sorimd/archive/refs/heads/main.zip

# 2) 기본 Cohere Transcribe 2 런타임(Vulkan GPU/CPU 자동 선택) + 모델 다운로드 (Windows x64)
#    ※ 모델 크기 1.5~2.3GB (네트워크에 따라 1~5분 소요)
sorimd setup-crispasr

# (선택) 16GB/32GB PC에서 오프라인 RAM 자동 전환(Q8_0 <-> Q5_K)을 쓰려면 두 모델 모두 캐시 (~3.8GB):
# sorimd setup-crispasr --both-quant

# 3) 설치 상태 확인
sorimd doctor
```
> - **OS 지원 참고**: `sorimd setup-crispasr` 및 `setup-vulkan`은 현재 **Windows 11 (x64)** 자동 설치를 지원합니다. macOS/Linux에서는 `sorimd models pull large-v3-turbo --engine faster-whisper` 후 `--model large-v3-turbo`로 사용하거나, OS용 CrispASR 공유 라이브러리를 별도 준비해 `--crispasr-lib <경로>`로 지정하세요.
> - 레거시 Whisper 엔진(`whisper-cpp` Vulkan 또는 `faster-whisper`)을 쓰려면 `sorimd setup-vulkan` 또는 `sorimd models pull large-v3-turbo --engine faster-whisper`를 실행하면 됩니다.

### 3단계. 바로 사용하기

#### GUI로 녹음 & 변환 (추천)
```powershell
sorimd gui
```
1. 처음 한 번 상단의 **`🎤 마이크 점검`**에서 5초 테스트 후 목소리가 또렷한지 확인합니다.
2. **`● 녹음 시작`** → 회의가 끝나면 **`■ 녹음 종료`**를 누르면 자동으로 텍스트로 변환됩니다.
3. 완료 후 목록에서 **`📄 결과 열기`** → **`📋 본문만 복사`**로 LLM에 바로 붙여넣어 회의록을 정리할 수 있습니다.
4. 기본 저장 폴더는 `~/Recordings` (예: `C:\Users\<계정>\Recordings`)이며, **`⚙ 설정`**에서 변경하면 자동 기억됩니다.

#### CLI로 기존 녹음 파일 빠르게 변환
```powershell
# 기본 변환 (Cohere Transcribe 2 · RAM 자동 Q8_0/Q5_K · 완전 오프라인 · .transcript.md + .transcript.json 생성)
sorimd transcribe "meeting.m4a"

# 여러 파일 순차 변환 + 저장 폴더 & 용어집 지정
sorimd transcribe rec1.m4a rec2.m4a -o ".\transcripts" --glossary-file ".\glossary.txt"

# 16GB 저메모리(Q5_K) 또는 초고속 Nano(450M) 명시 지정
sorimd transcribe "meeting.m4a" --model cohere-2-q5_k
sorimd transcribe "meeting.m4a" --model cohere-2-nano

# 변환 전 녹음 길이 & 예상 소요 시간만 미리 확인
sorimd probe "meeting.m4a"
```

### 업데이트하기
```powershell
# 최신 커밋 강제 반영 (GitHub main 기준 권장)
uv tool install --force --reinstall --python 3.13 git+https://github.com/redjade/sorimd.git

# (PC에 git이 없다면 main.zip 주소로 바로 업데이트 가능 — --reinstall이 최신 캐시 갱신 포함)
uv tool install --force --reinstall --python 3.13 https://github.com/redjade/sorimd/archive/refs/heads/main.zip
```

---

## AI 에이전트 / LLM 자동화 연동

`sorimd`는 Claude Code · Codex · Antigravity 같은 AI 에이전트가 이 문서와 `--help`만 읽고 **설치 → 검증 → 변환 → 결과 읽기**까지 무인으로 수행할 수 있도록 설계되었습니다.

### 에이전트용 원스톱 설치·검증·실행 순서 (Windows x64)
```powershell
# 0) uv가 없다면 설치 후 현재 세션 PATH 즉시 갱신
# powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# $env:Path += ";$env:USERPROFILE\.local\bin"

# 1) sorimd 설치 (git 미설치 PC는 archive/refs/heads/main.zip 사용)
uv tool install --python 3.13 git+https://github.com/redjade/sorimd.git
uv tool update-shell

# 2) 런타임 + 기본 모델 다운로드 (1.5~2.3GB, 타임아웃 5분 이상 권장)
sorimd setup-crispasr --json

# 3) 오프라인 준비 확인 -> JSON에서 engines.crispasr.offline_ready == true 확인
sorimd doctor --json

# 4) (선택) 녹음 길이 및 예상 소요 시간 확인
sorimd probe "meeting.m4a" --json

# 5) 변환 실행 -> stdout JSON의 results[0].markdown_path 파일을 읽어 후처리
sorimd transcribe "meeting.m4a"
```

### 입출력 · 종료 코드 계약
- `sorimd transcribe`는 **기본 오프라인**이며 항상 `.transcript.md`와 `.transcript.json`을 저장합니다.
- **`stdout`에는 순수 JSON 실행 요약만**, 진행률(경과·남은 시간·완료 예상 시각·CPU/RAM)과 로그는 모두 **`stderr`로** 출력됩니다.
- 종료 코드: `0`(성공/스킵), `1`(실행 오류), `2`(인자/파일 오류), `3`(모델 미캐시 — `sorimd setup-crispasr` 또는 `--online` 필요).

---

## 문서 안내

- **일반 사용자**
  - [docs/usage-guide.md](docs/usage-guide.md) — 상황별 사용법 치트시트 (GUI · CLI · 옵션 요약 · 에이전트 연동)
  - [docs/korean-tuning-and-glossary.md](docs/korean-tuning-and-glossary.md) — 용어집(`glossary.txt`) + LLM 오인식 교정표 활용 및 한국어 튜닝 가이드
  - [docs/setup-new-laptop.md](docs/setup-new-laptop.md) — 다른 Windows 11 노트북(AMD / Intel) 이관 · 폐쇄망 오프라인 설치 · 트러블슈팅
- **개발자 / 기여자**
  - [docs/development.md](docs/development.md) — 로컬 개발 환경 셋업, 안정판/개발판 분리 테스트, 프로젝트 구조, 배포 사이클
  - [AGENTS.md](AGENTS.md) — 개발·유지보수 불변 원칙 및 문서 동기화 규칙
  - [TODO.md](TODO.md) — 진행 완료 이력 및 향후 검토 항목
