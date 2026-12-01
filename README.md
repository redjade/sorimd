# sorimd

**외부 서버 전송 없이** 내 PC에서 직접 회의·강의를 녹음하고, 한국어 음성을 시간대별 마크다운(`.transcript.md`)으로 변환하는 **완전 오프라인 로컬 STT 도구**입니다.

NVIDIA GPU가 없는 일반 **Windows 11 · Intel / AMD · 16GB RAM** 노트북에서도 쾌적하게 동작하며,  
누구나 바로 쓸 수 있는 **간편 GUI**와 AI 에이전트·자동화용 **CLI**를 함께 제공합니다.

---

## 주요 특징

- **완전 오프라인 · 보안 우선**: 최초 1회 모델 다운로드 이후에는 네트워크 요청 0. 녹음 파일과 텍스트가 절대 외부로 나가지 않습니다.
- **AMD / Intel 내장 GPU 가속 (Vulkan)**: 단일 포터블 Vulkan 빌드로 AMD Radeon(780M 등)과 Intel(Iris Xe / Core 7 150U / Arc)에서 CPU 대비 **3~4배 빠르게** 변환합니다. (미지원 PC는 CPU 자동 폴백)
- **초간편 GUI (`sorimd gui`)**:
  - **5초 마이크 점검 & 다시 듣기**: 음량(dBFS), 찢어짐(클리핑), OS AI 잡음제거(개인 모드) 자동 진단 + Windows/macOS/Linux 설정 가이드
  - **사고 방지 녹음**: 실시간 dBFS 미터, 일시정지/이어서 녹음, 종료 확인 창
  - **녹음 파일 관리**: 목록 보기, 앱 내 바로 재생, 이름 변경(전사 파일 동시 변경), 내장 결과 뷰어(원클릭 전체/본문 복사)
- **`.m4a` 무설치 지원**: 별도 `ffmpeg` 설치 없이 `.m4a`, `.mp3`, `.wav` 등을 바로 처리합니다.
- **LLM 회의록 정리 최적화**:
  - 화자 분리 대신 **침묵 간격 기반 시간대 블록**(`[HH:MM:SS - HH:MM:SS]`, `*(침묵 N초)*`)과 YAML 메타데이터를 생성
  - `--glossary-file`(용어집)으로 전문용어·고유명사 인식 강화
  - `.transcript.md`와 `.transcript.json`을 기본으로 함께 저장

---

## 일반 사용자 설치 & 시작하기 (3단계)

### 1단계. `uv` 설치 (이미 있으면 생략)
Windows PowerShell에서 아래 명령을 한 번 실행합니다.

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
*(설치 후 PowerShell 창을 새로 열어주세요.)*

### 2단계. `sorimd` 설치 & GPU/한국어 모델 초기 셋업 (최초 1회)
```powershell
# 1) sorimd 설치 (GitHub 저장소 주소로 교체)
uv tool install git+https://github.com/redjade/sorimd.git

# 2) AMD/Intel Vulkan GPU 런타임 + 기본 한국어 모델(large-v3-turbo) 다운로드
sorimd setup-vulkan

# 3) 설치 상태 확인
sorimd doctor
```
> GPU 가속 없이 CPU 전용으로만 쓰려면 2번 대신 `sorimd models pull large-v3-turbo`를 실행하면 됩니다.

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
# 기본 변환 (Vulkan GPU 자동 선택 · 완전 오프라인 · .transcript.md + .transcript.json 생성)
sorimd transcribe "meeting.m4a"

# 여러 파일 순차 변환 + 저장 폴더 & 용어집 지정
sorimd transcribe rec1.m4a rec2.m4a -o ".\transcripts" --glossary-file ".\glossary.txt"

# 변환 전 녹음 길이 & 예상 소요 시간만 미리 확인
sorimd probe "meeting.m4a"
```

### 업데이트하기
```powershell
uv tool upgrade sorimd
```

---

## AI 에이전트 / LLM 자동화 연동

`sorimd`는 Claude Code · Codex · Antigravity 같은 AI 에이전트가 `--help`만 읽고 바로 호출할 수 있도록 설계되었습니다.

- `sorimd transcribe`는 **기본 오프라인**이며 항상 `.transcript.md`와 `.transcript.json`을 저장합니다.
- **`stdout`에는 순수 JSON 실행 요약만**, 진행률(경과·남은 시간·완료 예상 시각·CPU/RAM)과 로그는 모두 **`stderr`로** 출력됩니다.
- 종료 코드: `0`(성공/스킵), `1`(실행 오류), `2`(인자/파일 오류), `3`(모델 미캐시 — `sorimd setup-vulkan` 또는 `--online` 필요).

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
