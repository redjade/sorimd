# sorimd 개발 에이전트 지침 (AGENTS.md)

이 프로젝트 작업 시 아래 원칙을 지킨다.

## 1. 실행 환경 & 아키텍처 불변 원칙
- **Python 환경**: `uv` + Python 3.13 + 프로젝트 전용 `.venv` (`uv sync`, `uv run ...`).
- **보안·데이터 분리**: 고객사·벤더·프로젝트·팀원 이름이 포함된 용어집/교정표/녹음 파일은 절대 이 저장소에 넣지 않는다(사내 Private 저장소에서 경로 참조).
- **오프라인 & 이식성**: 외부 `ffmpeg` 없이 `PyAV`로 `.m4a`를 처리한다. `transcribe`와 `gui`는 **기본 오프라인(네트워크 요청 0)**으로 동작하며, 모델 미캐시 시 종료 코드 `3`을 반환한다(명시적 준비는 `setup-crispasr` / `setup-vulkan` / `models pull`, 실행 중 자동 다운로드 허용은 `--online`).
- **LLM/Skill 계약 유지**: `transcribe`는 항상 `.transcript.md` + `.transcript.json`을 저장하고, `stdout`에는 오직 유효한 단일 JSON 실행 요약만 출력하며 배너·진행률·로그는 모두 `stderr`로 보낸다(조회/진단 명령은 `--json` 옵션 지원).

## 2. 코드 변경 시 문서 동기화 의무 (필수)
기능 추가·옵션 변경·엔진/모델 변경·이름 변경을 진행할 때는 **코드와 함께 관련 문서를 같은 작업에서 반드시 업데이트**한다.

| 변경 내용 | 함께 업데이트해야 할 문서 |
|---|---|
| CLI 서브커맨드·옵션·종료 코드·출력 포맷 변경 | `src/sorimd/cli.py`의 `--help` / epilog, [README.md](README.md), [docs/usage-guide.md](docs/usage-guide.md) |
| 엔진(`crispasr` Cohere 2 / `whisper-cpp` Vulkan / `faster-whisper`)·설치 절차·모델 목록 변경 | [README.md](README.md), [docs/setup-new-laptop.md](docs/setup-new-laptop.md) |
| 용어집·프롬프트·한국어 튜닝 파라미터 변경 | [docs/korean-tuning-and-glossary.md](docs/korean-tuning-and-glossary.md) |
| 패키지 구조·테스트·개발/배포 절차 변경 | [docs/development.md](docs/development.md) |
| 할 일 항목 완료 또는 새 요구사항 발생 | [TODO.md](TODO.md) |

## 3. 완료 전 검증
- 코드 수정 후 반드시 `uv run pytest -v` 통과를 확인한다.
- CLI `--help` 또는 GUI 변경 시 관련 도움말 출력/스모크 테스트를 함께 확인한다.
