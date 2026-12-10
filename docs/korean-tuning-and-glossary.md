# 한국어 STT 품질 튜닝 · 용어집(Glossary) & 오인식 교정표 활용 가이드

장시간(1~2시간) 한국어 회의·강의 녹음에서 기본 모델인 **Cohere Transcribe 2.0 (`cohere-2`)** 및 레거시 Whisper(`large-v3-turbo`)의 일반 문장 인식률은 높지만,  
실제 오인식의 대부분은 **조직 고유의 제품명·약어·프로젝트명·인명**에서 발생합니다.

이 문서는 **1단계 STT 용어집**과 **2단계 LLM 오인식 교정표**를 함께 운영해, 녹음을 쌓을수록 정확도가 올라가는 워크플로우를 정리합니다.

---

## 1. 2단계 암묵지(Glossary + 교정표) 구조

| 단계 | 파일 예시 | 역할 | 어디에 저장? |
|---|---|---|---|
| **1단계: STT 힌트** | `glossary.txt` | `sorimd --glossary-file`에 전달해 음성 인식 단계에서 고유명사 표기를 유도 | **사내 Private 저장소 또는 로컬 폴더** (도구 repo와 분리) |
| **2단계: LLM 정리·교정** | `context.md` | STT 원본(`.transcript.md`)을 회의록/강의노트로 정리할 때 LLM에 함께 제공해 오인식을 문맥 교정 | **사내 Private 저장소 또는 로컬 폴더** (도구 repo와 분리) |

> **보안 원칙**: 고객사·벤더·프로젝트·팀원 이름이 들어간 용어집/교정표는 범용 도구인 `sorimd` 저장소가 아니라 **별도의 Private 저장소나 로컬 폴더**에 두고 경로로 참조합니다.

---

## 2. 1단계: STT용 `glossary.txt` 작성법 (`--glossary-file`)

`sorimd`는 UTF-8 텍스트 파일을 줄 단위로 읽어 `#` 주석과 빈 줄을 제외한 항목을 `hotwords`/프롬프트 힌트로 전달합니다.

```text
# 프로젝트 / 지표
OKR
KPI
Q4 로드맵

# 주요 기술 / 제품
Kubernetes
PostgreSQL
FastAPI
LangGraph
OpenTelemetry
Prometheus

# 전문용어 / 약어
RAG
SSO
CI/CD
온프레미스
레이턴시
```

### 잘 먹히는 작성 팁
* **한 줄에 표기 단어(또는 짧은 고유명사 구) 1개만** 적습니다. (`git diff` 추적에도 유리)
* **긴 설명 문장은 쓰지 않습니다.** 설명이나 정의는 2단계 `context.md`로 분리하세요.
* **핵심 30~80개 수준**을 유지합니다. 수백 개를 무작정 넣으면 부스팅 효과가 희석됩니다.
* **Cohere 2 (`crispasr`) 주의사항**:
  * Cohere Transcribe 2는 자유 문장 `--prompt`를 지원하지 않으므로, 고유명사 힌트는 반드시 `--glossary-file` / `--hotwords`로 전달합니다.
  * CrispASR의 greedy logit boost가 과도하면 드물게 특정 단어가 반복될 수 있어, `sorimd`는 보수적인 기본값 `--hotwords-boost 1.0`과 반복 루프 자동 가드를 적용합니다. 반복이 보이면 `--hotwords-boost 0.8`로 낮추거나 용어집 수를 줄이세요.
* 레거시 Whisper 엔진(`whisper-cpp` / `faster-whisper`)에서는 회의 주제가 뚜렷할 때 `--prompt`에 **짧은 자연어 문장 1줄**을 같이 주면 효과가 더 좋습니다.
  ```powershell
  uv run sorimd transcribe meeting.m4a `
    --model large-v3-turbo `
    --prompt "백엔드 아키텍처 및 Q4 로드맵 주간 회의" `
    --glossary-file ".\glossary.txt"
  ```

---

## 3. 2단계: LLM 정리용 오인식 교정표 (`context.md`) 작성법

STT가 아무리 좋아도 발음이 겹치거나 빠르게 말한 영문 약어는 비슷하게 들리는 한글/영문으로 깨질 수 있습니다.  
이 패턴을 **오인식 교정표**로 한 번 적어두면, 이후 LLM이 `.transcript.md`를 회의록으로 정리할 때 거의 100% 정확히 복원합니다.

```markdown
# 조직 STT 오인식 교정표 & 컨텍스트

## 오인식 교정 매핑
| 자주 깨지는 표기 (STT 원본) | 올바른 표기 | 맥락 메모 |
|---|---|---|
| 쿠버네틱스, 구버네티스 | Kubernetes | 컨테이너 오케스트레이션 |
| 포스트그레, 포스그레스 | PostgreSQL | 메인 RDBMS |
| 랭그라프, 랭그래프 | LangGraph | AI 워크플로우 프레임워크 |
| 에스에스오, 애스애스오 | SSO | 통합 인증 |
| 레그, 랙 | RAG | 검색 증강 생성 |

## 주요 참석자 / 약칭
- (실제 팀원 성함 · 직함 · 자주 언급되는 약칭 기록)

## LLM 정리 지침
1. 원문(`.transcript.md`)의 시간대(`[HH:MM:SS]`) 근거를 유지하며 안건별로 구조화한다.
2. 위 교정표를 우선 적용하되, 문맥상 확실하지 않은 고유명사는 원문 표기를 괄호로 병기한다.
3. 결정 사항 / 보류 사항 / 액션 아이템(담당·기한)을 분리해 정리한다.
```

---

## 4. `.transcript.json`으로 오인식 단어 빠르게 발굴하기 (개선 루틴)

매번 전체 녹음을 다 읽으며 오인식을 찾을 필요 없이, 기본으로 함께 저장되는 `.transcript.json`에서 **`avg_logprob`가 낮은 상위 10~20개 구간**만 보면 오인식이 집중된 지점을 바로 찾을 수 있습니다.

1. 새 녹음을 `sorimd transcribe <file.m4a>`로 변환한다.
2. `.transcript.json`의 `avg_logprob` 하위 구간(예: `-0.5` 이하)과 회의록 초안을 훑으며 깨진 고유명사를 찾는다.
3. 반복되는 용어는 **`glossary.txt`(1단계)**와 **`context.md` 오인식 교정표(2단계)**에 2~3줄 추가한다.
4. 다음 녹음부터는 1단계 인식률과 2단계 정리 품질이 함께 올라간다.

---

## 5. 한국어 장시간 녹음 파라미터 튜닝 요약

| 상황 | 권장 옵션 | 설명 |
|---|---|---|
| 문단이 너무 잘게 쪼개짐 (강의/독백) | `--paragraph-gap 3.5` | 침묵 3.5초 이상일 때만 새 시간대 블록 생성 |
| 대화가 빠르게 오감 (회의/토론) | `--paragraph-gap 1.8` 또는 `--layout segments` | 짧은 발화 전환을 더 세밀하게 타임스탬프로 보존 |
| 16GB RAM 노트북에서 메모리 여유가 적을 때 | 기본 `cohere-2` (자동 `Q5_K` 전환) 또는 `--model cohere-2-q5_k` / `cohere-2-nano` | `Q8_0`(~4.4GB) 대신 `Q5_K`(~2.9GB) / `Nano`(~1.3GB)로 쾌적하게 순차 처리 |
| CPU 처리 시간을 더 줄이고 싶을 때 | `--model cohere-2-nano` (Cohere) 또는 `--beam-size 2` (Whisper) | Nano는 CPU 단독에서도 ~24배속 초고속 처리 |
| 목소리가 아주 작아 Whisper에서 잘릴 때 | 기본 `cohere-2` 사용 (외부 VAD 없이 원거리 음성 강건) 또는 Whisper `--no-vad` | Cohere 2는 자체 35초 무음 청킹 + 무음 환각 0.00%로 원거리 회의에 특히 유리 |
