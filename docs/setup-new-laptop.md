# 새 Windows 11 노트북(AMD / Intel) 이관 및 초기화 가이드

다른 Windows 11 노트북(16GB RAM 이상, `uv` 설치됨)에 `sorimd`를 복사해 바로 쓰는 절차입니다.  
**외부 `ffmpeg`, Visual Studio, Vulkan SDK, CUDA 설치는 모두 필요 없습니다.**

---

## 1. 복사할 것 vs 제외할 것

* **복사**: `sorimd/` 폴더 (`pyproject.toml`, `uv.lock`, `src/`, `tests/`, `docs/`, `README.md`)
* **제외**: `.venv/`, `.pytest_cache/`, `__pycache__/` *(새 노트북에서 `uv sync`로 새로 만듭니다)*
* **선택 (폐쇄망 / 모델 재다운로드 생략 시)**:
  * 기존 PC의 `%USERPROFILE%\.cache\sorimd\` 폴더를 새 노트북의 같은 경로에 복사하면, 인터넷 없이도 `crispasr/`(Cohere 2 Vulkan/CPU 런타임) + `gguf-models/`(`cohere-transcribe-2-q8_0.gguf`, `q5_k.gguf`, `nano-q8_0.gguf`) 및 레거시 `whisper-cpp/`를 그대로 쓸 수 있습니다.
  * 용어집 파일(예: `glossary.txt`)은 사내 자료 보호를 위해 별도의 Private 저장소나 로컬 폴더에서 관리합니다.

---

## 2. 공통 초기화 (AMD · Intel 동일)

`sorimd` 폴더에서 PowerShell을 열고 아래 3단계만 실행합니다.

```powershell
cd C:\path\to\sorimd

# 1) Python 3.13 가상환경(.venv) 및 패키지 설치
uv sync

# 2) 기본 Cohere Transcribe 2 런타임(Vulkan GPU/CPU 자동 분기) + GGUF 모델 설치
#    (이미 .cache\sorimd 폴더를 복사해 왔다면 생략 가능)
uv run sorimd setup-crispasr

# (권장 선택) Q8_0 + Q5_K를 둘 다 캐시해 실행 직전 RAM 상태에 따라 완전 오프라인 자동 전환:
# uv run sorimd setup-crispasr --both-quant

# 3) GPU 인식 · RAM 자동 모델 선택 및 오프라인 준비 상태 확인
uv run sorimd doctor
```

* *(선택)* 레거시 Whisper 백업 엔진(`whisper-cpp` Vulkan / `faster-whisper`)까지 준비하려면:
  ```powershell
  uv run sorimd setup-vulkan
  uv run sorimd models pull large-v3-turbo --engine faster-whisper
  ```
* *(선택)* 어느 폴더에서나 `sorimd` 명령을 쓰려면:
  ```powershell
  uv tool install --editable C:\path\to\sorimd
  ```

`sorimd doctor` 출력에서 아래 줄이 보이면 준비 완료입니다.
```text
  Vulkan GPUs : <AMD Radeon 또는 Intel Graphics> (Vulkan 1.3+ / 1.4+)
  crispasr    : READY [Vulkan GPU] (...) | q8_0=True | q5_k=True | now_prefers=cohere-2-q8_0
```

---

## 3. AMD 노트북 체크포인트 (예: Ryzen 7 7840U / 8840U / AI 300 · Radeon 780M/890M)

1. **그래픽 드라이버 확인**
   * **AMD Software: Adrenalin Edition** (또는 제조사 최신 드라이버)이 설치되어 있어야 Vulkan 1.3/1.4 Compute가 정상 동작합니다.
   * 확인 명령: `vulkaninfo --summary` → `deviceName = AMD Radeon(TM) Graphics` 확인
2. **권장 실행 옵션**
   * 기본 모델(`cohere-2`)은 실행 직전 가용 RAM을 확인해 32GB급 여유 환경에서는 **`cohere-2-q8_0`**(~4.4GB RAM), 16GB 저메모리 환경에서는 **`cohere-2-q5_k`**(~2.9GB RAM)를 자동 선택합니다.
   * 7840U + Radeon 780M 기준 40분 녹음 약 **2분**(18~20배속), CPU 전용에서도 약 **5분**(7~8배속).
   ```powershell
   uv run sorimd transcribe "recording.m4a"
   ```
   *(기본값 `--engine auto` + `--model cohere-2` + `--offline`으로 Vulkan GPU가 자동 선택되며 네트워크 요청 없이 실행됩니다)*
3. **전원 팁**
   * 노트북 배터리 절전 모드에서는 iGPU 클럭이 제한되므로, 1~2시간 녹음 여러 개를 돌릴 때는 전원 어댑터 연결을 권장합니다.

---

## 4. Intel 노트북 체크포인트 (예: Core 7 150U · Iris Xe · Core Ultra Arc)

1. **그래픽 드라이버 업데이트 (중요)**
   * Windows Update가 자동으로 깔아주는 구형 Intel 드라이버는 Vulkan 1.3 확장이 빠지거나 속도가 느린 경우가 많습니다.
   * **Intel Graphics Driver (Arc & Iris Xe Graphics)** 최신 버전을 먼저 설치하세요.
   * 확인 명령: `vulkaninfo --summary` → `Intel(R) Graphics` / `Intel(R) Iris(R) Xe` / `Intel(R) Arc(TM)` 및 `apiVersion >= 1.3` 확인
2. **Core 7 150U (2P + 8E, 16GB RAM) 권장 세팅**
   * 16GB RAM 노트북에서는 `sorimd setup-crispasr` 실행 시 자동으로 저메모리 **`cohere-2-q5_k`**(~1.5GB, Peak RAM ~2.9GB)가 선택됩니다.
   * 메모리가 더 빠듯하거나 초고속 초안이 필요하면 **`cohere-2-nano`**(~504MB, Peak RAM ~1.3GB, 24~35배속)를 쓸 수 있습니다:
     ```powershell
     uv run sorimd models pull cohere-2-nano
     uv run sorimd transcribe "recording.m4a" --model cohere-2-nano
     ```
3. **구형 Intel UHD 내장 그래픽(예: UHD 620)에서 Vulkan 오류가 날 때**
   * `setup-crispasr --cpu-only`로 포터블 CPU 런타임을 설치하거나 `--no-gpu`로 즉시 CPU 전환할 수 있습니다(Cohere 2 CPU도 7~24배속):
     ```powershell
     # 방법 A: CrispASR CPU 모드 (권장)
     uv run sorimd transcribe "recording.m4a" --no-gpu

     # 방법 B: 레거시 faster-whisper CPU int8 모드
     uv run sorimd transcribe "recording.m4a" --engine faster-whisper --model large-v3-turbo
     ```

---

## 5. 이관 후 빠른 동작 검증

```powershell
# 1) 단위 테스트로 환경·디코더(.m4a)·엔진 검증
uv run pytest

# 2) GUI 실행 (Vulkan 준비 시 whisper-cpp 자동 선택)
uv run sorimd gui
```

---

## 6. 자주 겪는 문제 해결

| 증상 | 원인 및 해결 |
|---|---|
| `doctor`에서 `Vulkan GPUs : none detected` | 그래픽 드라이버 미설치/구버전 → AMD Adrenalin 또는 Intel 최신 그래픽 드라이버 설치 후 재부팅 |
| `setup-crispasr` 다운로드 실패 (사내 방화벽) | 인터넷 되는 PC에서 `%USERPROFILE%\.cache\sorimd\` 폴더를 통째로 복사해 옮기면 오프라인으로 바로 동작 |
| `exit_code: 3` (`offline_model_missing`) | 기본 오프라인 모드인데 해당 모델이 없음 → `sorimd setup-crispasr`, `sorimd models pull cohere-2-q5_k`, 또는 `--online` 사용 |
| GUI 녹음 시 마이크가 안 잡힘 | Windows 설정 → 개인 정보 및 보안 → 마이크 → "데스크톱 앱이 마이크에 액세스하도록 허용" 켜기 |
| Vulkan 실행 중 그래픽 드라이버 리셋/오류 | 최신 드라이버 업데이트 후에도 발생하면 `--model cohere-2-q5_k` / `--no-gpu` 또는 `setup-crispasr --cpu-only` 사용 |
