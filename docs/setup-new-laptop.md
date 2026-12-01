# 새 Windows 11 노트북(AMD / Intel) 이관 및 초기화 가이드

다른 Windows 11 노트북(16GB RAM 이상, `uv` 설치됨)에 `sorimd`를 복사해 바로 쓰는 절차입니다.  
**외부 `ffmpeg`, Visual Studio, Vulkan SDK, CUDA 설치는 모두 필요 없습니다.**

---

## 1. 복사할 것 vs 제외할 것

* **복사**: `sorimd/` 폴더 (`pyproject.toml`, `uv.lock`, `src/`, `tests/`, `docs/`, `README.md`)
* **제외**: `.venv/`, `.pytest_cache/`, `__pycache__/` *(새 노트북에서 `uv sync`로 새로 만듭니다)*
* **선택 (폐쇄망 / 모델 재다운로드 생략 시)**:
  * 기존 PC의 `%USERPROFILE%\.cache\sorimd\` 폴더를 새 노트북의 같은 경로에 복사하면, 인터넷 없이도 `whisper-cli.exe`(Vulkan) + `ggml-large-v3-turbo-q8_0.bin` + `ggml-silero-v6.2.0.bin`을 그대로 쓸 수 있습니다.
  * 용어집 파일(예: `glossary.txt`)은 사내 자료 보호를 위해 별도의 Private 저장소나 로컬 폴더에서 관리합니다.

---

## 2. 공통 초기화 (AMD · Intel 동일)

`sorimd` 폴더에서 PowerShell을 열고 아래 3단계만 실행합니다.

```powershell
cd C:\path\to\sorimd

# 1) Python 3.13 가상환경(.venv) 및 패키지 설치
uv sync

# 2) AMD/Intel 공용 포터블 Vulkan 런타임 + GGML 모델(q8_0) + Silero VAD 설치
#    (이미 .cache\sorimd 폴더를 복사해 왔다면 생략 가능)
uv run sorimd setup-vulkan

# 3) Vulkan GPU 인식 및 오프라인 준비 상태 확인
uv run sorimd doctor
```

* *(선택)* CPU 백업 엔진(`faster-whisper`)까지 오프라인으로 준비하려면:
  ```powershell
  uv run sorimd models pull large-v3-turbo
  ```
* *(선택)* 어느 폴더에서나 `sorimd` 명령을 쓰려면:
  ```powershell
  uv tool install --editable C:\path\to\sorimd
  ```

`sorimd doctor` 출력에서 아래 두 줄이 보이면 준비 완료입니다.
```text
  Vulkan GPUs : <AMD Radeon 또는 Intel Graphics> (Vulkan 1.3+ / 1.4+)
  whisper-cpp : READY [Vulkan GPU] (...) | ggml_model=True | vad=True
```

---

## 3. AMD 노트북 체크포인트 (예: Ryzen 7 7840U / 8840U / AI 300 · Radeon 780M/890M)

1. **그래픽 드라이버 확인**
   * **AMD Software: Adrenalin Edition** (또는 제조사 최신 드라이버)이 설치되어 있어야 Vulkan 1.3/1.4 Compute가 정상 동작합니다.
   * 확인 명령: `vulkaninfo --summary` → `deviceName = AMD Radeon(TM) Graphics` 확인
2. **권장 실행 옵션**
   * 기본 모델(`large-v3-turbo` → `ggml-large-v3-turbo-q8_0.bin`, 메모리 ~1.8GB)이 가장 균형이 좋습니다.
   * 7840U + 780M 기준 1시간 녹음 약 **6~8분**, 추론 중 CPU 점유율 **10% 미만**.
   ```powershell
   uv run sorimd transcribe "recording.m4a"
   ```
   *(기본값 `--engine auto` + `--offline`으로 Vulkan GPU가 자동 선택되며 네트워크 요청 없이 실행됩니다)*
3. **전원 팁**
   * 노트북 배터리 절전 모드에서는 iGPU 클럭이 제한되므로, 1~2시간 녹음 여러 개를 돌릴 때는 전원 어댑터 연결을 권장합니다.

---

## 4. Intel 노트북 체크포인트 (예: Core 7 150U · Iris Xe · Core Ultra Arc)

1. **그래픽 드라이버 업데이트 (중요)**
   * Windows Update가 자동으로 깔아주는 구형 Intel 드라이버는 Vulkan 1.3 확장이 빠지거나 속도가 느린 경우가 많습니다.
   * **Intel Graphics Driver (Arc & Iris Xe Graphics)** 최신 버전을 먼저 설치하세요.
   * 확인 명령: `vulkaninfo --summary` → `Intel(R) Graphics` / `Intel(R) Iris(R) Xe` / `Intel(R) Arc(TM)` 및 `apiVersion >= 1.3` 확인
2. **Core 7 150U (2P + 8E, 16GB RAM) 권장 세팅**
   * 150U는 P-코어가 2개뿐이라 CPU 단독(`faster-whisper`)보다 **96 EU 내장 GPU를 쓰는 Vulkan(`--engine whisper-cpp`)의 속도 이득(2.5~4배)이 특히 큽니다.**
   * 16GB RAM에서 브라우저·업무 앱을 많이 띄워 메모리가 빠듯하다면, 더 가벼운 `q5_0` 모델(~574MB, 메모리 ~1.4GB)을 선택할 수 있습니다:
     ```powershell
     uv run sorimd models pull large-v3-turbo-q5_0 --engine whisper-cpp
     uv run sorimd transcribe "recording.m4a" --engine whisper-cpp --model large-v3-turbo-q5_0
     ```
3. **구형 Intel UHD 내장 그래픽(예: UHD 620)에서 느리거나 오류가 날 때**
   * Vulkan 대신 CPU 폴백으로 즉시 전환할 수 있습니다:
     ```powershell
     # 방법 A: whisper-cpp CPU 모드
     uv run sorimd transcribe "recording.m4a" --engine whisper-cpp --no-gpu

     # 방법 B: faster-whisper CPU int8 모드
     uv run sorimd transcribe "recording.m4a" --engine faster-whisper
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
| `setup-vulkan` 다운로드 실패 (사내 방화벽) | 인터넷 되는 PC에서 `%USERPROFILE%\.cache\sorimd\` 폴더를 통째로 복사해 옮기면 오프라인으로 바로 동작 |
| `exit_code: 3` (`offline_model_missing`) | 기본 오프라인 모드인데 해당 엔진의 모델이 없음 → `sorimd setup-vulkan`, `sorimd models pull large-v3-turbo`, 또는 `--online` 사용 |
| GUI 녹음 시 마이크가 안 잡힘 | Windows 설정 → 개인 정보 및 보안 → 마이크 → "데스크톱 앱이 마이크에 액세스하도록 허용" 켜기 |
| Vulkan 실행 중 그래픽 드라이버 리셋/오류 | 최신 드라이버 업데이트 후에도 발생하면 `--model large-v3-turbo-q5_0` 시도 또는 `--engine faster-whisper` 사용 |
