# sorimd TODO

## 남은 할 일
- (현재 미완료 항목 없음 — 추후 필요 시 추가)

## 완료됨
- [x] GUI 화상회의/PC 출력 소리 동시 녹음(Windows WASAPI Loopback + 마이크 실시간 믹싱, 이어폰·헤드셋 호환) 추가
- [x] 녹음 실시간 디스크 스트리밍(`.wav.part` 주기적 flush/fsync) + 백그라운드 청크 `.m4a` 인코딩(UI 멈춤 제거) + 비정상 종료 자동 복구 + 녹음·STT 중 Windows 자동 절전 방지
- [x] 기본 엔진·모델을 Cohere Transcribe 2.0 (`crispasr` / `cohere-2`)으로 승격 (`crispasr.dll` 세션 기반 35초 무음 청킹 실시간 진행률·ETA, 실행 직전 RAM 체크로 `Q8_0`/`Q5_K` 자동 선택, `cohere-2-nano` 경량 옵션, `sorimd setup-crispasr`)
- [x] 프로젝트/CLI 이름을 `sorimd`로 변경하기 (`local-stt` → `sorimd`)
- [x] 매우 단순한 GUI 추가 및 일반 사용자용 UX 리디자인 (`sorimd gui`: 녹음 목록·재생·이름 변경, 일시정지/종료 확인, 실시간 dBFS/클리핑 미터, 5초 마이크 점검 + Windows/macOS/Linux 가이드, 설정 자동 저장)
- [x] 파일 열었을 때 초기 예상 시간 + progress마다 남은 시간과 완료 예상 시각(ETA) 표시 (CLI / GUI)
- [x] 변환 중 사용 리소스(CPU, 앱 RAM / 시스템 RAM) 표시 (CLI / GUI)
- [x] 사용 중인 모델, 언어, 엔진, 디바이스, VAD, 오프라인 설정을 `stdio` 및 GUI 화면에 명확히 표시
- [x] AMD / Intel 공용 Vulkan GPU 가속(`whisper-cpp`) 자동 설치(`sorimd setup-vulkan`) 및 `transcribe`/`probe`/`gui` 기본 `auto` 연동
- [x] `transcribe` 기본값 오프라인(`--offline`) + `.transcript.json`·`stdout` JSON 요약 기본 출력 정리
- [x] 기본값 `large-v3-turbo` 확정 (`large-v3` 풀 모델 대비 실측 비교 완료, `Qwen3-ASR` 보류/제외)
