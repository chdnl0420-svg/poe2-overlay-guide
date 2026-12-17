---
trigger: always_on
---

# POE2 가이드 & 자율 플레이 프로젝트 규칙

이 워크스페이스에서 작업하거나 POE2 자율 플레이를 재개할 때는 반드시 프로젝트 루트의 `AGENTS.md` 지침을 읽고 그대로 따릅니다.
- 퀘스트: 메인 퀘스트 위주 + 영구 보상 서브 퀘스트(`관례의 대가` 패시브 +2 등) 필수 완료.
- 자율 플레이: 4개 로컬 컴퓨터사용 도구(`poe2_local_reflex_bot.py`) + `/stream-computer-use` 감시 AI(`continuous_stream_daemon.js`) 2계층 구조 유지, 1분마다 스크린샷·활동량·크레딧(`chdnl0420@gmail.com`) 보고, `Esc` 긴급 중지 시 즉시 정지.
- 앱 수정: **모든 코드 작업은 항상 `/CAP:implement` 스킬 절차**(브랜치/CL + TDD)로 진행하고, 버전업·빌드·GitHub Release 배포 및 로컬 자동 업데이트까지 완료.
