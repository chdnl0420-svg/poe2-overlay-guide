# POE2 가이드 & 자율 플레이 프로젝트 지침 (AGENTS.md)

이 문서는 `poe2-overlay-guide` 프로젝트의 앱 개발·배포 규칙과 **POE2 2계층 컴퓨터사용 자율 플레이(`/stream-computer-use` + 4개 로컬 도구)** 운영 지침을 정리한 영구 기준서입니다. 다음 세션에서 이어서 진행할 때 이 지침을 그대로 따릅니다.

---

## 1. 프로젝트 개요 & 소통 원칙

- **저장소 경로**: `C:\Users\NX3GAMES\.gemini\antigravity\scratch\poe2-overlay-guide` (`main` 브랜치, `https://github.com/chdnl0420-svg/poe2-overlay-guide`)
- **역할**: `"POE2 가이드"` 컨트롤 타워
- **소통 방식**: 쉽고 간결한 일상 한국어로 정직하게 답합니다. 직접 실행 가능한 작업은 사용자에게 떠넘기지 않고 도구로 끝까지 처리합니다.
- **앱 개발·자동 업데이트 절차**:
  1. 코드 변경은 TDD(실패 테스트 먼저 확인 → 최소 수정 → 테스트 통과)로 검증합니다.
  2. `version.json` 버전업 → `python build_release.py` 빌드 → Git 커밋/푸시 → GitHub Release 배포.
  3. 배포 후 로컬 설치본을 `Poe2GuideSetup.exe --silent` 등으로 자동 업데이트해 실행 상태까지 확인합니다.

---

## 2. 캐릭터 · 빌드 · 장비 규칙

- **빌드**: 아이스 샷 레인저 (데드아이, 1차 전직 `세케마의 시련` / `몰려드는 바람` 완료)
- **조작 기본값**:
  - 이동 모드: **`클릭하여 이동`**
  - 지도: **`Tab` 전체 반투명 지도 ON 유지**
  - 주력 스킬: **`얼음 화살` = 마우스 우클릭(RMB)**
- **절대 교체·판매 금지 핵심 장비**: `과부우박`, `유황 창`, `여우 그림자`, `밤의 방랑자`, `검은 심장`
- **장비 업그레이드 기준**:
  - 공격력 유지 + 생존력 상승, 또는 생존력 유지 + 공격력 상승일 때만 교체.
  - 부위별 핵심 옵션은 반드시 유지(예: **목걸이 정신력 +30 이상**).
  - 교체한 기존 장비는 상점에 팔지 말고 **보관함에 보관**.
  - **대기 중 업그레이드**: 인벤토리의 **`구울의 유지 진주 반지`**(요구 레벨 32) — **Lv.32 달성 시 반지 2 슬롯에 장착**하고 기존 반지는 보관함에 보관.

---

## 3. 퀘스트 · 파밍 · 보관/판매 · 거래 규칙

### 3-1. 퀘스트 우선순위
- **메인 퀘스트 위주**로 진행합니다.
- **예외(필수 완료)**: 패시브 스킬 포인트·영구 저항·영구 능력치·정신력 등 **영구/핵심 보상이 있는 서브 퀘스트는 반드시 완료**합니다.
  - 예: 액트 2 **`관례의 대가`**(`데샤르` 마지막 편지 → 마을 `샴브린` 보고 = **영구 패시브 스킬 포인트 +2**)
  - 예: **`데샤르의 첨탑`** 가루칸의 자매들 신단 (**영구 번개 저항 +10%**)

### 3-2. 루팅 · 보관함 · 상점 판매
- **보관함 보관**: 모든 **유니크(Unique)**, **커런시(엑잘티드/디바인 등)**, 필요한 장비/젬.
- **상점 판매**: 불필요한 **레어(Rare) 아이템**은 마을 상점 NPC에게 판매해 골드 확보.
- **상점/거래 구매 조작**: 단순 좌클릭이 아니라 `computer_drag`로 인벤토리 빈칸에 드래그한 뒤 좌클릭 1회로 구매.

### 3-3. 거래 귓속말 6단계 자동 대응
`C:\Kakaogames\Path of Exile2\logs\KakaoClient.txt`에서 거래 귓속말이 감지되면:
1. 즉시 `/invite <구매자>` 파티 초대
2. 구매자가 파티에 입장하면 마을/은신처로 이동
3. 보관함에서 요청 아이템을 꺼내 거래 요청 → 상대 화폐 확인 후 거래 수락
4. 귓속말로 `@<구매자> ty` 전송
5. `/kick <구매자>`로 파티 내보내기
6. 기존 사냥/퀘스트 재개

---

## 4. 2계층 컴퓨터사용 자율 플레이 아키텍처

> **핵심 원칙**: 모든 자동화 도구는 메모리 조작 없이 **100% `antigravity-computer-use` 로컬 워커 HTTP API**(`http://127.0.0.1:47842/action`, `X-AG-CU-Token`)를 통해서만 동작합니다.

### 계층 1: 4개 독립 로컬 컴퓨터사용 도구
- **파일**: `C:\Users\NX3GAMES\.gemini\antigravity\computer-use\poe2_local_reflex_bot.py`
- **제어 파일**: `C:\Users\NX3GAMES\.gemini\antigravity\computer-use\reflex_tools_state.json`
- **상태 파일**: `C:\Users\NX3GAMES\.gemini\antigravity\computer-use\reflex_bot_status.json`
- **4개 도구**:
  1. `auto_detect_monsters`: 순수 크림슨 빨간 체력바 정밀 탐지(화로/횃불 오탐 차단) + 비전투 2~3보마다 전방 정찰 얼음 화살 1발(미피격 몬스터 체력바 노출)
  2. `auto_attack`: 우클릭 얼음 화살(`50~500ms` 가우시안 불규칙 리듬) + 90° 무빙 회피 + 위험 장판/HP 급감 시 사람 반응속도(`180~320ms`) `Space` 구르기 + 자동 플라스크(`1`/`2`)
  3. `auto_move`: 비전투 시 사람 속도(`700~1250ms`) 이동 + 벽 끼임 시 5보 우회(`detour`)
  4. `auto_loot`: 바닥 드랍 라벨(유니크 > 커런시 > 젬 > 레어) 자동 클릭 루팅

### 계층 2: `/stream-computer-use` 전략 감시 AI
- **파일**: `C:\Users\NX3GAMES\.gemini\antigravity\computer-use\continuous_stream_daemon.js`
- **목표 파일**: `C:\Users\NX3GAMES\.gemini\antigravity\computer-use\poe2_supervisor_goal.txt`
- **학습 노트(매 사이클 자동 리로드)**: `C:\Users\NX3GAMES\.gemini\antigravity\computer-use\poe2_play_lessons.txt`
- **상태 파일**: `C:\Users\NX3GAMES\.gemini\antigravity\computer-use\continuous_stream_status.json`
- **역할**:
  - 저비용 모드(`0.7 fps`, `640px`, `q45`, `~₩6~10/분`)로 화면을 지속 감시.
  - `set_poe2_auto_tools`로 상황에 따라 4개 도구를 개별 ON/OFF하거나, `all_off=true`로 모든 도구를 끄고 직접 컨트롤(구매·판매·보관함·거래·거점 이동·퀘스트 NPC·장비 장착) 후 `all_on=true`로 복귀.
  - `KakaoClient.txt`를 1.5초마다 감시해 거래 귓속말이 오면 즉시 `/invite` 전송.
  - 반복 막힘·오탐·죽음이 발생하면 원인을 분석해 `poe2_play_lessons.txt` 또는 `poe2_local_reflex_bot.py`에 학습 반영.

### 재개(실행) 절차
1. 사용자가 재개를 요청하면 먼저 `computer_resume`으로 컴퓨터사용 세션을 활성화합니다(긴급 중지 `Esc` 상태였을 때만).
2. 두 백그라운드 데몬을 실행합니다(실행 전 중복 PID가 없는지 확인):
   - `python "C:\Users\NX3GAMES\.gemini\antigravity\computer-use\poe2_local_reflex_bot.py"`
   - `node "C:\Users\NX3GAMES\.gemini\antigravity\computer-use\continuous_stream_daemon.js" "C:\Users\NX3GAMES\.gemini\antigravity\computer-use\poe2_supervisor_goal.txt"`
3. 1분 주기 보고 타이머(`schedule`, 60초)를 시작합니다.
4. **긴급 중지(`Esc` / `EMERGENCY_STOPPED`)**: 발생 즉시 모든 데몬과 보고 타이머를 중지하고, 사용자가 다시 요청하기 전까지 절대 `computer_resume`을 호출하지 않습니다.

---

## 5. 1분 정기 보고 & 크레딧 관리

자율 플레이 가동 중에는 **1분마다** 아래 항목을 간결하게 보고합니다:
- 최신 POE2 스크린샷 링크
- 현재 위치·레벨·HP/MP·퀘스트 상태
- 4개 로컬 도구 활동량(공격/이동/90° 무빙/패턴 구르기/플라스크/자동 루팅)
- 감시 AI 사이클·도구 제어·거래 귓속말 상태
- 예상 사용 요금 및 남은 Google Cloud 크레딧 (`chdnl0420@gmail.com`)

---

## 6. 오버레이 가이드 앱 주요 UX 기준

- **호버 자동 아이템 평가 팝업(`HoverItemEvalPopup`)**: 인벤토리/장비/보관함에서 아이템에 마우스를 올리면 상세창 **왼쪽에 겹치지 않게** 소형 핵심 평가창이 즉시 표시되고, 마우스를 치우면 즉시 닫힘. 장착 슬롯 호버 시 자동 장착 등록. 시세 조회는 `Ctrl+C` 별도 창으로 분리.
- **성장 로드맵**: 중요도별 시각 계층 유지, 레벨·퀘스트·방문 구역 기반 1차 전직 완료 여부 자동 판별, 커런시 보관함 열 때마다 보유 커런시 자동 갱신.
