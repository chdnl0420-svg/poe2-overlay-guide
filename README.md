# ❄️ POE2 레인저 데드아이 아이스샷 오버레이 가이드

카카오게임즈 **Path of Exile 2 (1.0.0 *Conquerors of Wraeclast*)** 전용 투명 오버레이 가이드 앱입니다.  
게임 메모리를 읽지 않습니다. 가이드가 공식 로그와 클립보드를 사용하며, Gemini 자동 진행을 실행하면 게임 창을 캡처하고 입력을 보냅니다.

## Gemini 자동 진행

게임 창을 열고 왼쪽 **Gemini 자동 진행** 탭에서 **실행**을 누릅니다. 첫 실행은 정지 상태입니다. 진행 중 업데이트하거나 앱을 종료하면 다음 실행 때 이어서 시작합니다. 게임 창이 전면에 있고 게임 HUD와 각 모듈의 연결이 확인된 후에 입력합니다. **정지** 버튼이나 **Esc**로 종료합니다. 정지와 Esc는 자동 재개도 취소합니다. 트레이에 숨기면 진행은 계속됩니다.

- 앱의 기존 Gemini 키, GEMINI_API_KEY 환경 변수, 이 PC의 Antigravity Gemini 키 순으로 읽습니다. 키가 없으면 대시보드에서 저장하세요. 설치 파일은 개인 키를 포함하지 않습니다.
- 실행 중 게임 화면과 대화, 현재 게임 상태가 Google Gemini Live로 전송되며 API 요금이 발생할 수 있습니다. 채팅 등 화면 안에 보이는 정보도 포함될 수 있습니다. 이용 전 게임 운영 정책을 확인하세요.
- 채팅에서 상태를 조회하고 탐색 방향을 요청할 수 있습니다. Gemini가 질문하면 선택 후 확정하거나 거절하세요. 사냥과 재연결은 자동으로 진행합니다. 연결이 끊기면 이전 선택 요청은 취소됩니다.
- 로컬 화면 인식으로 이동·전투·포위 회피·체크포인트 복귀를 처리합니다. 화면 인식 오류나 사망이 발생할 수 있습니다. 거래·판매·장비 해제·패시브 배분은 이 탭에서 실행하지 않습니다.
- Windows PowerShell과 내장 게임 전용 워커를 사용합니다. 실행 기록과 개인별 학습 설정은 `%APPDATA%\Poe2Guide\play`에 저장됩니다. 기존 외부 자동 플레이가 실행 중이면 먼저 정지하세요.

### 스킬과 기록

게임 설정의 13개 슬롯과 화면 아이콘을 대조해 현재 스킬을 선택합니다. 기본 바와 Ctrl 보조 바를 확인하며, 스킬을 쓰기 직전에 다시 인식합니다. 빈 슬롯, 인식이 불확실한 아이콘, 특수 조건을 판정할 수 없는 스킬은 자동 사용을 보류합니다. 창 비율과 UI 배율에 따라 인식률이 달라질 수 있습니다. 기본 구르기와 탈출 사격은 별도 동작입니다.

로컬 인식 자료는 [PoE2DB 스킬 젬 목록](https://poe2db.tw/kr/Skill_Gems)의 스킬 231종에서 추출한 수치 특징과 역할 분류입니다. 원본 아이콘은 설치 파일에 포함하지 않습니다.

`%APPDATA%\Poe2Guide\play`에서 `session.jsonl`은 시작·정지·부활과 플라스크를, `agent.jsonl`은 스킬·조준·이동·회피와 관찰된 체력바 폭을 기록합니다. 입력 수락만으로 명중이나 처치를 확정할 수 없습니다.

### Codex MCP

설치 후 Codex CLI에서 한 번 등록합니다.

```powershell
codex mcp add poe2-guide -- "$env:LOCALAPPDATA\POE2GuideOverlay\Poe2GuideMCP.exe"
```

- `check_update`는 조회만 수행합니다. `update_guide`는 열린 가이드에 업데이트를 요청합니다.
- `start_gemini_play`와 `stop_gemini_play`는 열린 가이드로 전달됩니다. 4초 안에 전달되지 않은 요청은 만료됩니다.
- `get_play_status`에서 설치 버전, 연결 상태, 인식 스킬, 입력 횟수를 확인합니다. 시작·설치 요청의 응답과 완료 여부는 별개입니다.
- `get_play_log`의 `source`는 `agent` 또는 `session`이고 `limit`은 1~100입니다. `get_play_screenshot`은 실행 중인 게임의 최근 캡처를 반환합니다. 게임 채팅이 포함될 수 있습니다.

## 주요 기능
- **실시간 액트 1~6 & 엔드게임 진행 가이드:** `KakaoClient.txt` 자동 감지로 현재 지역 할 일·다음 이동지·전환점(Lv.11/16/31/45/80) 안내
- **공식 1.0 패시브 트리 투명 오버레이:** `PathOfBuilding-PoE2` 1.0.0 공식 5,422개 노드 실제 좌표 기반 다음 찍을 노드·리스펙(뺄/추가) 경로 시각화
- **아이템 `Ctrl+C` 자동 평가 + 실시간 거래소 시세:** 레벨/패시브 맞춤 등급 판정 + `api.poe2scout.com` 실시간 디바인/엑잘 시세 및 공식 거래소 바로가기
- **내장 MCP 서버 (`mcp_server.py`):** Codex / Antigravity / Claude Desktop과 JSON-RPC 2.0 stdio로 연동
- **GitHub Releases 자동 업데이터 (`updater.py`, 시작 3초 뒤 첫 확인 후 5분마다 확인) & 다크 판타지 설치 마법사 (`installer_gui.py`)**

## 설치 및 실행
### 1) 일반 사용자 (설치 마법사)
- GitHub Releases에서 `Poe2GuideSetup.exe`를 내려받아 실행하면 자동 설치, Antigravity MCP 등록, 바탕화면/시작 메뉴 바로가기 생성까지 한 번에 완료됩니다.

### 2) 개발자 로컬 실행
```powershell
python -m pip install websocket-client psutil
python main.py
```

### 3) 단일 설치 파일(`dist/Poe2GuideSetup.exe`) 빌드
```powershell
python build_release.py
```

### 4) 테스트 실행
```powershell
python -m unittest discover -p "test_*.py" -v
```
