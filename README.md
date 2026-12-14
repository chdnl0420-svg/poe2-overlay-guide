# ❄️ POE2 레인저 데드아이 아이스샷 오버레이 가이드

카카오게임즈 **Path of Exile 2 (1.0.0 *Conquerors of Wraeclast*)** 전용 투명 오버레이 가이드 앱입니다.  
게임 메모리를 전혀 읽지 않고, 공식 로그(`KakaoClient.txt`)와 클립보드(`Ctrl+C`)만으로 안전하게 동작합니다.

## 주요 기능
- **실시간 액트 1~6 & 엔드게임 진행 가이드:** `KakaoClient.txt` 자동 감지로 현재 지역 할 일·다음 이동지·전환점(Lv.11/16/31/45/80) 안내
- **공식 1.0 패시브 트리 투명 오버레이:** `PathOfBuilding-PoE2` 1.0.0 공식 5,422개 노드 실제 좌표 기반 다음 찍을 노드·리스펙(뺄/추가) 경로 시각화
- **아이템 `Ctrl+C` 자동 평가 + 실시간 거래소 시세:** 레벨/패시브 맞춤 등급 판정 + `api.poe2scout.com` 실시간 디바인/엑잘 시세 및 공식 거래소 바로가기
- **내장 MCP 서버 (`mcp_server.py`):** Antigravity / Claude Desktop과 JSON-RPC 2.0 stdio로 연동
- **GitHub Releases 자동 업데이터 (`updater.py`) & 다크 판타지 설치 마법사 (`installer_gui.py`)**

## 설치 및 실행
### 1) 일반 사용자 (설치 마법사)
- GitHub Releases에서 `Poe2GuideSetup.exe`를 내려받아 실행하면 자동 설치, Antigravity MCP 등록, 바탕화면/시작 메뉴 바로가기 생성까지 한 번에 완료됩니다.

### 2) 개발자 로컬 실행
```powershell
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
