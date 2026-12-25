# 합성 지연 보상 실험

저장소 루트의 PowerShell에서 기존 PyTorch 환경을 사용한다. 첫 명령은 합성 학습 데모이며 아래 세 검사는 개별 실행한다.

```powershell
$py = "$env:LOCALAPPDATA/Poe2Guide/detector-lab/.venv/Scripts/python.exe"
& $py -B -m tools.poe2_ppo_demo
& $py -B -m unittest discover -s tests -p test_poe2_rollout.py -v
& $py -B -m unittest discover -s tests -p test_poe2_ppo.py -v
& $py -B -m unittest discover -s tests -p test_poe2_ppo_demo.py -v
```

## build_rollout 입력

`decisions`와 `rewards`는 각각 dict의 list 또는 tuple이다. 각 dict에는 해당 표의 키만 모두 있어야 한다. 수는 유한한 int 또는 float이며 bool은 제외한다. ID는 공백만 있는 문자열이나 빈 문자열을 허용하지 않는다. `obs_dim`과 `action_dim`은 양의 int다.

| decisions 필드 | 타입 | 조건 |
|---|---|---|
| `episode_id`, `step` | str, int | 에피소드마다 0부터 1씩 증가하며 종료 후 ID 재사용 금지 |
| `policy_id` | str | 모든 행이 수집 시 지정한 정책 ID와 일치 |
| `obs`, `next_obs` | 각각 수의 list 또는 tuple | 길이 obs_dim, 같은 에피소드에서 다음 행의 obs와 직전 next_obs가 정확히 일치 |
| `mask` | bool의 list 또는 tuple | 길이 action_dim, True만 허용 행동 |
| `action`, `executed_action` | 각각 int | 두 값이 같고 0 ≤ action < action_dim, mask[action]이 True |
| `accepted` | bool | True 필수 |
| `old_logprob` | 수 | 선택 당시 마스크를 적용한 행동의 자연로그 확률, 0 이하 |
| `t`, `ack_t`, `next_t` | 각각 수(초) | 결정 ≤ 실행 확인 < 다음 관측, 같은 에피소드에서 직전 next_t와 다음 t가 일치 |
| `terminated`, `truncated` | 각각 bool | 진행 중에는 둘 다 False, 마지막에는 하나만 True |

| rewards 필드 | 타입 | 조건 |
|---|---|---|
| `episode_id`, `event_id` | 각각 str | 등록된 에피소드 안에서 사건 ID가 유일 |
| `occurred_at` | 수(초) | 같은 에피소드 시계로 기록한 발생 시각 |
| `value` | 수 | 할인 전 보상 |

실행 증거가 없거나 안전상 차단된 행동, 거부된 행동, 다른 행동으로 바뀐 실행은 수집 대상에서 제외한다. 안전 여부는 수집 측에서 마스크에 반영한다. 위반 행을 넘기면 전체 입력이 거부된다. 과거 결정론적 로그에서 누락값을 추정하거나 PPO 데이터로 이관하지 않는다.

## 전이와 보상 경계

완결된 에피소드가 하나 이상 필요하다. 반환값은 `list[Transition]`이며 각 전이는 불변이다. 관측과 마스크는 tuple로 고정한다. 결정 표에서 `accepted`, `executed_action`과 세 시각을 제외한 필드를 유지하고 `dt`(수, next_t − t > 0)와 `reward`(float, 사건 합계, 없으면 0)를 추가한다.

사건은 `ack_t ≤ occurred_at < next_t`에 귀속한다. 종료와 중단 모두 마지막 행만 오른쪽 끝을 포함한다. 중간 경계에서는 다음 행의 실행 확인이 그 시각과 같아야 다음 행에 포함된다. 실행 확인 전 공백이나 마지막 시각 밖의 사건은 거부한다.

`Agent.update`는 구조와 차원, actor와 critic 파라미터로 계산한 현재 `policy_id`를 대조한다. 같은 관측과 마스크로 다시 계산한 로그 확률과 `old_logprob`의 절대 차이는 1e-8 이하여야 한다. 현재 입력은 고정 길이 벡터다. 은닉층의 96차원 출력을 관측으로 연결하는 작업은 향후 통합 범위다.

초 단위 할인율은 `D = gamma ** dt`다. TD 오차는 `reward + D * V(next_obs) - V(obs)`이며 자연 종료(`terminated`)에서만 다음 가치를 0으로 둔다. 중단(`truncated`)은 다음 관측으로 부트스트랩한다. 두 경계 모두 다음 에피소드의 이점은 전달하지 않는다. GAE는 TD 오차에 `D * gae_lambda * 다음 이점`을 더하며 목표값은 현재 가치와 이점의 합이다.

## 합성 데모 해석

첫 관측의 첫 값이 음수면 행동 0, 양수면 행동 1이 정답이다. 두 경우를 같은 수로 만든다. 첫 단계에서 대기 2는 금지한다. 이후 두 단계는 대기만 허용하며 첫 선택과 무관하게 같은 관측을 준다. 보상은 순서대로 0, 0, 마지막에 정답이면 +1이고 오답이면 -1이다.

갱신마다 현재 정책으로 16개 에피소드를 새로 만든다. 각 단계는 1초이며 시작 0.25초 뒤 실행을 확인한다. 결과는 마지막 단계 시작 0.5초 뒤 발생한다. 금지 행동을 선택하면 즉시 중단한다.

학습 입력의 절댓값은 0.7~0.9다. 별도 시드로 만든 평가 입력 16개의 절댓값은 0.95~1.05다. 같은 평가 입력에서 정답 행동의 확률을 평균한 값이 before와 32회 갱신 후 after다. mask_violations는 수집한 전이의 금지 행동 수다.

CPU 한 스레드에서 메모리만 사용한다. 게임 연결과 모델 저장은 없다. 수치는 이 합성 문제에서 지연된 결과로 첫 선택을 학습하는지 보여준다. 실제 게임 성과를 예측하지 않는다.
