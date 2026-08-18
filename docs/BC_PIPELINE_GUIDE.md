# Walker S2 Simulation Behavior Cloning 실습 가이드

이 문서는 Walker S2 `Packing_Box` 시뮬레이션에서 키보드 시연을 수집하고, LeRobot ACT policy를 학습한 뒤, 학습된 checkpoint로 Isaac Sim의 로봇을 구동하는 전체 절차를 설명한다.

2026-08-18에 실제로 다음 경로를 끝까지 실행해 검증했다.

```text
키보드 teleoperation
→ LeRobotDataset 수집
→ 저장 episode replay
→ ACT offline behavior cloning
→ checkpoint 로드
→ Isaac Sim policy rollout
→ 평가 episode 저장 및 시각화
```

관련 시스템 구조와 코드 관계는 [`TECHNICAL_ARCHITECTURE.md`](./TECHNICAL_ARCHITECTURE.md)를 참고한다.

## 1. 검증된 결과

이번 실습에서 생성된 주요 산출물은 다음과 같다.

| 산출물 | 경로 | 내용 |
|---|---|---|
| 학습 dataset | `datasets/walker_packing_bc_v1` | 23 episodes, 1,997 frames, 30 FPS |
| 학습 결과 | `outputs/train/walker_packing_act_v1` | ACT, 5,000 steps |
| 마지막 checkpoint | `outputs/train/walker_packing_act_v1/checkpoints/005000/pretrained_model` | `last` symlink가 이 checkpoint를 가리킴 |
| policy 평가 dataset | `datasets/eval_walker_packing_act_v1` | 마지막 checkpoint의 simulation rollout |

이 결과는 전체 파이프라인이 동작함을 의미한다. Policy의 작업 성공률이나 새로운 초기 상태에 대한 일반화 성능까지 검증됐다는 의미는 아니다.

## 2. 현재 제어 범위

현재 keyboard teleoperator는 Walker S2의 보행이나 하체를 제어하지 않는다. 제어 대상은 다음과 같다.

- 왼팔 end-effector 6DoF
- 오른팔 end-effector 6DoF
- 왼쪽 gripper
- 오른쪽 gripper

Teleoperation 입력은 14차원이지만, IK와 robot controller를 거친 뒤 dataset에는 다음 20차원 action이 저장된다.

```text
양팔 관절 14
+ finger joint 4
+ gripper state 2
= action 20차원
```

ACT는 네 카메라 영상과 20차원 robot state를 입력으로 받고 20차원 joint action을 출력한다.

## 3. 환경 실행

호스트에서 repository의 Git root로 이동한다.

```bash
cd /home/seco/projects/WalkerS2/baseline
./run.sh
```

Keyboard teleoperation과 Isaac Sim 화면을 사용해야 하므로 `--headless`를 붙이지 않는다. `run.sh`는 repository를 다음 컨테이너 경로로 mount한다.

```text
/workspace/GlobalHumanoidRobotChallenge_2026_Baseline
```

이후의 명령은 모두 컨테이너 내부에서 실행한다.

Task 이름은 대소문자를 포함해 정확히 입력해야 한다.

```text
Packing_Box
```

`packing_box`나 `packing box`를 `--task` 값으로 사용하지 않는다.

## 4. 녹화 전 teleoperation 점검

데이터를 기록하지 않고 키보드 제어부터 확인한다.

```bash
/isaac-sim/python.sh -m lerobot.scripts.lerobot_teleoperate \
  --robot.type=walker_s2_sim \
  --robot.headless=false \
  --teleop.type=walker_s2_keyboard \
  --task=Packing_Box \
  --fps=60 \
  --display_data=false
```

Isaac Sim 로딩이 완료되면 `Enter`를 누른다.

### 4.1 Teleoperation 키

| 키 | 동작 |
|---|---|
| `1` / `3` | end-effector X + / - |
| `4` / `6` | end-effector Y + / - |
| `7` / `9` | end-effector Z + / - |
| `y` / `u` | X축 회전 + / - |
| `v` / `b` | Y축 회전 + / - |
| `n` / `m` | Z축 회전 + / - |
| `k` / `l` | gripper open / close |
| `o` | 제어하는 팔 전환 |
| `0` | 양팔 mirror mode 전환 |
| `+` / `-` | 제어 속도 증가/감소 |
| `h` | home pose |
| `Ctrl+C` | teleoperation 종료 |

점검 기준:

1. 왼팔이 translation 명령에 반응한다.
2. `o`를 누르면 오른팔로 전환된다.
3. 양쪽 gripper가 반응한다.
4. `h`를 누르면 home pose로 복귀한다.
5. head 좌우 및 wrist 좌우 카메라 영상이 표시된다.

## 5. Behavior Cloning dataset 수집

Dataset 이름은 실험마다 새 이름을 사용하는 편이 안전하다. 아래는 새로운 `walker_packing_bc_v2`를 수집하는 예다.

```bash
/isaac-sim/python.sh -m lerobot.scripts.lerobot_record \
  --robot.type=walker_s2_sim \
  --robot.headless=false \
  --teleop.type=walker_s2_keyboard \
  --task=Packing_Box \
  --dataset.root=/workspace/GlobalHumanoidRobotChallenge_2026_Baseline/datasets/walker_packing_bc_v2 \
  --dataset.repo_id=local/walker_packing_bc_v2 \
  --dataset.num_episodes=30 \
  --dataset.episode_time_s=10 \
  --dataset.single_task="Manipulate the packing box with both arms" \
  --dataset.fps=30 \
  --dataset.video=true \
  --dataset.push_to_hub=false \
  --display_data=false \
  --play_sounds=false
```

시뮬레이터 준비가 끝나면 `Enter`를 눌러 전체 recording session을 시작한다.

### 5.1 Recording 제어 키

| 키 | 동작 |
|---|---|
| `Enter` | recording session 시작 |
| `←` | 현재 episode를 폐기하고 다시 녹화 |
| `→` | 현재 episode를 조기에 종료하고 저장 |
| `Esc` | 전체 recording 종료 |

실패한 시연은 `←`로 폐기한다. `→`는 episode를 삭제하는 키가 아니라 현재까지 기록한 짧은 episode를 저장하는 키다.

### 5.2 데이터 품질 기준

- 실패한 동작을 학습 dataset에 포함하지 않는다.
- 처음에는 한 가지 일관된 조작 전략만 시연한다.
- 의미 없는 정지 구간을 최소화한다.
- 시작 pose와 종료 조건을 일정하게 유지한다.
- 복잡한 작업은 5~10초 정도의 완결된 시연을 30~50개 이상 모은다.
- 일반화 학습은 고정 조건에서 동작을 먼저 학습한 뒤 초기 위치 변화를 추가한다.

### 5.3 정상 저장 여부 확인

호스트 또는 컨테이너에서 다음을 확인한다.

```bash
sed -n '1,25p' datasets/walker_packing_bc_v2/meta/info.json
find datasets/walker_packing_bc_v2/meta/episodes -type f
find datasets/walker_packing_bc_v2/videos -type f
```

정상 dataset에는 최소한 다음 파일들이 있어야 한다.

```text
dataset/
├── data/chunk-*/file-*.parquet
├── meta/
│   ├── episodes/chunk-*/file-*.parquet
│   ├── info.json
│   ├── stats.json
│   └── tasks.parquet
└── videos/
    ├── observation.images.head_left/...
    ├── observation.images.head_right/...
    ├── observation.images.wrist_left/...
    └── observation.images.wrist_right/...
```

Recording 종료 후 video encoding과 `dataset.finalize()`가 끝나서 shell prompt가 돌아올 때까지 컨테이너를 강제 종료하지 않는다.

같은 `dataset.root`가 이미 존재하면 현재 구현은 새 dataset에 timestamp suffix를 붙인다. 실제 저장 경로는 시작 로그와 `datasets/` 디렉터리에서 다시 확인한다.

## 6. 저장 episode 확인

### 6.1 Isaac Sim에서 action replay

Episode 0을 실제 Walker S2 motion으로 재생한다.

```bash
/isaac-sim/python.sh -m lerobot.scripts.lerobot_replay \
  --robot.type=walker_s2_sim \
  --robot.headless=false \
  --task=Packing_Box \
  --dataset.root=/workspace/GlobalHumanoidRobotChallenge_2026_Baseline/datasets/walker_packing_bc_v2 \
  --dataset.repo_id=local/walker_packing_bc_v2 \
  --dataset.episode=0 \
  --dataset.fps=30 \
  --play_sounds=false
```

Isaac Sim 로딩 완료 후 `Enter`를 누른다. 다른 시연은 `--dataset.episode` 번호만 변경한다.

Replay로 다음을 검증할 수 있다.

- action 순서와 20차원 schema
- dataset frame 로딩
- robot controller 적용
- 시연 동작의 재현 여부

### 6.2 Rerun에서 카메라/state/action 확인

```bash
/isaac-sim/python.sh -m lerobot.scripts.lerobot_dataset_viz \
  --repo-id=local/walker_packing_bc_v2 \
  --root=/workspace/GlobalHumanoidRobotChallenge_2026_Baseline/datasets/walker_packing_bc_v2 \
  --episode-index=0 \
  --num-workers=0 \
  --mode=local
```

`lerobot_dataset_viz`에서는 네 카메라, `observation.state`, `action`, timestamp를 함께 확인할 수 있다.

## 7. ACT Behavior Cloning 학습

현재처럼 episode가 비교적 짧은 dataset에는 ACT 기본값인 `chunk_size=100`보다 작은 chunk가 적합하다. 검증된 설정은 다음과 같다.

```text
chunk_size=30
n_action_steps=10
```

- Policy가 30 frame 분량의 action을 예측한다.
- 그중 10 frame을 실행한 뒤 새로운 observation으로 다시 추론한다.
- 30 FPS 기준으로 약 0.33초마다 policy가 새 action chunk를 생성한다.

### 7.1 5,000-step smoke training

```bash
/isaac-sim/python.sh -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=local/walker_packing_bc_v2 \
  --dataset.root=/workspace/GlobalHumanoidRobotChallenge_2026_Baseline/datasets/walker_packing_bc_v2 \
  --policy.type=act \
  --policy.device=cuda \
  --policy.chunk_size=30 \
  --policy.n_action_steps=10 \
  --output_dir=/workspace/GlobalHumanoidRobotChallenge_2026_Baseline/outputs/train/walker_packing_act_v2 \
  --job_name=walker_packing_act_v2 \
  --batch_size=4 \
  --num_workers=4 \
  --steps=5000 \
  --save_freq=1000 \
  --eval_freq=0 \
  --log_freq=100 \
  --wandb.enable=false
```

CUDA out-of-memory가 발생하면 다음 값을 사용한다.

```text
--batch_size=2
--num_workers=2
```

`output_dir`가 이미 존재하면 새 이름을 사용한다. Resume이 아닌 학습은 기존 output directory를 덮어쓰지 않는다.

학습 중에는 Isaac Sim이 실행되지 않는다. 이 학습은 저장된 dataset만 읽는 offline behavior cloning이다. 따라서 simulation 화면은 checkpoint를 저장한 뒤 별도의 rollout으로 확인한다.

### 7.2 학습 결과

정상 완료되면 다음과 같은 구조가 생긴다.

```text
outputs/train/walker_packing_act_v2/
└── checkpoints/
    ├── 001000/pretrained_model/
    ├── 002000/pretrained_model/
    ├── 003000/pretrained_model/
    ├── 004000/pretrained_model/
    ├── 005000/pretrained_model/
    └── last -> 005000
```

`pretrained_model/`에는 적어도 policy config와 model weights가 있어야 한다.

```text
config.json
model.safetensors
train_config.json
```

## 8. 학습된 checkpoint를 Isaac Sim에서 실행

Walker S2 policy rollout은 `lerobot-eval`이 아니라 `lerobot_record --policy.path`를 사용한다.

```bash
/isaac-sim/python.sh -m lerobot.scripts.lerobot_record \
  --robot.type=walker_s2_sim \
  --robot.headless=false \
  --task=Packing_Box \
  --policy.path=/workspace/GlobalHumanoidRobotChallenge_2026_Baseline/outputs/train/walker_packing_act_v2/checkpoints/005000/pretrained_model \
  --policy.device=cuda \
  --dataset.root=/workspace/GlobalHumanoidRobotChallenge_2026_Baseline/datasets/eval_walker_packing_act_v2 \
  --dataset.repo_id=local/eval_walker_packing_act_v2 \
  --dataset.num_episodes=3 \
  --dataset.episode_time_s=10 \
  --dataset.single_task="Manipulate the packing box with both arms" \
  --dataset.fps=30 \
  --dataset.video=true \
  --dataset.push_to_hub=false \
  --display_data=false \
  --play_sounds=false
```

Simulator 로딩이 끝나면 `Enter`를 누른다. 이 실행에서는 keyboard teleoperator가 아니라 ACT policy가 action을 생성하므로 `--teleop.type`을 추가하지 않는다.

평가 dataset의 repository name은 반드시 `eval_`로 시작해야 한다.

```text
정상: local/eval_walker_packing_act_v2
오류: local/walker_packing_act_v2_eval
```

Runtime data flow:

```mermaid
flowchart LR
    SIM[Isaac Sim / WalkerS2sim] -->|4 RGB cameras + 20D state| PRE[ACT preprocessor]
    PRE --> POLICY[ACTPolicy.select_action]
    POLICY -->|20D action| POST[ACT postprocessor]
    POST --> ROBOT[WalkerS2sim.send_action]
    ROBOT --> SIM
    SIM --> DATASET[eval LeRobotDataset]
```

## 9. 평가 결과 확인

Policy rollout도 LeRobot dataset으로 저장된다.

```bash
/isaac-sim/python.sh -m lerobot.scripts.lerobot_dataset_viz \
  --repo-id=local/eval_walker_packing_act_v2 \
  --root=/workspace/GlobalHumanoidRobotChallenge_2026_Baseline/datasets/eval_walker_packing_act_v2 \
  --episode-index=0 \
  --num-workers=0 \
  --mode=local
```

현재 Packing Box 경로에는 자동 success evaluator가 연결돼 있지 않다. 다음 기준으로 수동 평가한다.

| 결과 | 설명 |
|---|---|
| 완전 성공 | 시연한 목표 동작을 끝까지 재현 |
| 부분 성공 | 접근은 하지만 grasp 또는 후속 동작 실패 |
| 정지 | action 변화가 거의 없음 |
| 발산 | 학습 분포와 다른 방향으로 큰 동작 |
| 진동 | 연속 action이 불안정하게 왕복 |

한 번의 성공 화면만으로 policy 성능을 확정하지 않는다. 최소 10회 실행해 성공 횟수와 실패 형태를 기록한다.

## 10. Checkpoint 비교

마지막 checkpoint가 항상 가장 좋은 것은 아니다. 동일한 초기 조건에서 다음 checkpoint를 각각 여러 번 실행해 비교한다.

```text
checkpoints/001000/pretrained_model
checkpoints/003000/pretrained_model
checkpoints/005000/pretrained_model
```

Rollout 명령의 `--policy.path`와 평가 dataset 이름만 바꾼다. 예:

```text
dataset: local/eval_walker_packing_act_v2_step3000
policy:  checkpoints/003000/pretrained_model
```

Training loss가 가장 낮은 checkpoint보다 simulator 성공률이 높은 checkpoint를 선택한다.

## 11. 자주 발생하는 문제

### 11.1 `meta/episodes`가 없다는 오류

대표 오류:

```text
FileNotFoundError: Provided directory does not contain any parquet file:
.../meta/episodes
```

의미:

- RGB video나 action parquet가 일부 존재할 수 있다.
- 하지만 episode-level metadata가 finalize되지 않았다.
- LeRobot은 로컬 dataset 로딩에 실패한 뒤 `repo_id`를 Hugging Face에서 찾으려 할 수 있다.
- `local/...` repository가 Hub에 없으므로 뒤이어 401 또는 repository-not-found 오류가 표시된다.

예방:

- recording 종료 후 encoding/finalize 완료까지 기다린다.
- 컨테이너를 강제 종료하지 않는다.
- 학습 전 `meta/episodes/chunk-*/file-*.parquet` 존재를 확인한다.
- 불완전한 smoke dataset 대신 정상 finalize된 새 dataset을 사용한다.

### 11.2 Hugging Face 401

Local dataset에서 401이 발생했다고 해서 인증이 항상 원인은 아니다. 먼저 로그 앞부분에 로컬 metadata 로딩 오류가 있는지 확인한다. `meta/episodes`가 없으면 local load 실패 후 Hub fallback이 발생할 수 있다.

### 11.3 Dataset 경로가 예상과 다름

같은 `dataset.root`가 이미 있으면 timestamp가 붙은 새 경로가 생성될 수 있다.

```text
walker_packing_bc_v2_YYYYMMDD_HHMMSS
```

학습 명령에는 실제 생성된 디렉터리를 지정한다.

### 11.4 Policy가 움직이지 않음

다음 순서로 확인한다.

1. 원본 episode가 simulator replay에서 움직이는가.
2. 수집 action 20차원이 시간에 따라 실제로 변하는가.
3. 시연 대부분이 정지 frame은 아닌가.
4. `config.json`에 네 카메라와 20차원 state/action이 등록됐는가.
5. `chunk_size=30`, `n_action_steps=10`이 저장됐는가.
6. 1,000/3,000/5,000 checkpoint를 비교한다.
7. 데이터가 부족하면 성공 시연을 추가한다.

### 11.5 `display_data=true` 문제

현재 Walker recording 경로에서는 별도 Rerun 실시간 표시보다 Isaac Sim과 Walker camera visualizer를 사용하는 편이 안전하다. Recording과 policy rollout에서는 다음 값을 유지한다.

```text
--display_data=false
```

저장 후 `lerobot_dataset_viz`로 데이터를 확인한다.

## 12. 다음 실험 권장 순서

전체 pipeline 검증 후에는 다음 순서로 성능을 개선한다.

1. 1,000/3,000/5,000 checkpoint를 동일 조건에서 각 3회 평가한다.
2. 가장 좋은 checkpoint의 성공률을 10회 이상 측정한다.
3. 실패 원인을 접근, grasp, 이동, release 단계로 분류한다.
4. 실패 단계의 성공 시연을 추가 수집한다.
5. 5~10초 길이의 고품질 episode 50개 이상으로 확장한다.
6. 10,000~20,000 step 학습과 과적합 여부를 비교한다.
7. 물체 또는 robot 초기 상태를 소폭 바꿔 일반화를 평가한다.

## 13. 전체 명령 순서 요약

```text
1. ./run.sh
2. lerobot_teleoperate         # 키보드와 scene 점검
3. lerobot_record + teleop     # 시연 수집
4. lerobot_replay              # 저장 action 검증
5. lerobot_dataset_viz         # 카메라/state/action 검증
6. lerobot_train               # ACT offline BC
7. lerobot_record + policy     # checkpoint simulation rollout
8. lerobot_dataset_viz         # rollout 결과 검토
9. checkpoint/데이터 비교 및 개선
```

이 과정을 한 번 성공하면 이후 실험에서는 dataset 이름, output 이름, checkpoint 경로만 새 실험에 맞게 변경하면 된다.
