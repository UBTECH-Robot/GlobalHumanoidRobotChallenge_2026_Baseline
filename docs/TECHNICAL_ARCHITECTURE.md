# Walker S2 / GHRC 2026 Baseline 기술 아키텍처

이 문서는 저장소를 처음 전달받은 개발자가 시스템의 경계, 실행 경로, 데이터 흐름을 먼저 이해하도록 작성한 코드 기반 분석 문서다. 세부 알고리즘을 줄 단위로 설명하기보다 실행 가능한 경로와 핵심 객체의 관계를 우선한다.

표시 규칙:

- **코드로 확인됨**: 현재 저장소의 정의부와 호출부를 함께 확인한 사실
- **높은 가능성**: 코드 구조상 합리적이지만 Isaac Sim 등 외부 런타임 내부 동작까지 저장소에서 검증하지 못한 내용
- **추가 확인 필요**: 현재 코드만으로 확정할 수 없거나 코드/문서가 불일치하는 내용

분석 기준 Git HEAD는 `d72c60e` (`main`)이며 실제 Git 루트는 이 문서의 상위 `baseline/` 디렉터리다.

# 1. Project Overview

## 1.1 프로젝트 목적

**코드로 확인됨.** 이 저장소는 Global Humanoid Robot Challenge 2026용 Walker S2 휴머노이드 양팔 조작 baseline이다. 핵심 목적은 다음의 end-to-end 흐름을 하나의 코드베이스에서 제공하는 것이다.

1. NVIDIA Isaac Sim에서 네 종류의 대회 작업 장면을 구성한다.
2. Walker S2의 양팔 14축과 양쪽 그리퍼를 키보드 또는 계산된 궤적으로 제어한다.
3. 네 개 RGB 카메라, 관절 상태, 환경 물체 pose, 실행 action을 LeRobotDataset 형식으로 수집한다.
4. 수집한 고정 데이터셋으로 LeRobot policy를 offline 학습한다.
5. checkpoint를 로드해 같은 `lerobot-record` 제어 루프에서 policy inference를 수행하고 결과를 다시 기록한다.
6. 저장된 action을 simulation에서 replay한다.

주요 기능 포함 여부:

| 영역 | 포함 여부 | 실제 범위 |
|---|---:|---|
| 로봇 제어 | 예 | Walker S2 **시뮬레이션 articulation**의 양팔/그리퍼 제어. Walker S2 실기 SDK 연결 구현은 없음 |
| 시뮬레이션 | 예 | Isaac Sim 5.1, USD scene/robot asset, physics/render callback |
| 수동 데이터 수집 | 예 | Walker 전용 키보드 teleoperation + `LeRobotDataset` |
| 자동 데이터 수집 | 예 | Task 1~3 IK/trajectory 기반, Task 4 dataset replay 기반 |
| 학습 | 예 | LeRobot offline training pipeline; ACT, Diffusion, PI0/PI05, SmolVLA 등 factory 등록 |
| 추론 | 예 | `lerobot-record --policy.path=...`에서 observation → policy → 20D action → simulator |
| dataset replay | 예 | `lerobot-replay`와 Task 4 auto collector |
| RL actor/learner | 코드 포함 | LeRobot HIL-SERL 일반 기능이며 Walker 기본 경로와 연결되지 않음 |
| async inference | 코드 포함 | gRPC policy server/client 일반 기능이며 Walker 기본 경로와 연결되지 않음 |

## 1.2 이 저장소에서 LeRobot의 역할

**코드로 확인됨.** 패키지 이름과 버전은 `lerobot==0.5.1`이다. 프로젝트는 LeRobot을 단순 의존성으로 import하는 것이 아니라 `src/lerobot/` 전체를 포함한 fork 위에 Walker 기능을 추가했다.

LeRobot이 제공하는 공통 기반:

- CLI와 dataclass 설정 파싱: `src/lerobot/configs/parser.py :: wrap()`
- robot/teleoperator 추상 인터페이스 및 factory
- `LeRobotDataset` V3 계열 저장, metadata, image/video encoding
- policy config/model/preprocessor/postprocessor factory
- PyTorch/Accelerate 학습 루프, checkpoint, Hugging Face Hub 연동
- Rerun 시각화, Gym 환경 평가, 선택적 async inference와 RL actor/learner

이 프로젝트가 추가하거나 Walker에 맞게 연결한 부분:

- `WalkerS2sim`, `WalkerS2Config`, `IsaacSimRobotInterface`
- `WalkerS2KeyboardTeleop`
- Isaac Sim scene/IK/coordinate transform인 `Ubtech_sim/`
- `AutoCollectBase`와 네 task collector
- Walker를 factory 및 record/replay/teleoperate 흐름에 연결한 분기
- Walker observation state를 policy에서 20차원으로 제한하는 일부 학습/정책 변경

# 2. System Architecture

## 2.1 전체 구조

시스템은 크게 네 층이다.

1. **실행/설정 층**: CLI entry point와 Draccus 기반 dataclass config가 실행 모드를 결정한다.
2. **LeRobot orchestration 층**: robot/teleop/policy/dataset factory와 control/training loop가 객체를 조립한다.
3. **Walker adapter 층**: `WalkerS2sim`이 LeRobot의 `Robot` 계약을 Isaac Sim에 맞춰 구현한다.
4. **simulation 층**: `SimulationApp`, `World`, `SceneBuilder`, `IsaacSimRobotInterface`, `DualArmIK`, USD/URDF asset이 실제 물리/센서/제어를 담당한다.

```mermaid
flowchart TD
    User[User / shell] --> Container[run.sh / Docker + Isaac Sim 5.1]
    Container --> CLI{Execution mode}

    CLI --> TeleopCLI[lerobot-teleoperate]
    CLI --> RecordCLI[lerobot-record]
    CLI --> ReplayCLI[lerobot-replay]
    CLI --> AutoCLI[auto_collect_main]
    CLI --> TrainCLI[lerobot-train]
    CLI --> EvalCLI[lerobot-eval: Gym env only]

    TeleopCLI --> Draccus[parser.wrap + dataclass config]
    RecordCLI --> Draccus
    ReplayCLI --> Draccus
    AutoCLI --> Draccus

    Draccus --> RobotFactory[make_robot_from_config]
    RobotFactory --> Walker[WalkerS2sim]
    Draccus --> TeleopFactory[make_teleoperator_from_config]
    TeleopFactory --> Keyboard[WalkerS2KeyboardTeleop]

    Walker --> SimApp[Isaac SimulationApp]
    SimApp --> World[Isaac World]
    Walker --> Scene[SceneBuilder]
    Scene --> Assets[Task YAML + USD assets]
    Walker --> Interface[IsaacSimRobotInterface]
    Interface --> Articulation[Isaac Articulation]
    Interface --> Cameras[4 Isaac Camera objects]
    Interface --> IK[DualArmIK / Pinocchio]

    Keyboard --> PhysicsCB[World physics callback]
    PhysicsCB --> IK
    IK --> Articulation
    Articulation --> Observation[20D robot state + optional 7N object poses]
    Cameras --> Observation

    RecordCLI --> Dataset[LeRobotDataset]
    RecordCLI --> PolicyFactory[make_policy + processors]
    Observation --> PolicyFactory
    PolicyFactory --> Action[20D named action]
    Action --> Walker
    Observation --> Dataset
    Action --> Dataset

    AutoCLI --> Collectors[Task collectors]
    Collectors --> Scene
    Collectors --> Interface
    Collectors --> Dataset

    Dataset --> TrainCLI
    TrainCLI --> Torch[PyTorch + Accelerate training]
    Torch --> Checkpoint[policy + processor checkpoint]
    Checkpoint --> PolicyFactory
```

## 2.2 두 simulation 경로

**코드로 확인됨.** `Ubtech_sim`은 두 방식으로 사용된다.

- 주 경로: `WalkerS2sim.connect()`가 `SceneBuilder`, `DataLogger`, `DualArmIK`를 내부 부품으로 가져와 LeRobot runtime에 붙인다.
- 독립 경로: `Ubtech_sim/main.py`가 LeRobot 없이 scene → robot → grasp planner loop를 직접 조립하려 한다.

현재 정상적인 제품 경로로 읽어야 하는 것은 첫 번째다. 독립 경로에는 현 코드와 맞지 않는 인자/파일명이 있어 그대로는 실행되지 않는다(16장 참조).

# 3. Repository Structure

아래 트리는 구조 이해에 중요한 파일만 추린 것이다.

```text
baseline/
├── README.md                         # GHRC 2026 기능/외부 공식 문서 인덱스
├── Dockerfile                        # Isaac Sim 5.1 기반 실행 이미지와 Python 의존성
├── run.sh                            # GPU/X11/device/cache를 마운트해 컨테이너를 여는 호스트 진입점
├── pyproject.toml                    # lerobot 0.5.1 패키지, 의존성, console script 등록
├── assets/                           # Hugging Face Git submodule; Walker/scene/part USD와 s2.urdf
├── Ubtech_sim/
│   ├── config/
│   │   ├── Part_Sorting.yaml         # Task 1 scene/object/robot/grasp 설정
│   │   ├── Conveyor_Sorting.yaml     # Task 2 conveyor, parts, bins, grasp stage 설정
│   │   ├── Foam_Inlaying.yaml        # Task 3 foam/parts/boxes 설정
│   │   └── Packing_Box.yaml          # Task 4 box/foam 및 robot 설정
│   ├── source/
│   │   ├── SceneBuilder.py           # YAML 기반 USD scene 생성, randomization, reset, object pose I/O
│   │   ├── DualArmIK.py              # Pinocchio 기반 양팔 IK
│   │   ├── RobotArticulation.py      # 독립 simulation 예제용 articulation adapter
│   │   ├── coordinate_utils.py       # world ↔ robot/Pinocchio 좌표 변환
│   │   ├── grasp_planner.py          # 독립 예제의 대상 선택/추적 grasp planner
│   │   ├── DataLogger.py             # pose CSV와 camera HDF5 logger
│   │   └── config_loader.py          # YAML 및 상대 root_path 해석
│   └── main.py                       # 독립 Isaac Sim demo 진입점(현재 불일치 있음)
└── src/lerobot/
    ├── scripts/
    │   ├── lerobot_teleoperate.py    # 수동 제어 진입점
    │   ├── lerobot_record.py         # teleop 또는 policy 기반 dataset 수집/추론 진입점
    │   ├── lerobot_replay.py         # dataset action replay 진입점
    │   ├── lerobot_train.py          # offline policy 학습 진입점
    │   ├── lerobot_eval.py           # Gym vector environment policy 평가; Walker 직접 평가는 아님
    │   ├── auto_collect_main.py      # Task 1~4 자동 수집 dispatch
    │   └── auto_collect_conveyor_segmented.py # Task 2 short/long 분할 수집
    ├── robots/
    │   ├── robot.py                  # LeRobot Robot ABC
    │   ├── config.py                 # RobotConfig choice registry
    │   ├── utils.py                  # config.type → robot factory
    │   └── walker_s2_sim/
    │       ├── walkers2simConfig.py  # Walker/Isaac/camera/joint/task 설정
    │       ├── walkers2sim.py        # LeRobot Robot ↔ Isaac Sim lifecycle/control/observation bridge
    │       ├── isaac_sim_robot_interface.py # articulation, camera, gripper, IK 저수준 adapter
    │       ├── head_stereo_visualizer.py    # 4-view OpenCV consumer thread
    │       └── ros2_teleop_subscriber.py    # 선택적 ROS2 subscriber; 현재 주 경로 미연결
    ├── teleoperators/
    │   ├── teleoperator.py           # Teleoperator ABC
    │   ├── utils.py                  # config.type → teleoperator factory
    │   └── walker_s2_keyboard/
    │       ├── teleop_config.py      # 14D Cartesian delta/key mapping config
    │       └── teleop.py             # evdev/pynput listener와 key state → delta 변환
    ├── auto_collect/
    │   ├── auto_collect_config.py    # 자동 수집 CLI dataclass
    │   ├── auto_collect_base.py      # dataset/episode lifecycle와 interpolation 공통 구현
    │   ├── task_part_sorting.py      # Task 1 sequence
    │   ├── task_conveyor_sorting.py  # Task 2 conveyor-aware sequence
    │   ├── task_conveyor_sorting_segmented.py # Task 2 dual dataset fan-out
    │   ├── task_foam_inlaying.py     # Task 3 dual/sequential-arm sequence
    │   └── task_packing_box.py       # Task 4 source dataset replay collector
    ├── datasets/                     # LeRobotDataset, metadata, encoding, async image writer
    ├── policies/                     # ACT/Diffusion/PI0/PI05/SmolVLA/etc config/model/processor
    ├── processor/                    # observation/action/policy processing pipeline
    ├── configs/                      # Draccus parser, train/eval/policy config
    ├── optim/                        # optimizer/scheduler factory
    ├── envs/                         # LIBERO/MetaWorld/Gym 평가 환경 factory
    ├── async_inference/              # 선택적 gRPC policy server/robot client
    ├── rl/                           # 선택적 HIL-SERL actor/learner 구조
    ├── cameras/                      # 실제 카메라용 공통 LeRobot adapters
    ├── motors/                       # 실제 모터 bus adapters; Walker sim은 사용하지 않음
    └── transport/                    # async/RL gRPC protobuf와 transport utility
```

`src/lerobot/robots/`와 `teleoperators/`에 다른 실제 로봇 구현이 많은 이유는 LeRobot fork 전체를 포함하기 때문이다. Walker simulation의 호출 경로에서 이 구현들은 선택되지 않는다.

# 4. How to Run

## 4.1 환경 시작

호스트에서:

```bash
./run.sh
# 또는 X11 없는 실행 컨테이너
./run.sh --headless
```

`run.sh`는 애플리케이션을 직접 시작하지 않는다. Docker GPU/X11/input device/cache mount를 구성하고 `ghrc_2026:v0` 컨테이너 안에서 `pip install -e . --no-deps` 후 shell을 연다.

Docker image 자체는 다음처럼 빌드하는 구성이지만 로컬 README에는 정확한 build 명령이 없으므로 image tag는 `run.sh` 기본값과 맞춰야 한다.

```bash
docker build -t ghrc_2026:v0 .
```

## 4.2 Walker 키보드 teleoperation

```bash
/isaac-sim/python.sh -m lerobot.scripts.lerobot_teleoperate \
  --robot.type=walker_s2_sim \
  --robot.headless=false \
  --teleop.type=walker_s2_keyboard \
  --task=Packing_Box \
  --display_data=false
```

호출 흐름:

```text
command
→ lerobot.scripts.lerobot_teleoperate.main()
→ parser.wrap()가 TeleoperateConfig 생성
→ make_teleoperator_from_config() → WalkerS2KeyboardTeleop
→ make_robot_from_config() → WalkerS2sim
→ teleop.connect() + robot.connect()
→ robot.attach_teleop()
→ Enter 대기 중 robot.step()
→ teleop_loop()
→ Isaac World physics callback이 key state를 읽고 IK/그리퍼 command 적용
```

## 4.3 수동 dataset 기록

```bash
/isaac-sim/python.sh -m lerobot.scripts.lerobot_record \
  --robot.type=walker_s2_sim \
  --robot.headless=false \
  --teleop.type=walker_s2_keyboard \
  --task=Part_Sorting \
  --dataset.root=/workspace/datasets/part_sorting \
  --dataset.repo_id=<user>/<dataset> \
  --dataset.num_episodes=10 \
  --dataset.single_task=Part_Sorting \
  --dataset.video=true \
  --dataset.push_to_hub=false
```

생성 객체: `RecordConfig`, `WalkerS2sim`, `WalkerS2KeyboardTeleop`, 세 기본 processor pipeline, `LeRobotDataset`, `VideoEncodingManager`, 입력 listener. 기본값으로 PNG image writer subprocess도 생성될 수 있다.

## 4.4 policy inference + 결과 기록

Walker의 실제 checkpoint inference 경로는 Gym용 `lerobot-eval`이 아니라 policy를 넘긴 `lerobot-record`다.

```bash
/isaac-sim/python.sh -m lerobot.scripts.lerobot_record \
  --robot.type=walker_s2_sim \
  --robot.headless=false \
  --task=Part_Sorting \
  --policy.path=/path/to/checkpoint/pretrained_model \
  --dataset.root=/workspace/datasets/inference_result \
  --dataset.repo_id=<user>/<result-dataset> \
  --dataset.num_episodes=10 \
  --dataset.single_task=Part_Sorting \
  --dataset.push_to_hub=false
```

`RecordConfig`는 teleop과 policy 중 하나 이상을 요구한다. `--policy.path`에서 config/weights와 저장된 pre/postprocessor를 로드하고, 매 loop마다 `predict_action()`을 호출한다.

## 4.5 dataset replay

```bash
/isaac-sim/python.sh -m lerobot.scripts.lerobot_replay \
  --robot.type=walker_s2_sim \
  --task=Part_Sorting \
  --dataset.root=/workspace/datasets/part_sorting \
  --dataset.repo_id=<user>/<dataset> \
  --dataset.episode=0
```

episode의 `action`을 named dict로 복원해 `WalkerS2sim.send_action()`에 전달한다. `observation.state[20:]`가 있으면 replay 전에 환경 물체 pose 복원을 시도한다.

## 4.6 자동 데이터 수집

```bash
/isaac-sim/python.sh -m lerobot.scripts.auto_collect_main \
  --robot.type=walker_s2_sim \
  --auto_collect.task=Part_Sorting \
  --auto_collect.repo_id=<user>/<dataset> \
  --auto_collect.root=/workspace/datasets/auto_part_sorting \
  --auto_collect.num_episodes=10 \
  --auto_collect.record_data=true
```

지원 registry는 `Part_Sorting`, `Conveyor_Sorting`, `Foam_Inlaying`, `Packing_Box`다. segmented conveyor는 별도 module로 실행한다.

```bash
/isaac-sim/python.sh -m lerobot.scripts.auto_collect_conveyor_segmented \
  --robot.type=walker_s2_sim \
  --auto_collect.task=Conveyor_Sorting \
  --auto_collect.repo_id=<user>/<dataset> \
  --auto_collect.num_episodes=10
```

## 4.7 offline training

```bash
lerobot-train \
  --dataset.repo_id=<user>/<dataset> \
  --dataset.root=/path/to/dataset \
  --policy.type=act \
  --output_dir=outputs/train/walker_act \
  --job_name=walker_act \
  --policy.device=cuda
```

console command는 `pyproject.toml`에 등록되어 있다. 동일 코드는 `/isaac-sim/python.sh -m lerobot.scripts.lerobot_train ...`로도 진입할 수 있다.

## 4.8 Gym policy 평가

`lerobot-eval`은 `EnvConfig`로 `pusht`, LIBERO, MetaWorld 등의 Gym vector env를 만드는 경로다. `WalkerS2sim` factory를 사용하지 않으므로 Walker simulator 직접 평가 명령으로 해석하면 안 된다.

## 4.9 독립 `Ubtech_sim/main.py`

문서상 의도된 명령은 `/isaac-sim/python.sh Ubtech_sim/main.py`다. 그러나 현재 코드는 16장의 불일치 때문에 **그대로 실행 가능한 진입점으로 분류하지 않는다**.

## 4.10 console script 등록 범위

`pyproject.toml`은 `lerobot-record`, `lerobot-replay`, `lerobot-teleoperate`, `lerobot-train`, `lerobot-eval` 등을 등록한다. `auto_collect_main`, segmented collector, `async_inference`, `rl.actor`, `rl.learner`는 console script로 등록되지 않아 `python -m ...` 방식이 필요하다.

# 5. Runtime Flow

## 5.1 공통 simulation 초기화

```text
CLI arguments
→ parser.wrap() / draccus.parse()
→ WalkerS2Config.load_from_yaml(task) (task를 명시한 실행)
→ make_robot_from_config()
→ WalkerS2sim.__init__()
→ WalkerS2sim.connect()
   → SimulationApp 생성
   → task YAML의 root_path + scene_usd stage open
   → World(physics_dt, rendering_dt) 생성/physics 초기화
   → SceneBuilder(task_cfg).build_all()
   → SceneBuilder.build_robot()
   → World.play() + 10 physics warm-up steps
   → IsaacSimRobotInterface 생성/initialize()
      → Articulation 연결
      → joint name → DOF index 매핑
      → 초기 joint pose 적용
      → 4 Isaac Camera 초기화
      → DualArmIK 생성/Pinocchio joint mapping
   → SceneBuilder.init_coordinate_transform()
   → hold joint target snapshot
   → physics/render callback 등록
```

## 5.2 teleoperation loop

`lerobot_teleoperate.py :: teleop_loop()`의 바깥 loop는 observation과 teleop action을 읽지만, Walker에서는 processed teleop action을 직접 articulation에 보내지 않고 `robot_action_to_send=None`으로 바꾼다.

실제 motion은 `World.step()`가 호출할 때 실행되는 `WalkerS2sim._robot_control_callback()`에서 일어난다.

```text
evdev/pynput input thread
→ WalkerS2KeyboardTeleop._pressed_keys + _keyboard_cmd_queue
→ teleop_loop(): robot.get_observation(), teleop.get_action()
→ Walker branch: robot.send_action(None)
→ WalkerS2sim.send_action(None) calls World.step(render=True)
→ World invokes _robot_control_callback(step_size)
→ teleop.get_action_numpy(frame_id)
→ left_delta/right_delta (6D each) + gripper scalars
→ current EE pose + delta
→ IsaacSimRobotInterface.control_dual_arm_ik()
→ DualArmIK.solve_dual_arm()
→ hold arm targets + gripper mode update
→ Articulation.apply_action(position/effort)
```

## 5.3 policy inference loop

```text
WalkerS2sim.get_observation()
→ build_dataset_frame(..., prefix="observation")
→ observation.state + observation.images.*
→ predict_action()
→ prepare_observation_for_inference_walker_s2()
→ saved/configured preprocessor
→ PreTrainedPolicy.select_action()
→ postprocessor
→ make_robot_action() maps tensor indices to 20 action names
→ robot_action_processor
→ WalkerS2sim.send_action(action_dict)
→ _pending_absolute_action = 20D copy
→ World.step()
→ _robot_control_callback consumes pending action
→ arm position targets + gripper flags
→ Isaac articulation command
→ action/observation/task written to LeRobotDataset
```

## 5.4 replay loop

```text
LeRobotDataset(episode=N)
→ filter episode frames
→ optional initial env state = first observation.state[20:]
→ robot.set_environment_state()
→ for each dataset action
   → action vector + dataset feature names → action dict
   → robot.get_observation() (processor context)
   → robot_action_processor
   → WalkerS2sim.send_action()
   → World.step() / physics callback / articulation
```

## 5.5 training loop

```text
TrainPipelineConfig.validate()
→ Accelerate runtime/device setup
→ make_dataset() → LeRobotDataset + delta timestamps/transforms
→ make_policy(dataset metadata)
→ make_pre_post_processors()
→ make_optimizer_and_scheduler()
→ torch DataLoader(num_workers=cfg.num_workers)
→ for each update step
   → batch = next(loader)
   → preprocessor(batch)
   → policy.forward(batch)
   → accelerator.backward(loss)
   → grad clip → optimizer.step() → scheduler.step()
   → log / checkpoint / optional Gym eval
→ optional Hub push
```

# 6. Core Components

## 6.1 Walker S2 / Robot

위치: `src/lerobot/robots/walker_s2_sim/walkers2sim.py :: WalkerS2sim`

- 역할: LeRobot `Robot` 인터페이스를 Isaac Sim Walker articulation에 맞춰 구현하는 최상위 adapter
- 생성: `src/lerobot/robots/utils.py :: make_robot_from_config()`
- 호출자: teleoperate, record, replay, auto collect entry point
- 호출 대상: `SimulationApp`, `World`, `SceneBuilder`, `IsaacSimRobotInterface`, `HeadStereoVisualizer`
- 입력: `WalkerS2Config`, teleop attachment, named 20D action dict
- 출력: flat `RobotObservation`, 실제 적용/기록용 `RobotAction`
- 생명주기: constructor → `connect()` → 반복 `get_observation()/send_action()/step()` → episode `reset()` → `disconnect()`
- 의미: 여기의 “robot”은 실물 SDK 객체가 아니라 simulation 전체를 LeRobot robot처럼 보이게 하는 facade다.

## 6.2 Simulator / Simulation Environment

- simulator runtime: NVIDIA Isaac Sim `SimulationApp`
- environment/time owner: Isaac `World`
- scene composer: `Ubtech_sim/source/SceneBuilder.py :: SceneBuilder`
- robot low-level access: `IsaacSimRobotInterface`
- assets: task YAML이 가리키는 warehouse/table/box/part/robot USD 및 `s2.urdf`
- reset: `WalkerS2sim.reset()`이 callback 해제 → scene reset/randomization → 필요한 task에서 `World.reset()` → robot pose reset → settle → callback 재등록 순으로 실행

## 6.3 Controller / IK

`WalkerS2sim._robot_control_callback()`이 상위 controller다. 매 physics step에 두 제어 모드 중 하나를 선택한다.

- absolute action mode: inference/replay 20D action을 hold target으로 변환
- teleop mode: 6D EE delta를 `IsaacSimRobotInterface.control_dual_arm_ik()`에 전달

IK는 `Ubtech_sim/source/DualArmIK.py :: DualArmIK`가 Pinocchio URDF model로 계산한다. 최종 joint position/effort는 Isaac `Articulation.apply_action()`으로 적용한다.

## 6.4 Teleoperation

위치: `src/lerobot/teleoperators/walker_s2_keyboard/teleop.py :: WalkerS2KeyboardTeleop`

- 입력 backend: 우선 evdev, 실패 시 pynput
- motion 입력: x/y/z/rx/ry/rz, active arm, optional mirrored bimanual mode
- raw action: 14D logical action = left delta 6 + right delta 6 + two gripper scalars
- simulation 전달: `get_action_numpy()` 결과를 physics callback이 직접 소비
- 스레드: evdev listener 또는 pynput listener가 background에서 key state를 갱신

## 6.5 Observation

위치: `src/lerobot/robots/walker_s2_sim/walkers2sim.py :: WalkerS2sim.get_observation()`

- joint/finger state는 `IsaacSimRobotInterface.get_joint_states()`에서 가져온다.
- RGB는 `get_camera_rgbd()`에서 얻고 `torch.float32`, `(H,W,3)`, `[0,1]`로 반환한다.
- object pose는 `SceneBuilder.get_object_poses_flat()` 결과를 scalar key로 분해한다.
- 속도/토크 `_vel_*`, `_tor_*`도 raw observation에 추가되지만 `observation_features`에 없으므로 dataset frame에는 포함되지 않는다.

## 6.6 Action

20D named action 순서:

1. left arm 7 joint positions
2. right arm 7 joint positions
3. left/right finger positions 4
4. `left_gripper`, `right_gripper` 2

그리퍼 scalar는 `< -0.5`일 때 close/gripping으로 해석된다. callback은 gripping 시 finger position drive를 NaN으로 건너뛰고 positive close effort를 적용하며, open 시 position drive와 stuck 보조 effort를 사용한다.

## 6.7 Camera

dataset에 노출되는 camera는 `head_left`, `head_right`, `wrist_left`, `wrist_right` 네 개다. `IsaacSimRobotInterface`는 추가 dummy camera 두 개도 생성하지만 `WalkerS2sim.CAMERA_NAMES`와 dataset feature에는 포함하지 않는다.

## 6.8 Dataset

위치: `src/lerobot/datasets/lerobot_dataset.py :: LeRobotDataset`

- record/auto collect가 `LeRobotDataset.create()`로 schema와 metadata를 만든다.
- loop가 `add_frame()`으로 RAM episode buffer에 누적한다.
- `save_episode()`가 episode metadata/data/video를 저장한다.
- `VideoEncodingManager`와 `AsyncImageWriter`가 image/video I/O를 main control loop에서 분리한다.
- 학습은 같은 dataset metadata에서 policy input/output feature와 normalization stats를 유도한다.

## 6.9 Policy

위치: `src/lerobot/policies/factory.py`

- config `type`으로 ACT, Diffusion, PI0, PI05, SmolVLA 등 class를 선택한다.
- dataset metadata로 `input_features`와 `output_features`를 결정한다.
- 새 model 또는 `from_pretrained()` checkpoint를 생성한다.
- policy별 pre/postprocessor가 normalization, device 이동, 이름 변경, tokenizer 등의 경계를 담당한다.

## 6.10 Auto collectors

`AutoCollectBase`는 dataset, connect/settle, episode retry/reset/save/finalize를 제공한다. task subclass는 grasp/place pose와 stage sequence만 specialization한다.

- `TaskPartSorting`: part 종류와 배치 순서에 따른 pick/place
- `TaskConveyorSorting`: conveyor에서 움직이는 part를 추적하는 stage motion
- `TaskFoamInlaying`: dual 또는 sequential arm execution
- `TaskPackingBox`: IK sequence가 아니라 기존 source dataset action replay
- `TaskConveyorSortingSegmented`: frame을 short/long dataset으로 fan-out

# 7. Worker Architecture

## 7.1 Walker 기본 runtime의 결론

**코드로 확인됨.** Walker control pipeline에는 `ObservationWorker`, `InferenceWorker`, `ActionWorker` 같은 named worker가 없다. simulation/control/policy inference는 기본적으로 CLI를 실행한 main process에서 순차 수행하고, Isaac callback은 `World.step()`에 등록된다.

```text
Main process: record_loop / teleop_loop
↓ World.step()
Isaac physics callback: observation-independent control update
↓ Articulation command
Isaac simulator

Background input thread
↓ shared key state / deque
Walker physics callback

Main process dataset.add_frame
↓ JoinableQueue / Queue
Async image writer processes and threads
↓ PNG/video staging files
```

## 7.2 실제 concurrency 단위

| 이름 | 정의/생성 | 프로세스/스레드 | 입력 | 출력/통신 | simulator/policy 관계 | lifecycle |
|---|---|---|---|---|---|---|
| Isaac physics/render callbacks | `WalkerS2sim._register_world_callbacks()` | 외부 Isaac runtime가 `World.step()` 중 호출. 별도 OS worker 여부는 저장소에서 확인 불가 | step size, shared robot/teleop state | articulation command, pose logging, camera cache | simulator 핵심. policy는 pending action을 통해 간접 연결 | connect 등록, reset 때 해제/재등록, disconnect 해제 |
| `EvdevKeyboardListener` | `walker_s2_keyboard/teleop.py` | daemon thread 1개 | `/dev/input` events | `_pressed_keys`, `_keyboard_cmd_queue` shared memory | policy와 무관; simulator callback이 소비 | teleop connect/start → disconnect/stop |
| pynput listener | 동일 파일, evdev fallback | pynput background listener | OS keyboard events | 같은 shared state | 동일 | connect → disconnect |
| `HeadStereoVisualizer` | `head_stereo_visualizer.py`; `WalkerS2sim.__init__()` | daemon consumer thread 1개 | maxsize 2 frame queue | OpenCV 2x2 window | render callback이 producer | 첫 frame에서 lazy start; 명시적 `stop()` 호출은 현재 Walker disconnect에 없음 |
| `AsyncImageWriter` | `datasets/image_writer.py`; `LeRobotDataset.create()/start_image_writer()` | 설정에 따라 threads-only 또는 N subprocess × M threads | `(image, path, compression)` queue | PNG files, `task_done()` | sensor frame 저장만 담당; control/simulator/policy와 직접 통신 없음 | dataset create/start → finalize/stop |
| PyTorch DataLoader workers | `lerobot_train.py :: train()` | `cfg.num_workers` subprocess | dataset indices | prefetched batch queue | training policy input 공급; simulator 없음 | training DataLoader 생명주기 |
| async policy server/client | `async_inference/policy_server.py`, `robot_client.py` | 별도 server/client process로 실행하며 gRPC thread pool 및 receiver thread 사용 | serialized observations / policy instructions | timed action chunk via gRPC + local Queue | 일반 LeRobot remote inference 구조 | **Walker 기본 entry에서 생성되지 않음** |
| RL actor/learner | `rl/actor.py`, `rl/learner.py` | 설정에 따라 process 또는 thread + gRPC | transitions, interactions, parameters | multiprocessing Queue + gRPC | HIL-SERL용 일반 구조 | **Walker 기본 entry에서 생성되지 않음** |

## 7.3 Actor 의미 구분

저장소의 `src/lerobot/rl/actor.py`에서 actor는 reinforcement learning rollout service다. Walker simulation의 `Articulation` 또는 auto collector를 actor라고 부르지 않는다. 현재 Walker CLI/factory에서 RL `actor_cli()`를 호출하는 경로는 없다.

# 8. Simulation Architecture

## 8.1 생성과 scene load

`WalkerS2sim.connect()`가 모든 simulation resource의 owner다.

1. `SimulationApp({width, height, headless})`
2. `omni.usd.get_context().open_stage(scene_path)`
3. `World(stage_units_in_meters=1.0, physics_dt, rendering_dt)`
4. `SceneBuilder(task_cfg).build_all()`
5. `SceneBuilder.build_robot()`
6. `World.play()`와 warm-up
7. `IsaacSimRobotInterface.initialize()`
8. callback 등록

## 8.2 SceneBuilder의 task별 책임

`SceneBuilder.build_all()`은 YAML에 key가 있을 때만 table, conveyor, box, foam, part를 만든다. robot은 `build_all()` 밖에서 별도로 생성한다.

- Task 1: Part A/B asset pool, 개별 개수와 randomization
- Task 2: conveyor surface velocity, A/B cloned parts, 두 bin
- Task 3: 두 box/group과 parts, fixed/random spawn
- Task 4: foam을 포함한 box asset. 독립 foam 생성은 생략

## 8.3 Robot model load

- visual/physics articulation: YAML의 `robot.robot_usd`, 현재 모두 `Collected_s2_v1_ecbg/s2_v1.usd`
- kinematics: `WalkerS2Config.urdf_path`, 기본 `assets/resources/s2.urdf`
- articulation root: `/Root/Ref_Xform/Ref`

USD는 Isaac 물리/센서 모델이고 URDF는 Pinocchio IK model이다. `CoordinateTransform`이 두 모델의 world/base 좌표를 연결한다.

## 8.4 Step과 callback

`WalkerS2sim.step(render)`는 `World.step(render)`의 얇은 wrapper다. 한 step에서 등록된 callback이 다음 역할을 수행한다.

- `robot_control`: hold/pending/teleop target을 articulation에 적용
- `score_input_record`: target transforms를 `DataLogger`로 전달
- `foam_sync`: Task 4 compatibility hook; 현재 구현은 no-op
- `camera_images`: 네 RGB frame을 cache하고 visualizer queue로 전달

**높은 가능성.** callback의 정확한 순서와 physics/render thread scheduling은 Isaac Sim `World` 구현이 결정한다. 저장소는 등록 이름과 callback 내용만 보장한다.

## 8.5 Reset

`WalkerS2sim.reset()`:

1. callback unregister
2. `SceneBuilder.reset()`으로 task objects 재생성/재배치
3. Task 1/3은 prim 교체 때문에 `World.reset()`과 `scatter_after_reset()`
4. `IsaacSimRobotInterface.reset()`으로 모든 joints/velocity/IK runtime 초기화
5. 5 settle steps
6. pending action/camera cache/teleop/gripper state 초기화
7. initial hold target snapshot
8. callback 재등록

## 8.6 Environment state 저장/복원

Task 1~3은 물체당 `[x,y,z,qx,qy,qz,qw]` 7개 값을 observation state 뒤에 추가한다. `set_environment_state()`는 같은 flat layout을 `SceneBuilder.set_object_poses_from_flat()`으로 되돌린 뒤 약 0.2초의 non-render physics settle을 수행한다.

# 9. Policy / LeRobot Integration

## 9.1 경계

| 기능 | LeRobot 공통 코드 | Walker/project 코드 |
|---|---|---|
| CLI/config | `parser.wrap`, Draccus dataclass/choice registry | Walker config subclass와 `--task` YAML 선택 |
| Robot interface | `Robot`, `RobotConfig`, factory pattern | `WalkerS2sim`, `WalkerS2Config`, factory branch |
| Teleoperation interface | `Teleoperator`, processor pipeline | Walker keyboard keys/callback consumption |
| Dataset | `LeRobotDataset`, schema, metadata, encoding | Walker 20D feature names, 4 camera keys, object pose features |
| Policy | `PreTrainedPolicy`, model/processor factories | Walker observation preparation 및 state 20D 제한 변경 |
| Training | generic offline PyTorch/Accelerate loop | Walker dataset stats/state slicing을 위한 변경 |
| Simulation | LeRobot 공통 기능 아님 | Isaac Sim/SceneBuilder/IK 전체 |
| Auto collection | LeRobot 기본 record와 dataset API 재사용 | task별 trajectory/replay collector 전체 |

## 9.2 Policy 생성

`make_policy()`는 dataset metadata를 `PolicyFeature`로 바꾸고 `cfg.type`에 해당하는 policy class를 선택한다. `cfg.pretrained_path`가 있으면 `from_pretrained()`, 없으면 새 model constructor를 호출한 뒤 device로 옮긴다.

등록된 주요 policy: `tdmpc`, `diffusion`, `act`, `vqbet`, `pi0`, `pi0_fast`, `pi05`, `sac`, `smolvla`, `sarm`, `groot`, `xvla`, `wall_x`.

README가 Walker baseline 예로 강조하는 것은 ACT, Diffusion, PI0/PI05, SmolVLA지만 factory 등록은 이보다 넓다. 등록되어 있다는 사실이 Walker dataset과 모든 policy 조합의 검증 완료를 의미하지는 않는다.

## 9.3 Inference 경계

`predict_action()`은 다음 네 경계를 명시적으로 통과한다.

1. dataset frame → batched tensor: `prepare_observation_for_inference_walker_s2()`
2. model input normalization/rename/device: policy preprocessor
3. inference: `policy.select_action()`
4. output unnormalization: postprocessor

이후 `make_robot_action()`이 dataset의 `action.names` 순서를 이용해 tensor를 named dict로 바꾸므로, checkpoint와 runtime dataset action schema의 순서 일치가 중요하다.

# 10. Data Flow

## 10.1 Raw observation schema

기본 resolution에서:

| 데이터 | 실제 raw key/type/shape | dataset key/shape |
|---|---|---|
| arm positions | 14 scalar `torch.float32` keys (`*.pos`) | `observation.state[0:14]` |
| finger positions | 4 scalar keys | `observation.state[14:18]` |
| gripper mode | `left_gripper`, `right_gripper` scalar | `observation.state[18:20]` |
| object poses | `object_i_x` ... `object_i_qw`, scalar × 7N | `observation.state[20:20+7N]` |
| RGB | `head_left`, `head_right`, `wrist_left`, `wrist_right`; tensor `(480,640,3)`, float `[0,1]` | `observation.images.<name>`, schema `(480,640,3)` |
| arm velocity/torque | `_vel_<joint>`, `_tor_<joint>`, 각 14 scalar | dataset schema에 없으므로 저장되지 않음 |

N은 Task 1에서 `num_parts_a + num_parts_b`(현재 4), Task 2에서 `2 * num_parts`(현재 8), Task 3에서 `num_boxes * num_parts`(현재 6), Task 4에서 Walker schema상 0이다.

따라서 현재 YAML 기준 `observation.state`는 Task 1 48D, Task 2 76D, Task 3 62D, Task 4 20D다.

## 10.2 Dataset frame 변환

`build_dataset_frame()`은 feature metadata의 `names` 순서로 scalar dictionary를 `np.float32` vector로 모은다. image는 `observation.images.` prefix를 제거한 raw key에서 직접 가져온다.

```text
RobotObservation flat dict
→ robot_observation_processor (기본 identity)
→ build_dataset_frame
→ {
     "observation.state": np.ndarray[20+7N],
     "observation.images.head_left": Tensor/array[H,W,3],
     ...
   }
```

## 10.3 Inference tensor 변환

dataset frame의 image key에는 `image` 문자열이 포함되므로 Walker preparation 함수가 `(H,W,C)`를 `(C,H,W)`로 permute하고 모든 tensor에 batch dimension을 추가한다.

```text
observation.state: [D] → [1,D]
observation.images.*: [H,W,3] → [1,3,H,W]
task: str
robot_type: str
```

Walker raw image는 이미 `[0,1]` float이므로 Walker 전용 preparation은 일반 함수와 달리 `/255`를 하지 않는다.

## 10.4 Action flow

```text
policy output Tensor [1,20]
→ postprocessor
→ make_robot_action()
→ 20 named floats
→ robot_action_processor
→ WalkerS2sim.send_action()
→ np.ndarray [20] in _pending_absolute_action
→ physics callback
→ arm target [14], finger/gripper state [4+2]
→ ArticulationActions
```

Teleoperation의 14D Cartesian-delta action은 dataset action이 아니다. Walker record 분기에서는 teleop의 14D dict를 simulator에 보내지 않고 callback으로 제어한 뒤, `send_action(None)`이 현재 20D joint state/gripper mode를 반환하여 그 값을 dataset action으로 저장한다.

# 11. Configuration

## 11.1 설정 계층

```text
CLI --a.b=value
→ parser.wrap()
→ draccus.parse(dataclass)
→ RobotConfig / TeleoperatorConfig / PreTrainedConfig choice registry
→ WalkerS2Config / WalkerS2KeyboardTeleopConfig / concrete policy config
→ task 선택 시 WalkerS2Config.load_from_yaml()
→ Ubtech_sim/config/<Task>.yaml
```

Hydra는 사용하지 않는다. `omegaconf`가 Docker dependency에 있지만 주 실행 설정은 Draccus + dataclass + YAML이다.

## 11.2 설정 소유권

| 항목 | 결정 위치 |
|---|---|
| robot type | CLI `--robot.type`; `RobotConfig` choice registry |
| task/scene | `--task` 또는 `--auto_collect.task` → `WalkerS2Config.load_from_yaml()` |
| USD asset/robot pose/object counts | `Ubtech_sim/config/*.yaml` |
| URDF | `WalkerS2Config.urdf_path` |
| headless/window | `WalkerS2Config.headless/sim_width/sim_height` |
| physics/render frequency | `physics_dt=1/200`, `rendering_dt=1/20` 기본값 |
| record/control frequency | `DatasetRecordConfig.fps=30`, `TeleoperateConfig.fps=60`, `AutoCollectConfig.fps=30` |
| camera resolution/fps | `WalkerS2Config.camera_width/height/fps`; 현재 Isaac camera setup은 `(640,480)` literal 사용 |
| teleop speed/key mapping | `WalkerS2KeyboardTeleopConfig` |
| dataset path/id/video/episodes | `DatasetRecordConfig` 또는 `AutoCollectConfig` |
| checkpoint | CLI `--policy.path`; `PreTrainedConfig.pretrained_path` |
| device/AMP | concrete `PreTrainedConfig.device/use_amp` |
| policy hyperparameters | `src/lerobot/policies/<type>/configuration_*.py` |
| training batch/steps/workers | `TrainPipelineConfig` |

## 11.3 Task 이름은 대소문자를 구분

`TASK_CONFIGS` key는 정확히 `Part_Sorting`, `Conveyor_Sorting`, `Foam_Inlaying`, `Packing_Box`다. `load_from_yaml()`은 일치하지 않는 문자열을 조용히 `Foam_Inlaying`으로 fallback한다. 따라서 script docstring의 소문자 `packing_box` 예를 그대로 쓰면 Packing Box가 아니라 Foam Inlaying 설정이 선택된다.

## 11.4 주요 YAML 내용

- 공통: `root_path`, `scene_usd`, `task_number`, `table`, `robot`, `grasp`
- Task 1: part asset pools/count/scatter와 target box
- Task 2: conveyor USD/position/surface speed, A/B parts, two bins, 다수 conveyor stage threshold
- Task 3: two boxes, foam, part fixed spawn/randomization
- Task 4: foam 포함 box와 replay 성격의 auto collect

# 12. Important Classes

| Class | 파일 | 역할 | 생성 위치 | 주요 메서드 | 연결된 클래스 |
|---|---|---|---|---|---|
| `Robot` | `src/lerobot/robots/robot.py` | LeRobot robot ABC | 상속 전용 | `connect`, `get_observation`, `send_action`, `disconnect` | `RobotConfig` |
| `WalkerS2Config` | `robots/walker_s2_sim/walkers2simConfig.py` | Walker/Isaac/task/camera/joint config | Draccus choice registry | `load_from_yaml`, `__post_init__` | `WalkerS2sim` |
| `WalkerS2sim` | `robots/walker_s2_sim/walkers2sim.py` | LeRobot ↔ Isaac top-level facade | `make_robot_from_config` | `connect`, `get_observation`, `send_action`, `reset`, `step`, `disconnect` | `SceneBuilder`, `IsaacSimRobotInterface` |
| `IsaacSimRobotInterface` | `robots/walker_s2_sim/isaac_sim_robot_interface.py` | Articulation/camera/IK/gripper adapter | `WalkerS2sim.connect` | `initialize`, `get_joint_states`, `control_dual_arm_ik`, `set_*`, `get_camera_rgbd`, `reset` | Isaac `Articulation`, `DualArmIK` |
| `JointInterpolator` | 같은 파일 | joint-space LERP | interface constructor | `set_target`, `step`, `reset` | auto collectors, home motion |
| `CartesianTrajectoryPlanner` | 같은 파일 | Cartesian position LERP + rotation Slerp | interface/collector | `set_target`, `step` | auto collectors |
| `SceneBuilder` | `Ubtech_sim/source/SceneBuilder.py` | scene 생성/reset/object pose I/O | `WalkerS2sim.connect` | `build_all`, `build_robot`, `reset`, `get/set_object_poses_flat` | Replicator, USD, `CoordinateTransform` |
| `DualArmIK` | `Ubtech_sim/source/DualArmIK.py` | Pinocchio 양팔 IK | `IsaacSimRobotInterface.initialize_ik` | `sync_joint_positions`, `solve_dual_arm`, `get_both_ee_poses` | Pinocchio model |
| `CoordinateTransform` | `Ubtech_sim/source/coordinate_utils.py` | world ↔ robot frame 변환 | `SceneBuilder.init_coordinate_transform` | `from_torso_link`, `world_to_robot`, `robot_to_world` | `DualArmIK`, USD stage |
| `DataLogger` | `Ubtech_sim/source/DataLogger.py` | pose CSV/camera HDF5 | Walker connect(비활성), standalone main(활성) | `log_poses`, `log_camera_rgb`, `close` | `SceneBuilder` |
| `WalkerS2KeyboardTeleopConfig` | `teleoperators/walker_s2_keyboard/teleop_config.py` | key/action 설정 | Draccus | dataclass fields | `WalkerS2KeyboardTeleop` |
| `WalkerS2KeyboardTeleop` | `teleoperators/walker_s2_keyboard/teleop.py` | key state → Cartesian delta | teleoperator factory | `connect`, `get_action`, `get_action_numpy`, `reset` | `EvdevKeyboardListener`, `WalkerS2sim` |
| `EvdevKeyboardListener` | 같은 파일 | `/dev/input` event thread | teleop connect | `start`, `_run`, `stop` | `WalkerS2KeyboardTeleop` |
| `HeadStereoVisualizer` | `robots/walker_s2_sim/head_stereo_visualizer.py` | 4-camera OpenCV viewer | Walker constructor | `update_cameras`, `start`, `stop` | render callback |
| `LeRobotDataset` | `datasets/lerobot_dataset.py` | V3 dataset storage/metadata | record/auto collect/replay/train | `create`, `add_frame`, `save_episode`, `finalize` | `AsyncImageWriter`, `VideoEncodingManager` |
| `AsyncImageWriter` | `datasets/image_writer.py` | non-blocking image disk I/O | dataset | `save_image`, `wait_until_done`, `stop` | process/thread queues |
| `PreTrainedConfig` | `configs/policies.py` | policy choice/device/features/checkpoint config | Draccus/checkpoint | `from_pretrained`, feature accessors | concrete policy config |
| `PreTrainedPolicy` | `policies/pretrained.py` | policy 공통 model 계약 | policy factory | `forward`, `select_action`, `reset`, save/load | processors |
| `AutoCollectBase` | `auto_collect/auto_collect_base.py` | 자동 수집 template/lifecycle | task collector subclass | `run`, `_build_dataset`, interpolation helpers | Walker, dataset |
| `TaskPartSorting` | `auto_collect/task_part_sorting.py` | Task 1 sequence | collector registry | `compute_grasp_poses`, `_execute_sequence` | `AutoCollectBase` |
| `TaskConveyorSorting` | `auto_collect/task_conveyor_sorting.py` | Task 2 moving-part sequence | registry | `_execute_sequence`, stage helpers | `AutoCollectBase` |
| `TaskFoamInlaying` | `auto_collect/task_foam_inlaying.py` | Task 3 dual/sequential sequence | registry | `_execute_dual_sequence`, `_execute_sequential_sequence` | `AutoCollectBase` |
| `TaskPackingBox` | `auto_collect/task_packing_box.py` | Task 4 replay collector | registry | `run`, `_map_action_to_20d` | source/output `LeRobotDataset` |

# 13. Important Functions

| Function | 파일 | 역할 | 호출자 | 내부 주요 호출 |
|---|---|---|---|---|
| `parser.wrap()` | `configs/parser.py` | CLI → typed config decorator | 모든 주요 script | `draccus.parse`, optional config/checkpoint/plugin load |
| `make_robot_from_config()` | `robots/utils.py` | robot factory | teleop/record/replay/auto collect | `WalkerS2sim(config)` |
| `make_teleoperator_from_config()` | `teleoperators/utils.py` | teleop factory | teleop/record | `WalkerS2KeyboardTeleop(config)` |
| `teleoperate()` | `scripts/lerobot_teleoperate.py` | 객체 생성/연결/loop/cleanup | `main()` | factories, `teleop_loop` |
| `teleop_loop()` | 같은 파일 | 수동 control loop | `teleoperate` | observation, teleop action, `send_action` |
| `record()` | `scripts/lerobot_record.py` | dataset/policy/robot lifecycle | `main()` | factories, `LeRobotDataset.create`, `record_loop` |
| `record_loop()` | 같은 파일 | observation → teleop/policy → action → dataset | `record` | `predict_action`, `send_action`, `add_frame` |
| `replay()` | `scripts/lerobot_replay.py` | episode action replay | `main()` | dataset filter, env restore, `send_action` |
| `auto_collect_main()` | `scripts/auto_collect_main.py` | task collector dispatch | module entry | config YAML load, `make_collector`, `collector.run` |
| `AutoCollectBase.run()` | `auto_collect/auto_collect_base.py` | reset/retry/execute/save episode template | auto collect entry | `_execute_sequence`, dataset lifecycle |
| `WalkerS2sim.connect()` | `walker_s2_sim/walkers2sim.py` | simulation 전체 초기화 | CLI orchestrator/collector | SimulationApp, World, SceneBuilder, interface |
| `WalkerS2sim._robot_control_callback()` | 같은 파일 | physics-step controller | Isaac World | teleop/IK 또는 pending absolute action, articulation setters |
| `WalkerS2sim.get_observation()` | 같은 파일 | flat observation 생성 | record/teleop/replay/collector | joint/camera/object pose query |
| `WalkerS2sim.send_action()` | 같은 파일 | inference pending 또는 teleop state recording | control loops | pending write, `step` |
| `WalkerS2sim.reset()` | 같은 파일 | scene+robot+callback episode reset | record/auto collect | `SceneBuilder.reset`, interface reset |
| `SceneBuilder.build_all()` | `Ubtech_sim/source/SceneBuilder.py` | YAML에 존재하는 scene objects 생성 | Walker connect/standalone | table/conveyor/box/foam/parts builders |
| `SceneBuilder.get_object_poses_flat()` | 같은 파일 | environment state 생성 | Walker observation | task별 pose query |
| `IsaacSimRobotInterface.initialize()` | `isaac_sim_robot_interface.py` | articulation index/camera/IK 초기화 | Walker connect | Isaac Articulation, cameras, `initialize_ik` |
| `IsaacSimRobotInterface.control_dual_arm_ik()` | 같은 파일 | EE target → joint command | Walker callback/collector | `DualArmIK.solve_dual_arm`, `apply_action` |
| `build_dataset_frame()` | `datasets/utils.py` | flat named values → dataset tensors | record/collector/inference | feature metadata names lookup |
| `make_policy()` | `policies/factory.py` | metadata/config → model | train/record/eval/async | policy class select/load, feature setup |
| `make_pre_post_processors()` | 같은 파일 | policy-specific data boundary | train/record/eval | saved pipeline 또는 policy processor factory |
| `predict_action()` | `utils/control_utils.py` | single-step inference | `record_loop` | Walker prepare, preprocessor, `select_action`, postprocessor |
| `make_robot_action()` | `policies/utils.py` | output tensor → named action dict | `record_loop` | dataset `action.names` mapping |
| `train()` | `scripts/lerobot_train.py` | offline training orchestration | `main()` | dataset/policy/optimizer factories, `update_policy` |
| `update_policy()` | 같은 파일 | forward/backward/optimizer 한 step | `train` | `policy.forward`, backward, grad clip, optimizer/scheduler |

# 14. Sequence Diagram

대표 시나리오는 Walker checkpoint inference와 결과 dataset 기록이다.

```mermaid
sequenceDiagram
    actor User
    participant CLI as lerobot-record
    participant Parser as parser.wrap / Draccus
    participant Robot as WalkerS2sim
    participant Scene as SceneBuilder
    participant Isaac as Isaac World/Articulation
    participant Dataset as LeRobotDataset
    participant Policy as PreTrainedPolicy + processors

    User->>CLI: --robot.type=walker_s2_sim --policy.path=... --task=...
    CLI->>Parser: parse RecordConfig
    Parser-->>CLI: WalkerS2Config + policy config + dataset config
    CLI->>Robot: make_robot_from_config()
    CLI->>Dataset: create schema from robot features
    CLI->>Policy: make_policy(metadata) + load processors
    CLI->>Robot: connect()
    Robot->>Scene: build_all() + build_robot()
    Robot->>Isaac: create World, interface, callbacks

    loop each control frame
        CLI->>Robot: get_observation()
        Robot->>Isaac: query joints and 4 cameras
        Robot->>Scene: get_object_poses_flat()
        Robot-->>CLI: flat RobotObservation
        CLI->>Policy: prepare + preprocess + select_action + postprocess
        Policy-->>CLI: Tensor[1,20]
        CLI->>Robot: send_action(named 20D)
        Robot->>Isaac: World.step(render=true)
        Isaac->>Robot: physics callback consumes pending action
        Robot->>Isaac: ArticulationActions positions/efforts
        CLI->>Dataset: add_frame(observation, action, task)
    end

    CLI->>Dataset: save_episode() / finalize()
    CLI->>Robot: disconnect()
    Robot->>Isaac: remove callbacks, stop World, close SimulationApp
```

# 15. Code Reading Guide

처음 보는 개발자는 다음 순서가 효율적이다.

1. `README.md`
   - 제품 범위와 공식 workflow를 먼저 잡는다. 단, 실행 상세는 코드와 재대조한다.
2. `pyproject.toml`의 `[project.scripts]`, `Dockerfile`, `run.sh`
   - 어떤 runtime에서 어떤 CLI가 노출되는지 이해한다.
3. `src/lerobot/scripts/lerobot_record.py :: RecordConfig, record(), record_loop()`
   - robot, teleop, policy, dataset이 한데 만나는 대표 orchestration이다.
4. `src/lerobot/scripts/lerobot_teleoperate.py`와 `lerobot_replay.py`
   - teleop callback mode와 absolute action mode의 차이를 비교한다.
5. `src/lerobot/robots/utils.py`와 `src/lerobot/teleoperators/utils.py`
   - config type이 실제 class로 바뀌는 지점을 확인한다.
6. `src/lerobot/robots/walker_s2_sim/walkers2simConfig.py`
   - joint/camera/task/frequency 기본값과 YAML 선택 규칙을 읽는다.
7. `src/lerobot/robots/walker_s2_sim/walkers2sim.py`
   - `connect` → callback → observation/action → reset → disconnect 순으로 읽는다.
8. `src/lerobot/robots/walker_s2_sim/isaac_sim_robot_interface.py`
   - articulation index, camera, IK, gripper command가 실제 Isaac API로 내려가는 경계를 본다.
9. `Ubtech_sim/config/<관심 Task>.yaml`
   - 선택한 task의 실제 asset/object/count/pose를 확인한다.
10. `Ubtech_sim/source/SceneBuilder.py`
    - 먼저 `build_all`, `build_robot`, `get/set_object_poses_flat`, `reset`을 읽고 task별 builder로 확장한다.
11. `src/lerobot/teleoperators/walker_s2_keyboard/teleop_config.py`, `teleop.py`
    - 14D Cartesian delta가 callback으로 전달되는 방법을 이해한다.
12. `Ubtech_sim/source/DualArmIK.py`, `coordinate_utils.py`
    - teleop delta → IK joint target 변환을 추적한다.
13. `src/lerobot/datasets/pipeline_features.py`, `datasets/utils.py`, `datasets/lerobot_dataset.py`
    - flat robot dictionary가 V3 dataset schema/episode로 바뀌는 과정을 본다.
14. `src/lerobot/policies/factory.py`, `utils/control_utils.py`, `policies/utils.py`
    - dataset feature → policy input → named robot action 경계를 읽는다.
15. `src/lerobot/scripts/lerobot_train.py`, `configs/train.py`, 관심 policy의 `configuration/modeling/processor` 파일
    - generic training loop에서 선택한 policy 구현으로 들어간다.
16. `src/lerobot/auto_collect/auto_collect_base.py` 후 관심 `task_*.py`
    - 공통 episode lifecycle을 먼저 이해한 뒤 task stage를 읽는다.
17. 마지막으로 `async_inference/`와 `rl/`
    - 현재 Walker 기본 경로와 분리된 선택 기능이므로 핵심 구조를 이해한 뒤 읽는다.

# 16. Things That Need Further Investigation

## 16.1 코드로 확인된 불일치/제약

1. **독립 simulation entry가 현재 그대로는 실행되지 않는다.**
   - `Ubtech_sim/main.py`는 `config/task1.yaml`을 열지만 실제 파일명은 `Part_Sorting.yaml`이다.
   - `SceneBuilder(cfg, data_logger=data_logger, world=world)`를 호출하지만 현재 constructor는 `SceneBuilder(cfg, data_logger)` 두 인자만 받는다.
   - README도 `task1.yaml`~`task4.yaml`이라고 적어 현재 파일명과 다르다.

2. **기본 task 의미가 충돌한다.**
   - `WalkerS2Config.task_name` 기본값은 `Foam_Inlaying`이다.
   - `WalkerS2Config.task_cfg_path` 기본값은 `Packing_Box.yaml`이다.
   - `WalkerS2sim.__init__()`은 `task_cfg_path`를 즉시 로드하므로 `--task`가 없는 실행은 이름과 실제 config가 다를 수 있다.

3. **task 이름 fallback이 조용하다.**
   - 잘못된 대소문자/이름은 error가 아니라 `Foam_Inlaying`으로 바뀐다.

4. **`lerobot_teleoperate --display_data=true` Walker 경로에 오류 가능성이 높다.**
   - Walker 분기에서 `robot_action_to_send=None`으로 만든 뒤 display block에서 `.items()`와 `len()`을 호출한다. display를 켜면 `NoneType` 오류가 예상된다.

5. **generic record loop가 Walker private field를 무조건 접근한다.**
   - `record_loop()` 시작 시 `robot._robot_interface._smooth_alpha = 0.98`을 robot type check 없이 실행한다. 따라서 이 fork의 `lerobot-record`는 다른 LeRobot robot에서도 해당 private field가 없으면 실패할 수 있다.

6. **Task 4 environment state 정의가 서로 다르다.**
   - `WalkerS2sim.env_state_dim`은 Task 4를 0으로 반환한다.
   - `SceneBuilder.get_object_poses_flat()`의 Task 4 분기는 box pose 7D를 반환한다.
   - Walker observation/dataset에는 Task 4 box pose가 포함되지 않는 것이 현재 실효 동작이다.

7. **ROS2 teleoperation은 선언만 있고 주 경로에 연결되지 않았다.**
   - config와 `connect_ros2_teleop_if_enabled()`는 존재하지만 `WalkerS2sim`에서 import/생성/소비하지 않는다.

8. **Visualizer cleanup이 명시적이지 않다.**
   - `HeadStereoVisualizer.stop()`은 구현되어 있지만 `WalkerS2sim.disconnect()`가 호출하지 않는다. thread가 daemon이므로 process 종료 시 사라지지만 반복 connect/disconnect의 정확한 동작은 확인이 필요하다.

9. **camera config와 실제 Isaac camera 생성이 완전히 연결되지 않았다.**
   - `WalkerS2Config`에 camera width/height/fps 및 OpenCV camera config가 있지만 `_setup_cameras()`는 resolution `(640,480)`을 literal로 사용하며 camera fps를 전달하지 않는다.

10. **state 20D slicing의 fresh training 경로를 검증해야 한다.**
    - Task 1~3 dataset state는 20D보다 크다.
    - `make_policy()`는 metadata feature shape를 20D로 줄이고 train은 stats도 20D로 자른다.
    - 명시적 `StateSlicerProcessorStep` 삽입은 현재 `cfg.policy.pretrained_path is not None`인 train 분기에만 있다. scratch training에서 실제 batch가 policy에 들어가기 전 20D로 잘리는지는 선택 policy processor별 확인/실행 검증이 필요하다.

11. **`lerobot-eval`은 Walker 평가가 아니다.**
    - `make_env(EnvConfig)` 기반 Gym rollout이며 `WalkerS2sim`을 생성하지 않는다. Walker 평가 지표/성공 판정은 별도 runtime이 필요하다.

12. **auto collect 기본 경로에 machine-specific source path가 있다.**
    - `AutoCollectConfig.source_root`와 Task 4 fallback이 `/data/SJJ/UBT/...` 절대 경로다. 다른 환경에서는 반드시 override해야 한다.

## 16.2 높은 가능성

- Isaac `World.step()`가 physics callback과 render callback을 해당 simulation tick에 동기적으로 dispatch하지만 정확한 thread/order는 Isaac Sim 외부 코드 확인이 필요하다.
- README의 “LeRobotDataset V3.0” 표현과 저장소의 current dataset 구현은 V3 계열 metadata/chunking을 의도하지만, 생성 결과의 정확한 on-disk version은 실제 한 episode 기록 후 `meta/info.json`으로 검증하는 것이 안전하다.
- Dockerfile과 `pyproject.toml`의 버전 constraint가 여러 곳에서 다르므로 실제 컨테이너의 최종 `pip freeze`가 선언보다 권위 있는 runtime dependency 목록이다.

## 16.3 추가 확인이 필요한 외부/실행 사항

1. 모든 USD/LFS asset이 완전하게 내려받아졌는지와 각 prim path가 Isaac Sim 5.1에서 실제 일치하는지
2. 네 task 각각의 `connect → reset → one episode → replay` smoke test
3. 각 advertised policy(ACT/Diffusion/PI0/PI05/SmolVLA)의 Walker dataset 학습/추론 성공 matrix
4. action의 gripper 부호와 finger effort가 task별 asset drive 설정에서 의도대로 동작하는지
5. controller target rate(teleop 60Hz/record 30Hz)와 physics 200Hz/render 20Hz 조합의 실측 안정성
6. dataset action/state names와 기존 공개 checkpoint schema의 정확한 호환성
7. 자동 수집의 task별 success criteria가 대회 scoring 정의와 일치하는지

---

## Appendix A. 주요 외부 라이브러리

| 분류 | 라이브러리 | 프로젝트 역할 |
|---|---|---|
| Robot ML framework | LeRobot fork | robot/teleop/policy/dataset/config/train 공통 구조 |
| Tensor/model | PyTorch, torchvision | policy tensor/model/training, observation/action |
| Distributed training | Hugging Face Accelerate | device/DDP/mixed precision/backward orchestration |
| Model/data hub | huggingface-hub, datasets | checkpoint/dataset metadata와 Hub push/pull |
| Simulator | NVIDIA Isaac Sim 5.1, Omni/Kit/Replicator/USD/PhysX | scene, physics, articulation, cameras, asset randomization |
| Kinematics | Pinocchio (`pin`), SciPy Rotation/Slerp | 양팔 IK와 Cartesian orientation trajectory |
| Config | Draccus, PyYAML | typed CLI choice config와 task YAML |
| Vision/UI | OpenCV, Rerun | 4-camera local view와 optional telemetry visualization |
| Dataset media | PIL, imageio/ffmpeg, PyAV, torchcodec | frame/image/video 저장과 decoding/encoding |
| Input | evdev, pynput | Docker/desktop keyboard teleoperation |
| Communication | gRPC/protobuf, ZMQ | 선택적 async inference/RL/remote camera 기능 |
| RL environment | Gymnasium, LIBERO, MetaWorld | generic LeRobot evaluation/RL; Walker 기본 sim과 별도 |
| Experiment logging | Weights & Biases | training/evaluation metrics |

## Appendix B. 분석 범위 경계

이번 문서는 요청한 1차 단계인 전체 구조, 실행 흐름, 핵심 컴포넌트 관계에 집중한다. `SceneBuilder`의 task별 세부 randomization 수학, `DualArmIK`의 DLS 반복식, 각 policy network layer, LeRobotDataset의 모든 on-disk method는 다음 심층 분석 단계의 대상이다.
