# 무인자전거 경로 판단과 주행 제어

[English README](README.md)

조건부 플로우 매칭 모델이 앞으로 5초 동안 달릴 경로 후보 20개를 제안하면 순환 신경망 제어기가 선택된 경로를 따라 50 Hz로 조향과 속도를 제어합니다. 두 모델 모두 CPU에서 실행할 수 있습니다. [경로 판단 모델](https://huggingface.co/namduhus/self-driving-bike-flow-planner) · [주행 제어 모델](https://huggingface.co/namduhus/self-driving-bike-gru-controller)

## 두 모델의 학습 방식

**경로 판단 모델(Flow Planner)**은 Stanford Drone Dataset의 자전거 주행 기록으로 오프라인 행동 복제를 학습합니다. 각 시범에서 입력은 주변 지도, 최근 움직임, 주변 객체와 목표 지점이고, 모방 대상은 탑승자가 이후 5초 동안 실제로 달린 경로입니다. 조건부 플로우 매칭 학습에서는 가우시안 잡음과 정규화한 경로 사이를 무작위로 뽑은 흐름 시간에 따라 선형 보간합니다. 모델이 예측한 흐름 속도와 목표값(경로에서 잡음을 뺀 값) 사이의 평균제곱오차를 최소화합니다. 추론할 때는 같은 장면에서 잡음 표본 20개를 뽑아 각각 오일러 방법으로 10단계 적분해 후보 경로 20개를 생성합니다.

**주행 제어 모델(GRU)**은 Isaac Sim에서 PPO(Proximal Policy Optimization)로 학습한 교사 정책을 DAgger 방식으로 증류한 학생 정책입니다. 학습 중에는 학생이 자전거를 직접 제어하고, 교사는 학생이 방문한 각 상태에서 시뮬레이터 정보로 목표 조향·속도 명령을 계산합니다. 매 반복마다 방금 수집한 주행 데이터로 학생의 명령과 교사의 목표 명령 사이의 평균제곱오차를 줄입니다.

## 캠퍼스 주행 평가

MuJoCo 폐루프 시뮬레이션에서 자전거가 **447회 중 446회 목적지에 도착했습니다(99.8%).** 나머지 1회는 시간 초과로 끝났고 **넘어짐은 0회**였습니다. 자전거 중심이 목적지 반경 2 m에 들어오면 도착으로 판정했습니다. 보행자는 기록된 궤적을 따라 움직였습니다. 경로 판단 모델에는 시뮬레이터가 알고 있는 주변 객체의 위치를 입력했습니다.

| 목적지 도착 | 주행 중 넘어짐 |
|---|---|
| ![446 / 447 (99.8%)](media/campus-arrival-rate.png) | ![0 / 447](media/campus-fall-count.png) |

기본 경로 선택기로 주행했을 때 자전거와 보행자의 중심 간 거리가 한 번이라도 0.6 m 미만으로 좁혀진 경우는 **447회 중 130회(29.1%)**였습니다. 장면별 로그에는 두 선택기의 결과가 함께 들어 있으므로 `mode == "baseline"`인 행을 집계하면 위 수치를 확인할 수 있습니다. [장면별 로그](benchmark/pedestrian-yield/extended-radius/full/episodes.json) · [전체 짝비교](benchmark/pedestrian-yield/extended-radius/full/README.md)

## 발표 영상

| 캠퍼스 평가 주행 궤적 비교 | 1인칭 전방 LiDAR | 서울 한강 항공 시점 |
|---|---|---|
| [![캠퍼스 평가 주행 궤적 비교](media/campus-trajectories.jpg)](media/campus-trajectories.mp4) | [![1인칭 전방 LiDAR](media/first-person-lidar.jpg)](media/first-person-lidar.mp4) | [![서울 한강 항공 시점](media/seoul-aerial.jpg)](media/seoul-aerial.mp4) |
| [MP4](https://raw.githubusercontent.com/namduhus/self-driving-bike/main/media/campus-trajectories.mp4) | [MP4](https://raw.githubusercontent.com/namduhus/self-driving-bike/main/media/first-person-lidar.mp4) | [MP4](https://raw.githubusercontent.com/namduhus/self-driving-bike/main/media/seoul-aerial.mp4) |

- **캠퍼스 주행 궤적.** 스탠퍼드 캠퍼스 항공사진 위에 Isaac Sim에서 재현한 세 장면의 주행 궤적을 겹쳐 그렸습니다. 점선은 A* 전역 경로, 파란 파선은 자전거 탑승자의 주행 기록, 주황색 실선은 학생 모델의 주행 경로입니다. 원은 출발점, 별은 목적지입니다.
- **1인칭 LiDAR.** 여의도 장면에서 전방 180° LiDAR가 감지한 보행자를 파란 상자로 표시하고 자전거에서 보행자까지의 거리를 함께 보여줍니다. 흰 점은 후보 경로, 노란 점은 A* 전역 경로, 청록색 점은 선택한 경로입니다.
- **서울 한강 항공 시점.** 여의도·반포의 3D 주행을 나란히 보여줍니다. 자전거, LiDAR 시야와 주변 보행자를 표시했습니다.

## CPU에서 실행하기

Python 3.12와 uv를 사용합니다. 새 작업 폴더에서 다음 명령을 실행합니다.

```bash
git clone https://github.com/namduhus/self-driving-bike.git
cd self-driving-bike
uv sync --locked --python 3.12
```

Hugging Face에서 공개 모델 두 개를 받은 뒤 예제 입력으로 추론합니다.

```bash
uvx --from huggingface_hub hf download namduhus/self-driving-bike-flow-planner --revision 8a73fec36ab2aa77a74b79fd28c5b4aa4d0e46e7 --local-dir models/self-driving-bike-flow-planner
uvx --from huggingface_hub hf download namduhus/self-driving-bike-gru-controller --revision 832290ad485fb94aa1ef12911841b6cc7e4c3518 --local-dir models/self-driving-bike-gru-controller
uv run python scripts/infer_planner.py
uv run python scripts/infer_controller.py
```

경로 판단 모델의 출력 크기는 `(1, 20, 20, 2)`입니다. 각 축은 차례로 배치, 경로 후보, 경유점, 좌표를 뜻합니다. 제어 모델은 33차원 관측값을 받아 조향과 속도 명령을 출력합니다. 기준 자전거를 1초 동안 구동하는 아래 예제는 가중치와 외부 데이터 없이 실행할 수 있습니다.

```bash
uv run python - <<'PYTHON'
import mujoco

model = mujoco.MjModel.from_xml_path("assets/bicycles/benchmark_scene.xml")
state = mujoco.MjData(model)
state.actuator("rear_drive").ctrl[0] = 5.0
mujoco.mj_step(model, state, nstep=1000)
print(f"{state.time:.2f} s, {state.qpos[0]:.3f} m")
PYTHON
```

기준 자전거의 전진 거리는 약 1.38 m입니다. 캠퍼스 주행 평가에는 장비를 장착한 전기자전거 모델을 썼습니다. 차체 동역학은 부품의 질량·형상과 장착 위치를 바탕으로 추정했습니다. [기준 장면](assets/bicycles/benchmark_scene.xml) · [기본 차체](configs/bicycle/base_bicycle.yaml) · [장비 장착 차체](configs/bicycle/equipped_bicycle.yaml)

캠퍼스 평가를 다시 실행하려면 SDD 영상별 `annotations.txt`와 `reference.jpg`, 거리 축척 파일 `estimated_scales.yaml`을 SDD 설정의 경로에 둡니다. 경로 후보 평가, 제어기 단독 평가와 두 모델을 연결한 통합 평가의 코드·결과를 제공합니다. [SDD 설정](configs/sdd.yaml) · [시뮬레이션 설정](configs/mujoco.yaml) · [벤치마크](benchmark/README.md)

## 라이선스와 자료 출처

프로젝트 자체 코드, 실행 설정과 차체 정의(YAML·MJCF)에는 MIT, 경로 판단 가중치와 정규화 통계에는 CC BY-NC-SA 3.0, 제어 가중치에는 CC BY-NC 4.0을 적용합니다. [코드 라이선스](LICENSE) · [경로 판단 모델 카드](https://huggingface.co/namduhus/self-driving-bike-flow-planner) · [제어 모델 카드](https://huggingface.co/namduhus/self-driving-bike-gru-controller)

- **Stanford Drone Dataset.** A. Robicquet, A. Sadeghian, A. Alahi, S. Savarese의 ECCV 2016 자료입니다. 캠퍼스 영상과 미리보기에는 SDD 항공사진 위에 자전거 탑승자의 주행 기록과 시뮬레이션 경로를 덧그렸습니다. 이 자료는 CC BY-NC-SA 3.0으로 공유합니다. [SDD와 논문](https://cvgl.stanford.edu/projects/uav_data/) · [이용 조건](https://creativecommons.org/licenses/by-nc-sa/3.0/)
- **서울 영상과 미리보기.** 국토교통부 브이월드의 항공사진·건물과 © OpenStreetMap contributors의 도로 형상을 활용해 시뮬레이션 장면을 구성했습니다. [브이월드](https://www.vworld.kr/) · [OpenStreetMap 저작자 및 이용 조건](https://www.openstreetmap.org/copyright)
- **Cyclist Top-View Dataset v2.** A. Mukbil, Y. Yousif, S. Hossain, J. P. Müller의 ITSC 2023 자료입니다. 외부 평가에서 CTV의 자전거·보행자 궤적과 모델 후보를 겹쳐 그렸습니다. CTV 자료에는 CC BY 4.0을 적용합니다. [비교 그림](benchmark/planner-only/ctv/avoidance-audit/trajectories.pdf) · [CTV 배포처](https://www.ifi-mec.tu-clausthal.de/research/current-research-projects/ctv-dataset) · [이용 조건](https://creativecommons.org/licenses/by/4.0/)
