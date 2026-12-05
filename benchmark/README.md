# 무인자전거 시뮬레이션 벤치마크

| 평가 대상 | 확인할 수 있는 결과 |
|---|---|
| [경로 판단 모델](planner-only/README.md) | SDD·CTV에서 생성한 경로 후보의 위치 오차와 보행자 여유 거리 |
| [주행 제어 모델](bicycle-path/README.md) | MuJoCo 직선·복합 경로의 속도별 완주, 넘어짐, 횡오차 |
| [두 모델을 연결한 무인자전거](pedestrian-yield/README.md) | 캠퍼스 장면별 도착, 넘어짐, 보행자 근접 여부와 선택기 변경 실험 |

[447쌍의 CPU 평가 결과](pedestrian-yield/extended-radius/full/README.md)에는 동일한 캠퍼스 장면에서 두 선택기를 실행한 기록이 있다. 기준 자전거 장면 실행법과 평가별 입력 요건은 [저장소 안내](../README.md)에 있다.
