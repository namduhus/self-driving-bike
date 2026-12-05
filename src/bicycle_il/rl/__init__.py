"""RL 과제 정의 (엔진과 무관한 torch 함수). Isaac Lab 환경과 Mac의 MuJoCo 확인 스크립트가 함께 쓴다."""

from bicycle_il.rl.balance_task import ACTION_DIM, OBS_DIM, BalanceTask

__all__ = ["ACTION_DIM", "OBS_DIM", "BalanceTask"]
