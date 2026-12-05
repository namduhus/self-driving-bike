"""Synthetic normalized observation for testing the recurrent controller interface."""
from pathlib import Path
import torch
from bicycle_il.rl.policy import StudentPolicy

if __name__ == "__main__":
    model = StudentPolicy.from_checkpoint(Path("models/self-driving-bike-gru-controller/student_policy.pt"))
    model.reset()
    observation = torch.zeros(1, model.obs_dim)
    action = model(observation)
    assert action.shape == (1, 2) and torch.isfinite(action).all()
    print("Observation:", observation.shape, "Action:", action.tolist())
