"""Synthetic straight-ahead input. Run with bicycle-il installed."""
import numpy as np
from bicycle_il.planner.load import load_planner

if __name__ == "__main__":
    planner = load_planner("configs/planner.yaml", device="cpu")
    window = {
        "past": np.zeros((1, 8, 2), dtype=np.float32),
        "goal": np.array([[12., 0.]], dtype=np.float32),
        "ego_state": np.array([[3., 0., 0.]], dtype=np.float32),
        "nb_past": np.zeros((1, 8, 8, 2), dtype=np.float32),
        "nb_past_valid": np.zeros((1, 8, 8), dtype=bool),
        "nb_mask": np.zeros((1, 8), dtype=bool),
        "nb_class": np.zeros((1, 8), dtype=np.int64),
        "map": np.ones((1, 96, 96), dtype=np.float32),
    }
    window["past"][0, :, 0] = 0.75 * np.arange(-7, 1)
    representative, candidates = planner.plan(window, seed=0)
    assert candidates.shape == (1, 20, 20, 2) and np.isfinite(candidates).all()
    print("Candidate trajectories:", candidates.shape, "Representative:", representative.shape)
