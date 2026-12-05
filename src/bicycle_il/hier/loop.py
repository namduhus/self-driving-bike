"""닫힌 루프 에피소드 하나: 전역 경로 → 경로 판단 4 Hz → 주행 제어 50 Hz (MuJoCo 자전거, SDD 재생 장면). Mac, CPU.

순서 (bicycle_il.rl.mujoco_rollout.path_rollout과 같은 정책 step 순서에 재계획을 끼움)
    재계획 시각(4 Hz 격자 m = m0 + j)이면: 자전거 중심을 이력에 기록 → 전역 경로 투영 → 모드(주행/정지) →
        주행·경로 판단: window(자기 과거 2 s, 재생 이웃, 5–10 s 앞 목표점[, 지도 조각]) → 표본 → 대표 경로 → 월드 점, v_max 목표
        주행·A*만: 전역 경로 앞 lookahead_m, v_max 목표 = 고정 속도 (합류 거리 = max(…, astar_merge_time_s × v): 출발점이
            자기 track만 지나간 곳이면 전역 경로가 옆 칸에서 시작하므로 멀리서 합류)
        정지: 지금 위치에서 주인 위치로 곧장 (지나온 궤적에 이어 붙인 spline), v_max 목표 = stop_speed (보조 바퀴를 내릴 속도).
            전역 경로로 되돌아가지 않는다 (경로 판단을 따라 옆에 있던 자전거가 느린 속도로 급히 합류하면 넘어짐)
        → [지나온 궤적 trail_back_m] + [뒷바퀴 접지점] + 합류 거리 밖의 점들로 π_low 경로 (spline, ds, 직선 연장)
    정책 step: v_max = 감소 속도 제한(v_max 목표) → 관측(경로 좌표로 옮긴 자세) → 행동 → 구동 한계 → 물리 → 측정 → 종료·충돌·지도 판정
자세: 뒷바퀴 접지점 = π_low가 경로를 따르는 점. 자전거 중심 = 접지점 + 휠베이스/2 × 진행 방향 = 경로 판단 입력·충돌·지도 판정의 점
    (사람 track 위치 = 상자 중심과 맞춤). MuJoCo 좌표 → 장면 좌표는 출발 때 정한 고정 회전·이동.
판정: 넘어짐·핸들·경로 이탈(π_low 과제 종료 조건), 도착(중심이 주인 arrive_m 안), 시간 초과,
    충돌(중심과 다른 agent 중심 거리 < collision_m, 판정만 하고 계속), 지도 밖(중심이 주행 불가 칸, 시간 비율).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from bicycle_il.data.maps import crop_ego
from bicycle_il.hier.interface import (SlewLimiter, choose_sample, choose_sample_cost, clearance, ego_to_world, lean_rate_deg_s,
                                       near_speed, predict_cv, to_paths, trail_points, world_to_frame, yielding_paths)
from bicycle_il.planner.evaluate import off_map_fraction
from bicycle_il.hier.scene import agents_at, outer_pedestrian_history, planner_window


@dataclass(frozen=True)
class LoopConfig:
    hz: float = 4.0  # 재계획 주기 (경로 판단 waypoint 간격과 같음)
    goal_time_s: float = 7.5  # 중간 목표점 = 지금 속도 × goal_time_s 앞 (학습 goal 5–10 s의 가운데)
    goal_min_m: float = 8.0
    goal_max_m: float = 45.0
    near_speed_s: float = 1.5  # v_max 목표 = 계획 경로 처음 이 시간의 평균 속도
    v_min: float = 1.5  # π_low 학습 범위
    v_cap: float = 7.0
    down_slew_m_s2: float | None = 1.5  # 5-1 결정
    path_ds: float = 0.1
    path_extend_m: float = 12.0  # π_low waypoint 10 m 미리보기보다 길게
    min_first_m: float = 1.0  # 합류 거리 = max(min_first_m, merge_time_s × v). 접지점에서 이보다 가깝거나 뒤의 계획 점은 버림
    merge_time_s: float = 0.5
    trail_back_m: float = 1.5  # π_low 경로 앞에 붙이는 지나온 궤적 길이
    densest_k: int = 5
    max_lean_rate_deg_s: float | None = 45.0  # 대표 경로 거르기 (2차 필터: 이보다 빠르면 실패 20–54%)
    select: str = "densest"  # 대표 경로: densest | cost (5-2b: 지도 밖·이웃 등속 예측과의 거리로 거른 뒤 densest)
    safe_m: float = 1.0  # cost: 이웃 예측과 이보다 가까워지는 표본을 피함
    clear_horizon_s: float = 3.0  # cost: 거리를 보는 시간 (등속 예측을 믿을 만한 구간)
    max_off_map: float = 0.1  # cost: 표본 점 중 지도 밖 비율 상한
    astar_lookahead_m: float = 30.0
    astar_merge_time_s: float = 2.0
    stop_dist_m: float = 10.0  # 주인까지 남은 거리가 이보다 짧으면 정지 모드
    stop_speed: float = 1.5
    arrive_m: float = 2.0
    collision_m: float = 0.6  # 4b 평가와 같음 (중심 거리)
    timeout_factor: float = 2.0  # 사람 소요 시간 × factor + extra
    timeout_extra_s: float = 20.0
    yield_trigger_m: float = 0.0  # opt-in paired experiment; zero retains the original policy
    approach_detour: bool = False  # experiment: check the direct approach before sampling alternatives
    selector_ped_radius_m: float = 0.0  # extra pedestrian observations for normal driving selection only

    @classmethod
    def from_config(cls, d: dict) -> "LoopConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def track_xy(index, k: int, m: float) -> np.ndarray | None:
    """표본 k의 실수 격자 시각 m 위치 (선형 보간). 그 track이 없는 시각이면 None."""
    s = index.samples[k]
    if m < s.m[0] - 1e-9 or m > s.m[-1] + 1e-9:
        return None
    return np.array([np.interp(m, s.m, s.xy[:, 0]), np.interp(m, s.m, s.xy[:, 1])])


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class HierController:
    """판단 층 (물리 엔진과 무관): 재계획(4 Hz) → 경로 판단·A*·정지 모드 → B안 연결 (π_low 경로, v_max 감소 제한).

    MuJoCo 닫힌 루프(run_episode)와 Isaac 데모 환경이 같이 쓴다. 장면 좌표 (SDD 미터 또는 6단계 TM 국소 평면).
    쓰는 순서 (정책 step마다): due(t)이면 replan(...) → v_max(dt) → 물리 → push_trail(새 접지점)
    replan 뒤 paths (Paths, 경로 좌표), frame (3,) 경로 좌표 → 장면, idx (1,) long (지금 접지점의 경로 점 번호)
    """

    def __init__(self, ep, index, gm, route, spec, cfg: LoopConfig, mode: str, planner=None, crop_pts: np.ndarray | None = None,
                 crop_cfg: dict | None = None, astar_speed: float = 4.0, seed: int = 0, v0: float = 0.0, rear0: np.ndarray | None = None,
                 record: bool = False, z_policy=None):
        self.ep, self.index, self.gm, self.route, self.spec, self.cfg = ep, index, gm, route, spec, cfg
        self.mode, self.planner, self.crop_pts, self.crop_cfg = mode, planner, crop_pts, crop_cfg
        self.astar_speed, self.seed, self.record = astar_speed, seed, record
        self.hist_xy = {ep.m0 - spec.past + 1 + i: ep.human_past[i] for i in range(spec.past)}
        self.hist_psi = {}
        self.trail = [np.asarray(rear0, dtype=float).copy()] if rear0 is not None else []
        self.limiter = SlewLimiter(v0, cfg.down_slew_m_s2)
        self.v_target = v0
        self.paths = self.frame = None
        self.idx = torch.zeros(1, dtype=torch.long)
        self.j, self.s_route, self.stop_mode, self.t_stop_mode = 0, None, False, None
        self.plan_ms = []
        self.n_pick, self.n_nosafe, self.n_changed, self.dv_changed = 0, 0, 0, []
        self.plans = []
        self.z_policy = z_policy  # (c (1, cond_dim) 텐서, extras (2,)) → z (1, latent_dim) 텐서. 없으면 표본 20개 + 고르기
        self.last_path_ego = None  # 마지막으로 고른 계획 경로 (K, 2) ego frame
        self._win = self._crop = self._goal = None

    def due(self, t: float) -> bool:
        return t >= self.j / self.cfg.hz - 1e-9

    def push_trail(self, rear_w: np.ndarray) -> None:
        self.trail.append(np.asarray(rear_w, dtype=float).copy())

    def v_max(self, dt: float) -> float:
        return self.limiter.step(self.v_target, dt)

    def replan(self, t: float, rear_w: np.ndarray, psi_w: float, center: np.ndarray, v: float) -> None:
        """재계획 시각 t (격자 m = m0 + j)에서 경로 판단 → π_low 경로와 v_max 목표.

        = begin_replan (이력·모드·window) → 경로 판단 표본 → finish_replan (고르기·B안 연결).
        z_policy가 있으면 표본 20개 대신 정책이 고른 시작 잡음 하나로 경로 하나를 만든다 (6단계 잡음 공간 RL)."""
        win = self.begin_replan(t, rear_w, psi_w, center, v)
        S = None
        if win is not None:
            batch = {key: val[None] for key, val in win.items()}
            t0 = time.perf_counter()
            if self.z_policy is not None:
                c = self.planner.condition(batch)
                S = self.planner.decode(c, self.z_policy(c, self.policy_extras(v)))  # (1, K, 2)
            else:
                _, samples = self.planner.plan(batch, seed=self.seed * 1000 + self.j)
                S = samples[0]
            self.plan_ms.append((time.perf_counter() - t0) * 1000)
        self.finish_replan(S, t, rear_w, psi_w, center, v)

    def policy_extras(self, v: float) -> np.ndarray:
        """잡음 정책의 조건 벡터 밖 입력 (2,): 속도 / v_cap, 남은 전역 경로 / 50 m (자름)."""
        remain = self.route.length - (self.s_route or 0.0)
        return np.array([v / self.cfg.v_cap, min(remain, 50.0) / 50.0], dtype=np.float32)

    def begin_replan(self, t: float, rear_w: np.ndarray, psi_w: float, center: np.ndarray, v: float) -> dict | None:
        """재계획 앞부분: 이력 기록, 전역 경로 투영, 모드(정지·A*·경로 판단). 경로 판단이 필요하면 window (배치 축 없음)."""
        ep, cfg, spec, route, hz = self.ep, self.cfg, self.spec, self.route, self.cfg.hz
        j, planner = self.j, self.planner
        m = ep.m0 + j
        self.hist_xy[m], self.hist_psi[m] = center.copy(), psi_w
        self.s_route = route.project(center, self.s_route)
        remain = min(route.length - self.s_route, float(np.linalg.norm(center - ep.owner_xy)))
        if not self.stop_mode and remain <= cfg.stop_dist_m:
            self.stop_mode, self.t_stop_mode = True, t
        self._win = self._crop = self._goal = None
        if self.mode == "astar" or (self.stop_mode and not cfg.approach_detour):
            return None
        past = np.stack([self.hist_xy[m - spec.past + 1 + i] for i in range(spec.past)])
        kap = 0.0 if j == 0 else float(np.clip(_wrap(psi_w - self.hist_psi[m - 1]) * hz / max(v, 0.5), -1.0, 1.0))
        L = float(np.clip(v * cfg.goal_time_s, cfg.goal_min_m, cfg.goal_max_m))
        goal = ep.owner_xy if self.stop_mode else route.point_at(self.s_route + L)
        win = planner_window(self.index, ep.k_ego, m, past, center, psi_w, max(v, 0.0), kap, goal, spec)
        if self.stop_mode:
            steps = round(cfg.clear_horizon_s * hz)
            pred, ok = predict_cv(win["nb_past"], win["nb_past_valid"], win["nb_mask"], hz, steps)
            distance = np.linalg.norm(win["goal"])
            travel = self.approach_travel(v, steps)
            # Test only until the direct path first reaches the arrival radius.
            count = min(steps, 1 + np.searchsorted(travel, max(0., distance - cfg.arrive_m)))
            direct = np.minimum(travel, distance)[:, None] * win["goal"] / max(distance, 1e-8)
            direct_ped_gap = clearance(direct[None], pred, ok & (win["nb_class"] == 0), count)[0]
            if direct_ped_gap >= cfg.safe_m:
                return None
        crop = crop_ego(self.gm, center, psi_w, self.crop_pts) if (planner.use_map or cfg.select == "cost") else None
        if planner.use_map:
            win["map"] = crop
        self._win, self._crop, self._goal = win, crop, goal
        return win

    def approach_travel(self, v, steps):
        cfg = self.cfg
        time = (np.arange(steps) + 0.5) / cfg.hz
        speed = max(v, self.limiter.value)
        if cfg.down_slew_m_s2 is not None:
            speed = speed - cfg.down_slew_m_s2 * time
        else:
            speed = np.full(steps, cfg.stop_speed)
        return np.cumsum(np.maximum(cfg.stop_speed, speed) / cfg.hz)

    def choose_approach(self, samples, v, diagnostics=None):
        """Score spatial alternatives at the speed cap actually commanded during approach."""
        cfg, win = self.cfg, self._win
        steps = round(cfg.clear_horizon_s * cfg.hz)
        pred, ok = predict_cv(win["nb_past"], win["nb_past_valid"], win["nb_mask"], cfg.hz, steps)
        travel = self.approach_travel(v, samples.shape[1])
        timed = np.empty_like(samples)
        long_enough = np.zeros(len(samples), dtype=bool)
        for i, sample in enumerate(samples):
            points = np.vstack(([0., 0.], sample))
            length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
            long_enough[i] = length[-1] >= travel[steps-1]
            for axis in range(2):
                timed[i,:,axis] = np.interp(travel, length, points[:,axis])
        gap = clearance(timed, pred, ok, steps)
        crop = self.crop_cfg
        off = off_map_fraction(timed, np.repeat(self._crop[None], len(samples), axis=0),
                               crop["front_m"], crop["back_m"], crop["side_m"])
        remaining = np.linalg.norm(timed[:,steps-1] - win["goal"], axis=1)
        checks = dict(length=long_enough, clearance=gap >= cfg.safe_m, on_map=off <= cfg.max_off_map,
                      goal_progress=remaining < np.linalg.norm(win["goal"]), forward=timed[:,0,0] > 0)
        if cfg.max_lean_rate_deg_s is not None:
            checks["lean"] = lean_rate_deg_s(timed, cfg.hz) <= cfg.max_lean_rate_deg_s
        ids = np.flatnonzero(np.logical_and.reduce(list(checks.values())))
        if diagnostics is not None:
            # Store candidate indices to preserve overlap between failed conditions.
            diagnostics["candidate_count"] = len(samples)
            diagnostics["failed"] = {key: np.flatnonzero(~mask).tolist() for key, mask in checks.items()}
            ped = ok & (win["nb_class"] == 0)
            for label, mask in (("pedestrian", ped), ("other_agent", ok & ~ped)):
                gaps = clearance(timed, pred, mask, steps)
                diagnostics["failed"][label] = np.flatnonzero(gaps < cfg.safe_m).tolist()
            diagnostics["eligible"] = ids.tolist()
        if len(ids):
            chosen = ids[np.argmin(remaining[ids])]
            if diagnostics is not None:
                diagnostics["chosen"] = int(chosen)
            return timed[chosen]
        return None

    def yield_candidate(self, samples, speed, pred, ok, ped, current_ped_gap, current_clearance, horizon):
        """Return a slower candidate only when predicted pedestrian clearance improves."""
        cfg = self.cfg
        if cfg.down_slew_m_s2 is None or cfg.down_slew_m_s2 <= 0:
            raise ValueError("Yielding requires a positive configured deceleration")
        slower = yielding_paths(samples, cfg.hz, speed, self.limiter.value, cfg.v_min, cfg.down_slew_m_s2)
        ped_gaps = clearance(slower, pred, ped, horizon)
        all_gaps = clearance(slower, pred, ok, horizon)
        crop = self.crop_cfg
        off = off_map_fraction(slower, np.repeat(self._crop[None], len(samples), axis=0),
                               crop["front_m"], crop["back_m"], crop["side_m"])
        eligible = ((ped_gaps >= cfg.safe_m) & (ped_gaps > current_ped_gap)
                    & (all_gaps >= min(cfg.safe_m, current_clearance)) & (off <= cfg.max_off_map))
        if cfg.max_lean_rate_deg_s is not None:
            eligible &= lean_rate_deg_s(slower, cfg.hz) <= cfg.max_lean_rate_deg_s
        ids = np.flatnonzero(eligible)
        if not len(ids):
            return None
        best = ids[np.argmax(ped_gaps[ids])]
        return slower[best], ped_gaps[best]

    def finish_replan(self, S: np.ndarray | None, t: float, rear_w: np.ndarray, psi_w: float, center: np.ndarray, v: float) -> None:
        """재계획 뒷부분: 표본 S (n, K, 2) ego frame에서 대표 경로 고르기 (n = 1이면 그것) → 월드 점 → B안 π_low 경로."""
        ep, cfg, hz, mode, stop_mode = self.ep, self.cfg, self.cfg.hz, self.mode, self.stop_mode
        plan_rec = None
        if stop_mode:
            pts = ep.owner_xy[None]
            self.v_target = cfg.stop_speed
            if S is not None and cfg.approach_detour:
                diagnostics = {} if self.record else None
                alternative = self.choose_approach(S, v, diagnostics)
                if alternative is not None:
                    pts = ego_to_world(alternative, center, psi_w)
                plan_rec = dict(approach_trigger=True, approach_detour=alternative is not None)
                if self.record:
                    plan_rec["candidate_audit"] = diagnostics
        elif mode == "astar":
            pts = self.route.slice_from(self.s_route, cfg.astar_lookahead_m, 1.0)[1:]
            self.v_target = self.astar_speed
        else:
            win, crop = self._win, self._crop
            yielded = False
            diagnostics = {}
            if len(S) == 1:  # 잡음 정책이 고른 경로 하나
                i_rep = 0
            else:
                lr = lean_rate_deg_s(S, hz)
                i_rep = choose_sample(S, cfg.densest_k, lr, cfg.max_lean_rate_deg_s)
                if cfg.select == "cost":
                    i_dense = i_rep
                    pred, ok = predict_cv(win["nb_past"], win["nb_past_valid"], win["nb_mask"], hz, S.shape[1])
                    horizon = int(round(cfg.clear_horizon_s * hz))
                    clr = clearance(S, pred, ok, horizon)
                    ped = ok & (win["nb_class"] == 0)
                    cc = self.crop_cfg
                    s_off = off_map_fraction(S, np.repeat(crop[None], len(S), 0), cc["front_m"], cc["back_m"], cc["side_m"])
                    if cfg.selector_ped_radius_m > self.spec.radius:
                        extra, valid = outer_pedestrian_history(self.index, ep.k_ego, ep.m0 + self.j, center, psi_w,
                                                                self.spec.radius, cfg.selector_ped_radius_m)
                        if len(extra):
                            if self.record:
                                local_choice, _ = choose_sample_cost(S, cfg.densest_k, lr, cfg.max_lean_rate_deg_s,
                                                                     clr, s_off, cfg.safe_m, cfg.max_off_map)
                                diagnostics.update(local_choice=local_choice, extra_pedestrians=len(extra))
                            extra_pred, extra_ok = predict_cv(extra, valid, valid[:, -1], hz, S.shape[1])
                            clr = np.minimum(clr, clearance(S, extra_pred, extra_ok, horizon))
                            pred = np.concatenate([pred, extra_pred])
                            ok = np.concatenate([ok, extra_ok])
                            ped = np.concatenate([ped, extra_ok])
                    i_rep, case = choose_sample_cost(S, cfg.densest_k, lr, cfg.max_lean_rate_deg_s, clr, s_off, cfg.safe_m,
                                                     cfg.max_off_map)
                    self.n_pick, self.n_nosafe = self.n_pick + 1, self.n_nosafe + case
                    if self.record or cfg.yield_trigger_m > 0:
                        ped_gap = clearance(S, pred, ped, horizon)
                        if cfg.yield_trigger_m > 0 and ped_gap[i_rep] < cfg.yield_trigger_m:
                            candidate = self.yield_candidate(S, v, pred, ok, ped, ped_gap[i_rep], clr[i_rep], horizon)
                            if candidate is not None:
                                slow_path, slow_gap = candidate
                                S = np.concatenate([S, slow_path[None]])
                                i_rep = len(S) - 1
                                yielded = True
                                ped_gap = np.append(ped_gap, slow_gap)
                        diagnostics.update(yielded=yielded, original_fallback=bool(case),
                                           predicted_ped_gap=float(ped_gap[i_rep]))
                        if self.record and not yielded:
                            diagnostics["within_map_lean"] = (s_off <= cfg.max_off_map) & (
                                True if cfg.max_lean_rate_deg_s is None else lr <= cfg.max_lean_rate_deg_s)
                    if i_rep != i_dense:
                        self.n_changed += 1
                        self.dv_changed.append(near_speed(S[i_rep], hz, cfg.near_speed_s) - near_speed(S[i_dense], hz, cfg.near_speed_s))
            self.v_target = float(np.clip(near_speed(S[i_rep], hz, cfg.near_speed_s), cfg.v_min, cfg.v_cap))
            if yielded:
                self.v_target = cfg.v_min
            self.last_path_ego = S[i_rep]
            pts = ego_to_world(S[i_rep], center, psi_w)
            if self.record:
                plan_rec = {"samples": ego_to_world(S, center, psi_w).astype(np.float32), "rep": i_rep, "goal": self._goal,
                            **diagnostics}
        # π_low 경로: 지나온 궤적 + 접지점 + 합류 거리 밖의 점
        hd = np.array([math.cos(psi_w), math.sin(psi_w)])
        rel = pts - rear_w
        merge = max(cfg.min_first_m, (cfg.astar_merge_time_s if (mode == "astar" and not stop_mode) else cfg.merge_time_s) * v)
        if stop_mode:  # 주인까지 곧장: 주인이 합류 거리 안이어도 버리지 않는다
            merge = 0.0
        keep = (np.linalg.norm(rel, axis=-1) > merge) & (rel @ hd > 0.2)
        first = int(np.argmax(keep)) if keep.any() else len(pts)
        pts = pts[first:]
        if len(pts) == 0:
            pts = (rear_w + max(5.0, 2 * merge) * hd)[None]
        back = trail_points(np.array(self.trail[-400:]), [cfg.trail_back_m, cfg.trail_back_m * 2 / 3, cfg.trail_back_m / 3], psi_w)
        res = to_paths(np.concatenate([back, rear_w[None], pts]), cfg.path_ds, cfg.path_extend_m)
        if res is None:
            res = to_paths(np.stack([rear_w - 1.0 * hd, rear_w, rear_w + 5.0 * hd]), cfg.path_ds, cfg.path_extend_m)
        self.paths, self.frame, s_kn = res
        self.idx = torch.tensor([int(round(s_kn[len(back)] / cfg.path_ds))], dtype=torch.long)
        if self.record:
            self.plans.append({"t": t, "center": center.copy(), "psi": psi_w, "path": pts.astype(np.float32),
                               "stop": stop_mode, "v_target": self.v_target} | (plan_rec or {}))
        self.j += 1

    def stats(self) -> dict:
        return {"n_replan": self.j, "plan_ms_mean": float(np.mean(self.plan_ms)) if self.plan_ms else None,
                "pick_changed_frac": self.n_changed / self.n_pick if self.n_pick else None,
                "pick_nosafe_frac": self.n_nosafe / self.n_pick if self.n_pick else None,
                "pick_dv_mean": float(np.mean(self.dv_changed)) if self.dv_changed else None, "t_stop_mode": self.t_stop_mode}


def run_episode(sim, task, pd, controller, wheelbase: float, wheel_radius: float, ep, vs, gm, route, spec, cfg: LoopConfig,
                mode: str, planner=None, crop_pts: np.ndarray | None = None, astar_speed: float = 4.0, seed: int = 0,
                record: bool = False, crop_cfg: dict | None = None, steer_motor=None, perception=None,
                watch: dict | None = None, z_policy=None) -> dict:
    """mode: "flow" (planner 필요) | "astar". controller(obs, info) → action (2,) (StudentController 또는 teacher 함수, start는 미리).
    perception: bicycle_il.hier.perception.Perception이면 경로 판단이 참값 대신 그 인지 결과(LiDAR가 본 이웃 + 기억)를 읽는다
    (정책 step마다 재계획 전에 step_pose). 판정은 언제나 참값.
    watch: {표본 번호 k: 반지름 r} — 그 이용자와의 최소 여유 거리 min(|중심 − 위치| − r)를 out["watch_clear"][k]로 (합성 장애물 평가)
    z_policy: 6단계 잡음 정책 (HierController.z_policy). 있으면 표본 20개 + 고르기 대신 정책이 고른 경로 하나

    ep: bicycle_il.hier.scene.Episode, vs: VideoScene (index만 씀), gm: 자기 track을 뺀 GridMap, route: 전역 경로 (Route), spec: WindowSpec.
    판단은 HierController, 여기서는 MuJoCo 물리·π_low·판정만.
    """
    from bicycle_il.rl import path as P
    from bicycle_il.sim.state import rear_contact_xy

    f64 = dict(dtype=torch.float64)
    tt = lambda a: torch.as_tensor(np.atleast_1d(a), **f64)  # noqa: E731
    dt, hz = 0.02, cfg.hz
    half_w = 0.5 * wheelbase
    v0 = float(np.clip(ep.v0, cfg.v_min, cfg.v_cap))
    sim.reset(v0)

    def measure():
        x, v = sim.state()
        hub, psi_mj = sim.pose()
        c = rear_contact_xy(hub[None], np.array([psi_mj]), np.array([x[0]]), wheel_radius)[0]
        return x, v, c, psi_mj

    # MuJoCo → 장면: 출발 때 중심이 사람 위치, 방향이 사람 진행 방향이 되게
    x, v, c_mj, psi_mj0 = measure()
    dpsi = ep.start_psi - psi_mj0
    R = np.array([[math.cos(dpsi), -math.sin(dpsi)], [math.sin(dpsi), math.cos(dpsi)]])
    rear0 = ep.start_xy - half_w * np.array([math.cos(ep.start_psi), math.sin(ep.start_psi)])
    shift = rear0 - R @ c_mj
    to_world = lambda c, psi: (shift + R @ c, psi + dpsi)  # noqa: E731
    rear_w, psi_w = to_world(c_mj, psi_mj0)
    center = rear_w + half_w * np.array([math.cos(psi_w), math.sin(psi_w)])

    hc = HierController(ep, perception.index if perception is not None else vs.index, gm, route, spec, cfg, mode, planner, crop_pts,
                        crop_cfg, astar_speed, seed, v0, rear_w, record, z_policy=z_policy)
    v_ref = tt(v0)
    prev_a = torch.zeros(1, 2, **f64)
    t_max = ep.human_duration_s * cfg.timeout_factor + cfg.timeout_extra_s
    n_steps = int(math.ceil(t_max / dt))
    out = {"key": ep.key, "mode": mode, "arrived": False, "t_arrive": None, "v_arrive": None, "fell": False, "fail_reason": None,
           "timeout": False}
    min_ped, min_any, coll_ped, coll_any, off_map, n_meas = np.inf, np.inf, 0, 0, 0, 0
    sum_ey, max_ey, sum_under = 0.0, 0.0, 0.0  # 계획 경로 추종: |e_y| (π_low 경로 기준), v_max보다 느린 정도
    dist_travel = 0.0
    rec = {"t": [], "center": [], "rear": [], "psi": [], "v": [], "v_max": [], "phi": [], "delta": [], "e_y": []} if record else None
    idx = hc.idx
    perc_rec = []
    watch_clear = {int(q): np.inf for q in (watch or {})}
    k = -1
    for k in range(n_steps):
        t = k * dt
        if perception is not None:  # ---------------- 인지 (LiDAR 훑기·추적·격자 기록)
            perception.step_pose(t, rear_w, psi_w, float(x[0]), center)
            if record:
                snap = perception.snapshot(t)
                if snap is not None:
                    perc_rec.append(snap)
        if hc.due(t):  # ---------------- 재계획
            hc.replan(t, rear_w, psi_w, center, v)
            idx = hc.idx
        paths, frame = hc.paths, hc.frame
        # ---------------- 정책 step
        v_max = hc.v_max(dt)
        c_l, psi_l = world_to_frame(rear_w, psi_w, frame)
        pr = P.project(paths, tt(c_l)[None], tt(psi_l), idx)
        idx = pr["idx"]
        wp = P.waypoints_ego(paths, pr["s"], tt(c_l)[None], tt(psi_l), task.waypoint_spacing, task.waypoint_count)
        obs = task.observe(tt(x)[None], tt(v), tt(v_max), v_ref, pr["e_y"], pr["e_psi"], wp, prev_a)
        info = {"x": x, "v": v, "v_max": v_max, "v_ref": float(v_ref[0]), "s": float(pr["s"][0]), "e_y": float(pr["e_y"][0]),
                "e_psi": float(pr["e_psi"][0]), "psi": psi_l, "contact": c_l, "wp": wp[0].numpy()}
        a = torch.as_tensor(np.asarray(controller(obs, info), dtype=float)[None], **f64)
        steer, v_cmd = task.command(a)
        if steer_motor is not None:  # 5단계 조향 모터 (에피소드마다 부르는 쪽이 reset)
            steer = steer_motor.step(steer.to(steer_motor.y.dtype)).to(steer.dtype)
        v_ref = task.drive_step(v_ref, v_cmd, tt(v), dt)
        sim.set_rear_speed(float(v_ref[0]))
        sim.step_steer_pd(float(steer[0]), pd.kp, pd.kd, task.steer_torque_max, dt)
        prev_a = a
        prev_center = center
        x, v, c_mj, psi_mj = measure()
        rear_w, psi_w = to_world(c_mj, psi_mj)
        hc.push_trail(rear_w)
        center = rear_w + half_w * np.array([math.cos(psi_w), math.sin(psi_w)])
        dist_travel += float(np.linalg.norm(center - prev_center))
        c_l, psi_l = world_to_frame(rear_w, psi_w, frame)
        pr = P.project(paths, tt(c_l)[None], tt(psi_l), idx)
        term = bool(task.terminated(tt(x)[None], pr["e_y"])[0]) or sim.diverged()
        # 판정 (다음 시각)
        xy_o, cls_o = agents_at(vs.index, ep.m0 + (t + dt) * hz, ep.k_ego)
        if len(xy_o):
            d = np.linalg.norm(xy_o - center, axis=-1)
            min_any = min(min_any, float(d.min()))
            coll_any += int((d < cfg.collision_m).any())
            if (cls_o == 0).any():
                dp = float(d[cls_o == 0].min())
                min_ped = min(min_ped, dp)
                coll_ped += int(dp < cfg.collision_m)
        if watch:
            m_now = ep.m0 + (t + dt) * hz
            for q, rq in watch.items():
                pq = track_xy(vs.index, int(q), m_now)
                if pq is not None:
                    watch_clear[int(q)] = min(watch_clear[int(q)], float(np.linalg.norm(pq - center)) - float(rq))
        off_map += int(gm.lookup(center) == 0)
        n_meas += 1
        ey = abs(float(pr["e_y"][0]))
        sum_ey, max_ey, sum_under = sum_ey + ey, max(max_ey, ey), sum_under + max(v_max - v, 0.0)
        if record:
            rec["t"].append(t + dt), rec["center"].append(center.copy()), rec["v"].append(v), rec["v_max"].append(v_max)
            rec["rear"].append(rear_w.copy()), rec["psi"].append(float(psi_w))
            rec["phi"].append(float(x[0])), rec["delta"].append(float(x[1])), rec["e_y"].append(float(pr["e_y"][0]))
        if term:
            out["fell"] = True
            out["fail_reason"] = ("넘어짐" if abs(x[0]) > task.fail_phi else "핸들" if abs(x[1]) > task.fail_delta
                                  else "이탈" if abs(float(pr["e_y"][0])) > task.fail_e_y else "발산")
            break
        if np.linalg.norm(center - ep.owner_xy) <= cfg.arrive_m:
            out["arrived"], out["t_arrive"], out["v_arrive"] = True, t + dt, float(v)
            break
    else:
        out["timeout"] = True
    t_end = (k + 1) * dt
    out |= {"t_end": t_end, "time_ratio": (out["t_arrive"] / ep.human_duration_s) if out["arrived"] else None,
            "human_duration_s": ep.human_duration_s, "human_length_m": ep.human_length_m, "route_length_m": route.length,
            "distance_m": dist_travel, "mean_speed": dist_travel / max(t_end, 1e-6),
            "min_dist_ped": min_ped, "min_dist_any": min_any, "collision_ped_steps": coll_ped, "collision_any_steps": coll_any,
            "collision_ped": coll_ped > 0, "collision_any": coll_any > 0, "off_map_frac": off_map / max(n_meas, 1),
            "track_e_y_mean": sum_ey / max(n_meas, 1), "track_e_y_max": max_ey, "under_speed_mean": sum_under / max(n_meas, 1)}
    out |= hc.stats()
    if watch:
        out["watch_clear"] = watch_clear
    if perception is not None:
        out |= perception.stats()
    if record:
        out["record"] = rec | {"plans": hc.plans, "perception": perc_rec}
    return out


def human_reference(ep, vs, gm, spec, cfg: LoopConfig) -> dict:
    """같은 에피소드에서 사람이 실제로 간 길 (4 Hz)의 같은 지표: 충돌·최소 거리·지도 밖·소요 시간."""
    min_ped, min_any, coll_ped, coll_any = np.inf, np.inf, 0, 0
    for i, p in enumerate(ep.human_future):
        xy_o, cls_o = agents_at(vs.index, ep.m0 + i, ep.k_ego)
        if len(xy_o):
            d = np.linalg.norm(xy_o - p, axis=-1)
            min_any = min(min_any, float(d.min()))
            coll_any += int((d < cfg.collision_m).any())
            if (cls_o == 0).any():
                dp = float(d[cls_o == 0].min())
                min_ped = min(min_ped, dp)
                coll_ped += int(dp < cfg.collision_m)
    off = float(np.mean(gm.lookup(ep.human_future) == 0))
    return {"key": ep.key, "mode": "human", "arrived": True, "t_arrive": ep.human_duration_s, "time_ratio": 1.0, "fell": False,
            "min_dist_ped": min_ped, "min_dist_any": min_any, "collision_ped": coll_ped > 0, "collision_any": coll_any > 0,
            "off_map_frac": off, "human_duration_s": ep.human_duration_s, "human_length_m": ep.human_length_m,
            "mean_speed": ep.human_length_m / ep.human_duration_s}
