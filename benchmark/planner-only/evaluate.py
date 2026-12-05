"""Score the frozen generator on recorded CTV or held-out SDD windows, before path selection."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from bicycle_il.planner.evaluate import avoidance_mask, group_bootstrap_ci
from bicycle_il.planner.fit import window_features
from bicycle_il.planner.load import load_planner


def displacement(paths, future):
    distances = np.linalg.norm(paths - future[:, None], axis=-1)
    return distances.mean(axis=-1), distances[:, :, -1]


def pedestrian_gap(paths, people, valid):
    # Same-time center distances to currently observed pedestrian tracks over 3 s.
    delta = paths[:, :, None, :12] - people[:, None, :, :12]
    distance = np.linalg.norm(delta, axis=-1)
    return np.where(valid[:, None, :, :12], distance, np.inf).min(axis=(2, 3))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu', choices=('cpu', 'mps', 'cuda'))
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--dataset', default='ctv', choices=('ctv','sdd'))
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.out is None:
        args.out = Path(__file__).parent / args.dataset
    cfg = yaml.safe_load(Path('configs/planner.yaml').read_text())
    run = yaml.safe_load(Path("configs/planner-evaluation.yaml").read_text())
    data_cfg = yaml.safe_load(Path(run[args.dataset + '_config']).read_text())
    directory = Path((data_cfg if args.dataset == 'ctv' else data_cfg['windows'])['output_dir'])
    with np.load(directory / 'windows.npz') as windows, np.load(directory / 'map_crops.npz') as maps:
        keep = maps['valid']
        if args.dataset == 'sdd':
            videos = json.loads((directory / 'meta.json').read_text())['videos']
            scenes = np.array([v.split('/')[0] for v in videos])
            keep = keep & (scenes[windows['video']] == run['split']['test_scene'])
        ids = np.flatnonzero(keep)
        d = {k: windows[k][ids] for k in windows.files}
        crops = maps['crops'][ids]
    planner = load_planner(cfg, args.device)
    x = ((window_features(d) - planner.mean) / planner.std).astype(np.float32)
    rng = torch.Generator().manual_seed(1002)
    rule = run['rule']
    avoid = avoidance_mask(d, rule['pedestrian_radius_m'], rule['pedestrian_half_angle_deg'], rule['min_lateral_deviation_m'])
    ped_mask = d['nb_future_valid'] & (d['nb_mask'] & (d['nb_class'] == 0))[:, :, None]
    ped_observed = ped_mask[:, :, :12].any(axis=(1, 2))
    times = np.arange(1, d['future'].shape[1]+1) * planner.dt
    args.out.mkdir(parents=True, exist_ok=True)
    batches = []
    for start in range(0, len(ids), args.batch_size):
        s = slice(start, start + args.batch_size)
        samples = planner.model.sample(torch.from_numpy(x[s]).to(args.device),
                torch.from_numpy(crops[s, None]).to(args.device), n_samples=planner.n_samples,
                steps=planner.steps, generator=rng).cpu().numpy()
        future = d['future'][s]
        # Current measured Cartesian velocity from the last two recorded positions.
        velocity = (d['past'][s, -1] - d['past'][s, -2]) / planner.dt
        cv = velocity[:, None] * times[None, :, None]
        # Goal-aware control also receives the provided goal, stops on reaching it.
        goal = d['goal'][s]
        distance = np.linalg.norm(goal, axis=1)
        direction = goal / np.maximum(distance[:, None], 1e-8)
        along = np.minimum(d['ego_state'][s, :1] * times, distance[:, None])
        straight = along[:, :, None] * direction[:, None]
        ade, fde = displacement(samples, future)
        ca, cf = displacement(cv[:, None], future)
        ga, gf = displacement(straight[:, None], future)
        gaps = pedestrian_gap(samples, d['nb_future'][s], ped_mask[s])
        truth_gap = pedestrian_gap(future[:, None], d['nb_future'][s], ped_mask[s])[:, 0]
        close_fit = ade <= 1.0
        gap_ok = gaps >= 1.0
        batch = dict(mean_ade=ade.mean(1), mean_fde=fde.mean(1), min_ade20=ade.min(1), min_fde20=fde.min(1),
                     cv_ade=ca[:,0], cv_fde=cf[:,0], goal_line_ade=ga[:,0], goal_line_fde=gf[:,0],
                     ade_le_1m_share=close_fit.mean(1), any_ade_le_1m=close_fit.any(1),
                     clearance_share=gap_ok.mean(1), any_clearance=gap_ok.any(1),
                     human_clearance=truth_gap >= 1, any_fit_and_clear=(close_fit & gap_ok).any(1))
        batches.append(batch)
        if start % (32 * args.batch_size) == 0:
            print(f'{start}/{len(ids)} windows', flush=True)
    measures = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    proximity_keys = ('clearance_share','any_clearance','human_clearance','any_fit_and_clear')
    groups = dict(all=np.ones(len(ids), bool), formula_feasible=d['feasible'],
                  outside_formula=~d['feasible'], avoidance=avoid,
                  avoidance_formula_feasible=avoid & d['feasible'])
    subsets = {}
    for name, mask in groups.items():
        if not mask.any():
            continue
        eligible = mask & ped_observed
        values = {k: float(v[mask].mean()) for k,v in measures.items() if k not in proximity_keys}
        if eligible.any():
            values.update({k: float(measures[k][eligible].mean()) for k in proximity_keys})
        delta = measures['mean_ade'] - measures['goal_line_ade']
        values['mean_ade_minus_goal_line_ci95_m'] = group_bootstrap_ci(delta[mask], d['video'][mask])
        subsets[name] = dict(windows=int(mask.sum()), clips=int(np.unique(d['video'][mask]).size),
                             pedestrian_windows=int(eligible.sum()), **values)
    with (args.out / 'windows.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['window','clip','track','tick','formula_feasible','avoidance','has_ped_future',*measures])
        for i, idx in enumerate(ids):
            writer.writerow([idx,d['video'][i],d['track_id'][i],d['m0'][i],int(d['feasible'][i]),
                             int(avoid[i]),int(ped_observed[i]),
                             *(v[i] if ped_observed[i] or k not in proximity_keys else '' for k,v in measures.items())])
    models = Path(cfg['run']) / 'models'
    files = [models/'sim_map_s2.pt', models/'sim_norm.npz', directory/'windows.npz', directory/'map_crops.npz']
    result = dict(dataset=args.dataset, test_scene=run['split']['test_scene'] if args.dataset=='sdd' else None,
                  device=args.device, torch=torch.__version__, seed=1002, batch_size=args.batch_size,
                  samples=planner.n_samples, steps=planner.steps, dt_s=planner.dt,
                  sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}, subsets=subsets)
    (args.out / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
