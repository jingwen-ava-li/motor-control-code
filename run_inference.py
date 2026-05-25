"""Run held-out evaluation for all controller variants."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import re
import torch
import numpy as np
import json
import argparse
from pathlib import Path
from datetime import datetime

from tasks import BimanualArms, BimanualCentreOutReaching, BimanualPosturalHolding
from models import BilateralNetwork, UnilateralNetwork
from metrics import SpecializationMetrics as SM


# ===== Evaluation configuration =====

REACH_THRESHOLDS = [(0.020, 'r20')]
HOLD_VAR_THRESHOLDS = [(2.5e-5, 'h2p5e5')]
BOTH_SUCCESS_COMBOS = [(0.020, 2.5e-5, 'r20_h2p5e5')]

ENV_CONFIG = {
    'batch_size':         128,
    'max_episode_steps':  50,
    'timestep':           0.01,
    'reach_radius':       0.08,
    'hold_duration_ms':   400,
    'external_force_std': 0.5,
}


def set_seed(seed: int = 42):
    """Set random generators for reproducible held-out rollouts."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ===== Observation and batch utilities =====

def pad_reach_obs(obs_reach, target_dim=48):
    """Pad reach observations with zero holding-phase indicators."""
    device = obs_reach.device
    left_arm     = obs_reach[:, :21]
    right_arm    = obs_reach[:, 21:42]
    coordination = obs_reach[:, 42:46]
    hold_ind = torch.zeros(obs_reach.shape[0], 1, device=device)
    return torch.cat([left_arm, hold_ind, right_arm, hold_ind, coordination], dim=-1)


def build_hold_perturbation_mask(batch_size, device):
    """Select the disturbed hand for each half of a holding batch."""
    half_batch = batch_size // 2
    perturbation_mask = torch.zeros(batch_size, 2, device=device)
    perturbation_mask[:half_batch, 0] = 1.0
    perturbation_mask[half_batch:, 1] = 1.0
    return perturbation_mask


def select_half_batch(tensor, half_batch, side, batch_dim=0):
    """Extract trials assigned to the requested active or disturbed side."""
    index = [slice(None)] * tensor.dim()
    index[batch_dim] = slice(0, half_batch) if side == 'left' else slice(half_batch, None)
    return tensor[tuple(index)]


# ===== Lesion conditions =====

def make_lesion_mask(condition, model_type):
    """Return the whole-module lesion mask used for DDI evaluation."""
    if condition == 'intact' or model_type == 'unilateral':
        return None
    left = 0.0 if condition == 'lesion_left' else 1.0
    right = 0.0 if condition == 'lesion_right' else 1.0
    return {'left': left, 'right': right}


# ===== Checkpoint filename parsing =====

def parse_bilateral_filename(stem):
    """Parse a Bilateral w/ CC checkpoint name into configuration and seed."""
    pat = r'(?:SPEC_|BASE_)d=(\d+)_l=([^_]+)_k=([^_]+)_seed(\d+)_ddi([-\d.e+]+)'
    m = re.fullmatch(pat, stem)
    if not m:
        return None
    return {
        'conduction_delay_steps': int(m.group(1)),
        'lambda_energy': float(m.group(2)),
        'noise_gain': float(m.group(3)),
        'hidden_size': 64,
        'output_size': 12,
    }, int(m.group(4)), float(m.group(5))


def parse_ensemble_filename(stem):
    """Parse a Bilateral w/o CC checkpoint name into configuration and seed."""
    pat = r'(?:SPEC_|BASE_)l=([^_]+)_k=([^_]+)_seed(\d+)_ddi([-\d.e+]+)'
    m = re.fullmatch(pat, stem)
    if not m:
        return None
    return {
        'conduction_delay_steps': 0,
        'lambda_energy': float(m.group(1)),
        'noise_gain': float(m.group(2)),
        'hidden_size': 64,
        'output_size': 12,
    }, int(m.group(3)), float(m.group(4))


def parse_unilateral_filename(stem):
    """Parse a Monolithic checkpoint name into configuration and seed."""
    pat = r'UNI_l=([^_]+)_k=([^_]+)_seed(\d+)_err([\d.]+)'
    m = re.fullmatch(pat, stem)
    if not m:
        return None
    return {
        'lambda_energy': float(m.group(1)),
        'noise_gain': float(m.group(2)),
        'hidden_size': 128,
        'output_size': 12,
    }, int(m.group(3)), float(m.group(4))


# ===== Rollout functions =====

def _rollout_reach(model, env_reach, device, batch_size, max_steps, lesion_mask):
    """Evaluate active-hand reach performance for one lesion condition."""
    half_batch = batch_size // 2

    with torch.no_grad():
        obs, info = env_reach.reset(batch_size=batch_size)

        reach_targets_left  = env_reach.targets_left.clone()
        reach_targets_right = env_reach.targets_right.clone()
        reach_targets_right[:half_batch] = info['start_pos_right'][:half_batch].clone()
        reach_targets_left[half_batch:] = info['start_pos_left'][half_batch:].clone()
        env_reach.set_current_targets(
            targets_left=reach_targets_left,
            targets_right=reach_targets_right,
        )
        targets_left  = env_reach.current_targets_left
        targets_right = env_reach.current_targets_right
        starts_left   = info['start_pos_left'].clone()
        starts_right  = info['start_pos_right'].clone()

        hidden_state = None
        model.reset_buffers(batch_size)

        reach_pos_l, reach_pos_r = [], []
        reach_vel_l, reach_vel_r = [], []
        reach_err_l, reach_err_r = [], []
        reach_actions = []
        c_l_list, c_r_list = [], []

        for _ in range(max_steps):
            if obs.shape[-1] < 48:
                obs_in = pad_reach_obs(obs).unsqueeze(1)
            else:
                obs_in = obs.unsqueeze(1)

            out = model(obs_in, hidden_state=hidden_state, lesion_mask=lesion_mask)
            action = out[0].squeeze(1)
            hidden_states = out[1]
            contribs = out[2] if len(out) > 2 else (None, None)
            hidden_state = (hidden_states[0][:, -1, :], hidden_states[1][:, -1, :])

            if contribs[0] is not None:
                c_l_list.append(contribs[0].squeeze(1))
                c_r_list.append(contribs[1].squeeze(1))

            obs, _, _, _, info = env_reach.step(action.clamp(0, 1))
            reach_actions.append(action.clamp(0, 1))

            pos_l = info['pos_world_left']
            pos_r = info['pos_world_right']
            vel_l = info['states_left']['cartesian'][:, 2:4]
            vel_r = info['states_right']['cartesian'][:, 2:4]

            reach_pos_l.append(pos_l)
            reach_pos_r.append(pos_r)
            reach_vel_l.append(vel_l)
            reach_vel_r.append(vel_r)
            reach_err_l.append(torch.norm(pos_l - targets_left,  dim=-1))
            reach_err_r.append(torch.norm(pos_r - targets_right, dim=-1))

    r_pos_l = torch.stack(reach_pos_l, dim=0)
    r_pos_r = torch.stack(reach_pos_r, dim=0)
    r_vel_l = torch.stack(reach_vel_l, dim=0)
    r_vel_r = torch.stack(reach_vel_r, dim=0)
    r_actions = torch.stack(reach_actions, dim=0)
    c_l_tensor = torch.stack(c_l_list, dim=0) if c_l_list else None
    c_r_tensor = torch.stack(c_r_list, dim=0) if c_r_list else None

    reach_err_l_active = select_half_batch(reach_err_l[-1], half_batch, 'left')
    reach_err_r_active = select_half_batch(reach_err_r[-1], half_batch, 'right')
    r_pos_l_active = select_half_batch(r_pos_l, half_batch, 'left', batch_dim=1)
    r_pos_r_active = select_half_batch(r_pos_r, half_batch, 'right', batch_dim=1)
    r_vel_l_active = select_half_batch(r_vel_l, half_batch, 'left', batch_dim=1)
    r_vel_r_active = select_half_batch(r_vel_r, half_batch, 'right', batch_dim=1)
    starts_left_active = select_half_batch(starts_left, half_batch, 'left')
    starts_right_active = select_half_batch(starts_right, half_batch, 'right')
    targets_left_active = select_half_batch(targets_left, half_batch, 'left')
    targets_right_active = select_half_batch(targets_right, half_batch, 'right')

    return dict(
        final_err_l    = reach_err_l_active.mean().item(),
        final_err_r    = reach_err_r_active.mean().item(),
        err_traj_left  = SM.compute_trajectory_error(r_pos_l_active, starts_left_active, targets_left_active),
        err_traj_right = SM.compute_trajectory_error(r_pos_r_active, starts_right_active, targets_right_active),
        var_move_left  = SM.compute_velocity_variance(r_vel_l_active, k=0.1),
        var_move_right = SM.compute_velocity_variance(r_vel_r_active, k=0.1),
        energy_cost    = SM.compute_energy_cost(r_actions),
        c_l_tensor     = c_l_tensor,
        c_r_tensor     = c_r_tensor,
        reach_err_l_last = reach_err_l[-1],
        reach_err_r_last = reach_err_r[-1],
    )


def _rollout_hold(model, env_hold, device, batch_size, max_steps, lesion_mask):
    """Evaluate disturbed-hand holding metrics for one lesion condition."""
    half_batch = batch_size // 2

    with torch.no_grad():
        obs, info = env_hold.reset(batch_size=batch_size)
        env_hold.set_current_targets(
            targets_left  = info['start_pos_left'].clone(),
            targets_right = info['start_pos_right'].clone(),
        )
        tgt_l = env_hold.current_targets_left
        tgt_r = env_hold.current_targets_right

        hidden_state = None
        model.reset_buffers(batch_size)

        hold_err_l, hold_err_r = [], []
        pos_l_list, pos_r_list = [], []
        actions_list = []
        c_l_list, c_r_list = [], []

        for _ in range(max_steps):
            out = model(obs.unsqueeze(1), hidden_state=hidden_state, lesion_mask=lesion_mask)
            action = out[0].squeeze(1)
            hidden_states = out[1]
            contribs = out[2] if len(out) > 2 else (None, None)
            hidden_state = (hidden_states[0][:, -1, :], hidden_states[1][:, -1, :])

            if contribs[0] is not None:
                c_l_list.append(contribs[0].squeeze(1))
                c_r_list.append(contribs[1].squeeze(1))

            act = action.clamp(0, 1)
            actions_list.append(act)
            obs, _, _, _, info = env_hold.step(
                act,
                perturbation_mask=build_hold_perturbation_mask(batch_size, device),
            )

            pos_l = info['pos_world_left']
            pos_r = info['pos_world_right']
            pos_l_list.append(pos_l)
            pos_r_list.append(pos_r)
            hold_err_l.append(torch.norm(pos_l - tgt_l, dim=-1))
            hold_err_r.append(torch.norm(pos_r - tgt_r, dim=-1))

    positions_l    = torch.stack(pos_l_list,   dim=0)
    positions_r    = torch.stack(pos_r_list,   dim=0)
    actions_tensor = torch.stack(actions_list, dim=0)
    c_l_tensor = torch.stack(c_l_list, dim=0) if c_l_list else None
    c_r_tensor = torch.stack(c_r_list, dim=0) if c_r_list else None

    hold_err_l_active = select_half_batch(torch.stack(hold_err_l, dim=0), half_batch, 'left', batch_dim=1)
    hold_err_r_active = select_half_batch(torch.stack(hold_err_r, dim=0), half_batch, 'right', batch_dim=1)
    positions_l_active = select_half_batch(positions_l, half_batch, 'left', batch_dim=1)
    positions_r_active = select_half_batch(positions_r, half_batch, 'right', batch_dim=1)

    cci = SM.compute_cocontraction_index(actions_tensor)


    return dict(
        hold_err_l     = hold_err_l_active.mean().item(),
        hold_err_r     = hold_err_r_active.mean().item(),
        var_hold_left  = SM.compute_holding_variance(positions_l_active),
        var_hold_right = SM.compute_holding_variance(positions_r_active),
        energy_cost    = SM.compute_energy_cost(actions_tensor),
        CCI            = cci['CCI'],
        CCI_left       = cci['CCI_left'],
        CCI_right      = cci['CCI_right'],
        var_l_per_trial = positions_l_active.var(dim=0).sum(dim=-1),
        var_r_per_trial = positions_r_active.var(dim=0).sum(dim=-1),
        c_l_tensor     = c_l_tensor,
        c_r_tensor     = c_r_tensor,
    )


# ===== Success rates =====

def compute_success_rates(reach_errors_left, reach_errors_right, var_l, var_r, batch_size):
    """Compute reach, hold and joint success for the half-batch assignment."""
    half_batch = batch_size // 2
    rates = {}

    for r_thresh, r_label in REACH_THRESHOLDS:
        ok_first  = (reach_errors_left[:half_batch]  < r_thresh)
        ok_second = (reach_errors_right[half_batch:] < r_thresh)
        rates[f'reach_success_{r_label}'] = \
            torch.cat([ok_first, ok_second]).float().mean().item()

    for h_thresh, h_label in HOLD_VAR_THRESHOLDS:
        ok_l = (var_l < h_thresh)
        ok_r = (var_r < h_thresh)
        rates[f'hold_success_{h_label}'] = \
            ((ok_l.float() + ok_r.float()) / 2.0).mean().item()

    for r_thresh, h_thresh, combo_label in BOTH_SUCCESS_COMBOS:
        p_reach_l = (reach_errors_left[:half_batch]  < r_thresh).float().mean().item()
        p_reach_r = (reach_errors_right[half_batch:] < r_thresh).float().mean().item()
        p_hold_l  = (var_l < h_thresh).float().mean().item()
        p_hold_r  = (var_r < h_thresh).float().mean().item()
        rates[f'both_success_{combo_label}'] = (p_reach_l * p_hold_r + p_reach_r * p_hold_l) / 2.0

    return rates


# ===== Model evaluation =====

def run_bilateral_inference(model, env_reach, env_hold, device, batch_size,
                            max_steps, model_type):
    """Evaluate intact and unilateral-lesion conditions for a two-module model."""
    model.eval()
    conditions = ['intact', 'lesion_left', 'lesion_right']
    results = {}
    intact_c_l = intact_c_r = None

    for cond in conditions:
        lesion_mask = make_lesion_mask(cond, model_type)
        r = _rollout_reach(model, env_reach, device, batch_size, max_steps, lesion_mask)
        h = _rollout_hold(model, env_hold, device, batch_size, max_steps, lesion_mask)

        success = compute_success_rates(
            r['reach_err_l_last'], r['reach_err_r_last'],
            h['var_l_per_trial'],  h['var_r_per_trial'],
            batch_size,
        )

        results[cond] = {
            'final_err_left':   r['final_err_l'],
            'final_err_right':  r['final_err_r'],
            'err_traj_left':    r['err_traj_left'],
            'err_traj_right':   r['err_traj_right'],
            'var_move_left':    r['var_move_left'],
            'var_move_right':   r['var_move_right'],
            'var_hold_left':    h['var_hold_left'],
            'var_hold_right':   h['var_hold_right'],
            'hold_err_left':    h['hold_err_l'],
            'hold_err_right':   h['hold_err_r'],
            'energy_cost':      r['energy_cost'] + h['energy_cost'],
            'ene_reach':        r['energy_cost'],
            'ene_hold':         h['energy_cost'],
            'CCI':              h['CCI'],
            'CCI_left':         h['CCI_left'],
            'CCI_right':        h['CCI_right'],
            **success,
        }

        if cond == 'intact':
            if r['c_l_tensor'] is not None and h['c_l_tensor'] is not None:
                intact_c_l = torch.cat([r['c_l_tensor'], h['c_l_tensor']], dim=0)
                intact_c_r = torch.cat([r['c_r_tensor'], h['c_r_tensor']], dim=0)
            else:
                intact_c_l = h['c_l_tensor']
                intact_c_r = h['c_r_tensor']

    # DDI uses task-normalised reach and holding errors.
    intact   = results['intact']
    lesion_l = results['lesion_left']
    lesion_r = results['lesion_right']

    def _norm_combo(res, side):
        """Combine reach and hold error after task-specific normalisation."""
        return (res[f'final_err_{side}'] / SM.TAU_REACH + res[f'hold_err_{side}'] / SM.TAU_HOLD) / 2

    results['ddi'] = SM.compute_ddi(
        intact_left=_norm_combo(intact, 'left'),   intact_right=_norm_combo(intact, 'right'),
        lesion_l_left=_norm_combo(lesion_l, 'left'), lesion_l_right=_norm_combo(lesion_l, 'right'),
        lesion_r_left=_norm_combo(lesion_r, 'left'), lesion_r_right=_norm_combo(lesion_r, 'right'),
    )

    return results, intact_c_l, intact_c_r


def run_unilateral_inference(model, env_reach, env_hold, device, batch_size, max_steps):
    """Evaluate intact reach and holding performance for the Monolithic controller."""
    model.eval()
    r = _rollout_reach(model, env_reach, device, batch_size, max_steps, lesion_mask=None)
    h = _rollout_hold(model, env_hold, device, batch_size, max_steps, lesion_mask=None)

    success = compute_success_rates(
        r['reach_err_l_last'], r['reach_err_r_last'],
        h['var_l_per_trial'],  h['var_r_per_trial'],
        batch_size,
    )


    Final_err_int     = (r['final_err_l'] + r['final_err_r']) / 2
    Err_traj_int      = (r['err_traj_left']  + r['err_traj_right'])  / 2
    Var_move_int      = (r['var_move_left']   + r['var_move_right'])  / 2
    Var_hold_int      = (h['var_hold_left']   + h['var_hold_right'])  / 2

    return {
        'Final_err_int':      Final_err_int,
        'final_err_left':     r['final_err_l'],
        'final_err_right':    r['final_err_r'],
        'hold_err_left':      h['hold_err_l'],
        'hold_err_right':     h['hold_err_r'],
        'Err_traj_int':       Err_traj_int,
        'Var_move_int':       Var_move_int,
        'Var_hold_int':       Var_hold_int,
        'Ene_int':            r['energy_cost'] + h['energy_cost'],
        'Ene_reach':          r['energy_cost'],
        'Ene_hold':           h['energy_cost'],
        'CCI':                h['CCI'],
        'CCI_left':           h['CCI_left'],
        'CCI_right':          h['CCI_right'],
        **success,
    }


# ===== Result serialisation =====

def serialise_bilateral(config, seed, results, intact_c_l, intact_c_r, model_type):
    """Build saved output fields for a two-module controller."""
    intact = results['intact']
    ci_value = 0.0
    if intact_c_l is not None and intact_c_r is not None:
        ci_value = SM.compute_contralateral_index(
            intact_c_l, intact_c_r)['contralateral_index_total'].item()

    def avg(key):
        """Average a paired intact metric across arms."""
        return (intact[f'{key}_left'] + intact[f'{key}_right']) / 2

    output = {
        'config': config,
        'seed': seed,
        'model_type': model_type,
        'Final_err_int': avg('final_err'),
        'final_err_left': intact['final_err_left'],
        'final_err_right': intact['final_err_right'],
        'Err_traj_int': avg('err_traj'),
        'Var_move_int': avg('var_move'),
        'Var_hold_int': avg('var_hold'),
        'Hold_err_int': avg('hold_err'),
        'hold_err_left': intact['hold_err_left'],
        'hold_err_right': intact['hold_err_right'],
        'DDI': results['ddi']['average'],
        'CI': ci_value,
        'Ene_int': intact['energy_cost'],
        'Ene_reach': intact['ene_reach'],
        'Ene_hold': intact['ene_hold'],
        'CCI': intact['CCI'],
        'CCI_left': intact['CCI_left'],
        'CCI_right': intact['CCI_right'],
    }
    output.update({k: v for k, v in intact.items() if 'success_' in k})
    return output


def serialise_unilateral(config, seed, metrics):
    """Build saved output fields for the Monolithic controller."""
    return {
        'config':             config,
        'seed':               seed,
        'model_type':         'unilateral',
        'Final_err_int':      metrics.get('Final_err_int', 0),
        'final_err_left':     metrics.get('final_err_left', 0),
        'final_err_right':    metrics.get('final_err_right', 0),
        'Err_traj_int':       metrics.get('Err_traj_int', 0),
        'Var_move_int':       metrics.get('Var_move_int', 0),
        'Var_hold_int':       metrics.get('Var_hold_int', 0),
        'Hold_err_int':       (metrics.get('hold_err_left', 0) + metrics.get('hold_err_right', 0)) / 2,
        'hold_err_left':      metrics.get('hold_err_left', 0),
        'hold_err_right':     metrics.get('hold_err_right', 0),

        'Ene_int':            metrics.get('Ene_int', 0),
        'Ene_reach':          metrics.get('Ene_reach', 0),
        'Ene_hold':           metrics.get('Ene_hold', 0),

        'CCI':                metrics.get('CCI', 0),
        'CCI_left':           metrics.get('CCI_left', 0),
        'CCI_right':          metrics.get('CCI_right', 0),

        **{k: metrics.get(k, 0.0) for k in metrics if 'success_' in k},
    }


# ===== Environment construction =====

def create_envs(device):
    """Construct reaching and holding environments for one evaluation run."""
    env_reach = BimanualCentreOutReaching(
        bimanual_arms=BimanualArms(timestep=ENV_CONFIG['timestep']),
        device=device,
        reach_radius=ENV_CONFIG['reach_radius'],
        timestep=ENV_CONFIG['timestep'],
    )
    env_hold = BimanualPosturalHolding(
        bimanual_arms=BimanualArms(timestep=ENV_CONFIG['timestep']),
        device=device,
        hold_duration_ms=ENV_CONFIG['hold_duration_ms'],
        external_force_std=ENV_CONFIG['external_force_std'],
        timestep=ENV_CONFIG['timestep'],
    )
    return env_reach, env_hold


# ===== Checkpoint evaluation =====

def run_type(model_type, model_dir, device):
    """Evaluate all checkpoints found for one controller family."""
    model_dir = Path(model_dir)
    pth_files = sorted(model_dir.glob('*.pth'))
    if not pth_files:
        print(f"  [{model_type}] No .pth files in {model_dir}")
        return []

    env_reach, env_hold = create_envs(device)
    batch_size = ENV_CONFIG['batch_size']
    max_steps  = ENV_CONFIG['max_episode_steps']

    print(f"\n{'='*60}")
    print(f"[{model_type.upper()}] {len(pth_files)} models from {model_dir}")
    print(f"{'='*60}")

    results_out = []
    set_seed(42)

    for i, pth in enumerate(pth_files):
        # Recover the training configuration encoded in the checkpoint name.
        if model_type == 'bilateral':
            parsed = parse_bilateral_filename(pth.stem)
        elif model_type == 'ensemble':
            parsed = parse_ensemble_filename(pth.stem)
        else:
            parsed = parse_unilateral_filename(pth.stem)

        if parsed is None:
            print(f"  [SKIP] Cannot parse: {pth.name}")
            continue

        config, seed, _ = parsed

        print(f"\n[{i+1:3d}/{len(pth_files)}] {pth.stem}")

        try:
            # Instantiate the controller family associated with the directory.
            if model_type == 'unilateral':
                model = UnilateralNetwork(
                    input_dim=48,
                    output_dim=config['output_size'],
                    hidden_size=config['hidden_size'],
                    noise_gain=config['noise_gain'],
                    device=device,
                ).to(device)
            else:
                model = BilateralNetwork(
                    input_dim=48,
                    hidden_size=config['hidden_size'],
                    output_dim=config['output_size'],
                    conduction_delay_steps=config.get('conduction_delay_steps', 0),
                    noise_gain=config['noise_gain'],
                    ensemble=(model_type == 'ensemble'),
                    device=str(device),
                ).to(device)

            model.load_state_dict(torch.load(pth, map_location=device, weights_only=True))

            if model_type == 'unilateral':
                metrics = run_unilateral_inference(
                    model, env_reach, env_hold, device, batch_size, max_steps)
                print(f"  Final_err={metrics['Final_err_int']*100:.2f}cm  "
                      f"Var_hold={metrics['Var_hold_int']*1e6:.3f}mm2  "
                      f"CCI={metrics['CCI']:.3f}")
                results_out.append(serialise_unilateral(config, seed, metrics))
            else:
                # Two-module controllers are evaluated under module lesions.
                lesion_results, c_l, c_r = run_bilateral_inference(
                    model, env_reach, env_hold, device, batch_size, max_steps,
                    model_type)

                ddi = lesion_results['ddi']['average']
                intact = lesion_results['intact']
                final_err = (intact['final_err_left'] + intact['final_err_right']) / 2
                print(f"  DDI={ddi:.3f}  |  Final_err={final_err*100:.2f}cm")

                results_out.append(serialise_bilateral(
                    config, seed, lesion_results, c_l, c_r, model_type))

        except Exception as e:
            import traceback
            print(f"  [ERROR] {e}")
            traceback.print_exc()

    return results_out


# ===== Command-line interface =====

def main():
    """Parse evaluation options, evaluate checkpoints and save metrics."""
    parser = argparse.ArgumentParser(
        description='Unified inference for Bilateral w/ CC, Bilateral w/o CC and Monolithic models')
    parser.add_argument('--bilateral-dir',   type=str, default=None)
    parser.add_argument('--ensemble-dir',    type=str, default=None)
    parser.add_argument('--unilateral-dir',  type=str, default=None)
    parser.add_argument('--out-dir',         type=str, default='results_inference',
                        help='Output directory for results JSON')
    parser.add_argument('--device',          type=str, default=None)
    parser.add_argument('--external-force-std', type=float, default=None,
                        help='Override hold perturbation force (default: 0.5N training value). '
                             'Use 2.0 for generalisation test.')
    parser.add_argument('--reach-radius', type=float, default=None,
                        help='Override reach radius. Use 0.16 for reach-16 OOD test.')
    parser.add_argument('--ood', type=str, choices=['reach-16', 'hold-2N'], default=None,
                        help='Convenience preset for reach-distance and force OOD tests.')
    args = parser.parse_args()

    if args.ood == 'reach-16':
        ENV_CONFIG['reach_radius'] = 0.16
        print('*** OOD preset: reach-16 (reach_radius=0.16 m) ***')
    elif args.ood == 'hold-2N':
        ENV_CONFIG['external_force_std'] = 2.0
        print('*** OOD preset: hold-2N (external_force_std=2.0 N) ***')

    if args.external_force_std is not None:
        ENV_CONFIG['external_force_std'] = args.external_force_std
        print(f"*** Hold perturbation force overridden: {args.external_force_std} N ***")

    if args.reach_radius is not None:
        ENV_CONFIG['reach_radius'] = args.reach_radius
        print(f"*** Reach radius overridden: {args.reach_radius} m ***")


    device = torch.device(
        args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))

    print(f"Device: {device}")

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for model_type, model_dir in [('bilateral', args.bilateral_dir),
                                   ('ensemble',  args.ensemble_dir),
                                   ('unilateral', args.unilateral_dir)]:
        if model_dir is None:
            continue
        results = run_type(model_type, model_dir, device)
        if results:
            all_results[model_type] = results
            out_file = out_dir / f'{model_type}_evaluation_{timestamp}.json'
            with open(out_file, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            print(f"\n  -> [{model_type}] {len(results)} results -> {out_file}")

    # Summarise the number of evaluated checkpoints in each model family.
    print(f"\n{'='*60}")
    print("Summary:")
    for mt, res in all_results.items():
        print(f"  {mt}: {len(res)} models processed")
    print(f"{'='*60}")
    print("All done.")


if __name__ == '__main__':
    main()
