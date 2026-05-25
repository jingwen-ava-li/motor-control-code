"""
Train and evaluate the Monolithic controller.

A single GRU with hidden size 128 drives all 12 muscle outputs through
a sigmoid readout with multiplicative noise. Training interleaves
reaching and perturbed holding, combines EMA-scaled task losses and
uses truncated backpropagation through time with a length of ten.

The sweep evaluates 16 energy and noise settings across ten seeds.
"""

import torch
import torch.optim as optim
import numpy as np
import json
from pathlib import Path
from datetime import datetime
from itertools import product
import argparse

from torch.utils.tensorboard import SummaryWriter

from tasks import BimanualArms, BimanualCentreOutReaching, BimanualPosturalHolding
from models import UnilateralNetwork
from metrics import SpecializationMetrics as SM


# ===== Configuration =====

BASE_CONFIG = {
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'batch_size': 128,
    'n_epochs': 2000,
    'learning_rate': 0.001,
    'hidden_size': 128,          # Monolithic hidden size.
    'output_size': 12,
    'max_episode_steps': 50,
    'tbptt_k': 10,
    'lambda_holding': 0.1,
    'variance_weight': 10.0,
    'hold_duration_ms': 400,
    'external_force_std': 0.5,
    'timestep': 0.01,
    'reach_radius': 0.08,
    # Stop after a prolonged absence of endpoint-error reduction.
    'early_stop_start': 1000,
    'early_stop_patience': 300,
    'early_stop_min_delta': 0.0005,
}

SWEEP_PARAMS = {
    'lambda_energy': [0.0, 1e-4, 1e-3, 1e-2],
    'noise_gain':    [0.0, 0.05, 0.1, 0.2],
}

# Thresholds used for success evaluation.
REACH_THRESHOLDS = [(0.020, 'r20')]
HOLD_VAR_THRESHOLDS = [(2.5e-5, 'h2p5e5')]
BOTH_SUCCESS_COMBOS = [(0.020, 2.5e-5, 'r20_h2p5e5')]

# The sweep uses ten predefined random seeds.
SEED_POOL = list(range(10))


# ===== Evaluation utilities =====

def pad_reach_obs(obs_reach, target_dim=48):
    """
    Add zero holding-phase indicators to a 46-feature reach observation.
    """
    batch_size = obs_reach.shape[0]
    device = obs_reach.device
    left_arm     = obs_reach[:, :21]
    right_arm    = obs_reach[:, 21:42]
    coordination = obs_reach[:, 42:46]
    hold_ind = torch.zeros(batch_size, 1, device=device)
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


# ===== Intact evaluation =====

def run_eval(model, env_reach, env_hold, device, batch_size=128, max_steps=50,
             input_size=48):
    """Evaluate intact reaching and holding for the Monolithic controller."""
    model.eval()

    # Evaluate reaching on the active hand assigned to each half-batch.
    with torch.no_grad():
        half_batch = batch_size // 2
        obs, info = env_reach.reset(batch_size=batch_size)

        reach_targets_left  = env_reach.targets_left.clone()
        reach_targets_right = env_reach.targets_right.clone()
        reach_targets_right[:half_batch] = info['start_pos_right'][:half_batch].clone()
        reach_targets_left[half_batch:]  = info['start_pos_left'][half_batch:].clone()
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

        reach_pos_left,  reach_pos_right  = [], []
        reach_vel_left,  reach_vel_right  = [], []
        reach_errors_left, reach_errors_right = [], []
        reach_actions = []

        for step in range(max_steps):
            if obs.shape[-1] < input_size:
                obs_input = pad_reach_obs(obs, input_size).unsqueeze(1)
            else:
                obs_input = obs.unsqueeze(1)

            result = model(obs_input, hidden_state=hidden_state)
            action = result[0].squeeze(1)
            hidden_states = result[1]
            hidden_state  = (hidden_states[0][:, -1, :], hidden_states[1][:, -1, :])

            action_clamped = action.clamp(0.0, 1.0)
            reach_actions.append(action_clamped)
            obs, _, _, _, info = env_reach.step(action_clamped)

            pos_l = info['pos_world_left']
            pos_r = info['pos_world_right']
            vel_l = info['states_left']['cartesian'][:, 2:4]
            vel_r = info['states_right']['cartesian'][:, 2:4]

            reach_pos_left.append(pos_l)
            reach_pos_right.append(pos_r)
            reach_vel_left.append(vel_l)
            reach_vel_right.append(vel_r)
            reach_errors_left.append(torch.norm(pos_l - targets_left,  dim=-1))
            reach_errors_right.append(torch.norm(pos_r - targets_right, dim=-1))

        active_reach_err_l = select_half_batch(reach_errors_left[-1], half_batch, 'left')
        active_reach_err_r = select_half_batch(reach_errors_right[-1], half_batch, 'right')
        final_err_l = active_reach_err_l.mean().item()
        final_err_r = active_reach_err_r.mean().item()

        r_pos_l = torch.stack(reach_pos_left,  dim=0)
        r_pos_r = torch.stack(reach_pos_right, dim=0)
        err_traj_left  = SM.compute_trajectory_error(
            select_half_batch(r_pos_l, half_batch, 'left', batch_dim=1),
            select_half_batch(starts_left, half_batch, 'left'),
            select_half_batch(targets_left, half_batch, 'left'),
        )
        err_traj_right = SM.compute_trajectory_error(
            select_half_batch(r_pos_r, half_batch, 'right', batch_dim=1),
            select_half_batch(starts_right, half_batch, 'right'),
            select_half_batch(targets_right, half_batch, 'right'),
        )

        r_vel_l = torch.stack(reach_vel_left,  dim=0)
        r_vel_r = torch.stack(reach_vel_right, dim=0)
        var_move_left  = SM.compute_velocity_variance(select_half_batch(r_vel_l, half_batch, 'left', batch_dim=1), k=0.1)
        var_move_right = SM.compute_velocity_variance(select_half_batch(r_vel_r, half_batch, 'right', batch_dim=1), k=0.1)

        reach_energy_cost = SM.compute_energy_cost(torch.stack(reach_actions, dim=0))

    # Evaluate holding under unilateral perturbation.
    with torch.no_grad():
        obs, info = env_hold.reset(batch_size=batch_size)
        env_hold.set_current_targets(
            targets_left  = info['start_pos_left'].clone(),
            targets_right = info['start_pos_right'].clone()
        )
        targets_left_h  = env_hold.current_targets_left
        targets_right_h = env_hold.current_targets_right

        hidden_state = None
        model.reset_buffers(batch_size)

        hold_errors_left, hold_errors_right = [], []
        hold_pos_left,    hold_pos_right    = [], []
        all_actions = []

        for step in range(max_steps):
            obs_input = obs.unsqueeze(1)
            result = model(obs_input, hidden_state=hidden_state)
            action = result[0].squeeze(1)
            hidden_states = result[1]
            hidden_state  = (hidden_states[0][:, -1, :], hidden_states[1][:, -1, :])

            action_clamped = action.clamp(0.0, 1.0)
            all_actions.append(action_clamped)
            obs, _, _, _, info = env_hold.step(
                action_clamped,
                perturbation_mask=build_hold_perturbation_mask(batch_size, device),
            )

            pos_left  = info['pos_world_left']
            pos_right = info['pos_world_right']
            hold_pos_left.append(pos_left)
            hold_pos_right.append(pos_right)
            hold_errors_left.append(torch.norm(pos_left  - targets_left_h,  dim=-1))
            hold_errors_right.append(torch.norm(pos_right - targets_right_h, dim=-1))

        hold_err_l = select_half_batch(torch.stack(hold_errors_left, dim=0), half_batch, 'left', batch_dim=1).mean().item()
        hold_err_r = select_half_batch(torch.stack(hold_errors_right, dim=0), half_batch, 'right', batch_dim=1).mean().item()

        positions_l    = torch.stack(hold_pos_left,  dim=0)
        positions_r    = torch.stack(hold_pos_right, dim=0)
        actions_tensor = torch.stack(all_actions,    dim=0)

        positions_l_active = select_half_batch(positions_l, half_batch, 'left', batch_dim=1)
        positions_r_active = select_half_batch(positions_r, half_batch, 'right', batch_dim=1)
        var_hold_left  = SM.compute_holding_variance(positions_l_active)
        var_hold_right = SM.compute_holding_variance(positions_r_active)
        hold_energy_cost = SM.compute_energy_cost(actions_tensor)
        energy_cost    = reach_energy_cost + hold_energy_cost
        cci_metrics    = SM.compute_cocontraction_index(actions_tensor)

        var_l = positions_l_active.var(dim=0).sum(dim=-1)
        var_r = positions_r_active.var(dim=0).sum(dim=-1)

    # Success rates follow the active-hand and disturbed-hand assignment.
    success_rates = {}
    for r_thresh, r_label in REACH_THRESHOLDS:
        ok_first  = (reach_errors_left[-1][:half_batch]  < r_thresh)
        ok_second = (reach_errors_right[-1][half_batch:] < r_thresh)
        success_rates[f'reach_success_{r_label}'] = \
            torch.cat([ok_first, ok_second]).float().mean().item()

    for h_thresh, h_label in HOLD_VAR_THRESHOLDS:
        ok_l = (var_l < h_thresh)
        ok_r = (var_r < h_thresh)
        success_rates[f'hold_success_{h_label}'] = \
            ((ok_l.float() + ok_r.float()) / 2.0).mean().item()

    for r_thresh, h_thresh, combo_label in BOTH_SUCCESS_COMBOS:
        p_reach_l = (reach_errors_left[-1][:half_batch]  < r_thresh).float().mean().item()
        p_reach_r = (reach_errors_right[-1][half_batch:] < r_thresh).float().mean().item()
        p_hold_l  = (var_l < h_thresh).float().mean().item()
        p_hold_r  = (var_r < h_thresh).float().mean().item()
        success_rates[f'both_success_{combo_label}'] = (p_reach_l * p_hold_r + p_reach_r * p_hold_l) / 2.0

    # Aggregate intact fields use the result schema shared across models.
    Final_err_int     = (final_err_l + final_err_r) / 2.0
    Err_traj_int      = (err_traj_left  + err_traj_right) / 2.0
    Var_move_int      = (var_move_left  + var_move_right) / 2.0
    Var_hold_int      = (var_hold_left  + var_hold_right) / 2.0

    return {
        'Final_err_int':      Final_err_int,
        'final_err_left':     final_err_l,
        'final_err_right':    final_err_r,
        'hold_err_left':      hold_err_l,
        'hold_err_right':     hold_err_r,
        'Err_traj_int':       Err_traj_int,
        'Var_move_int':       Var_move_int,
        'Var_hold_int':       Var_hold_int,
        'Ene_int':            energy_cost,
        'Ene_reach':          reach_energy_cost,
        'Ene_hold':           hold_energy_cost,
        'CCI':                cci_metrics['CCI'],
        'CCI_left':           cci_metrics['CCI_left'],
        'CCI_right':          cci_metrics['CCI_right'],
        **success_rates,
    }


# ===== Training for one hyperparameter setting =====

def train_single_config(config, save_dir, writer):
    """Train one Monolithic controller with interleaved task batches.

    One epoch produces both task losses, normalises them with running
    scales and applies one optimiser update.
    """
    device     = torch.device(config['device']) if isinstance(config['device'], str) else config['device']
    batch_size = config['batch_size']
    half_batch = batch_size // 2
    max_steps  = config['max_episode_steps']

    # Reach and hold rollouts maintain independent physical environments.
    bimanual_arms_reach = BimanualArms(timestep=config['timestep'])
    env_reach = BimanualCentreOutReaching(
        bimanual_arms = bimanual_arms_reach,
        device        = device,
        reach_radius  = config['reach_radius'],
        timestep      = config['timestep'],
    )

    bimanual_arms_hold = BimanualArms(timestep=config['timestep'])
    env_hold = BimanualPosturalHolding(
        bimanual_arms      = bimanual_arms_hold,
        device             = device,
        hold_duration_ms   = config['hold_duration_ms'],
        external_force_std = config['external_force_std'],
        timestep           = config['timestep'],
    )

    input_size = env_hold.obs_dim_total   # 48

    # Instantiate the Monolithic recurrent controller.
    model = UnilateralNetwork(
        input_dim  = input_size,
        output_dim = config['output_size'],
        hidden_size = config['hidden_size'],
        noise_gain  = config['noise_gain'],
        device      = device,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])

    reach_scale = 1.0
    hold_scale  = 1.0

    early_stop_start    = config.get('early_stop_start',    1000)
    early_stop_patience = config.get('early_stop_patience', 300)
    early_stop_min_delta = config.get('early_stop_min_delta', 0.0005)
    best_val_error      = float('inf')
    epochs_without_improvement = 0

    for epoch in range(config['n_epochs']):
        model.train()
        optimizer.zero_grad()

        # Reaching phase.
        obs_r, info_r = env_reach.reset(batch_size=batch_size)

        reach_targets_left  = env_reach.targets_left.clone()
        reach_targets_right = env_reach.targets_right.clone()
        reach_targets_right[:half_batch] = info_r['start_pos_right'][:half_batch].clone()
        reach_targets_left[half_batch:]  = info_r['start_pos_left'][half_batch:].clone()

        env_reach.set_current_targets(
            targets_left  = reach_targets_left,
            targets_right = reach_targets_right,
        )
        r_targets_left  = env_reach.current_targets_left.clone()
        r_targets_right = env_reach.current_targets_right.clone()

        r_all_actions      = []
        r_all_errors_left  = []
        r_all_errors_right = []

        hidden_state = None
        model.reset_buffers(batch_size)
        obs = obs_r

        for step in range(max_steps):
            if obs.shape[-1] < input_size:
                obs_input = pad_reach_obs(obs, input_size).unsqueeze(1)
            else:
                obs_input = obs.unsqueeze(1)

            result = model(obs_input, hidden_state=hidden_state)
            action = result[0].squeeze(1)
            hidden_states = result[1]

            if (step + 1) % config['tbptt_k'] == 0:
                hidden_state = (hidden_states[0][:, -1, :].detach(),
                               hidden_states[1][:, -1, :].detach())
            else:
                hidden_state = (hidden_states[0][:, -1, :],
                               hidden_states[1][:, -1, :])

            action_clamped = action.clamp(0.0, 1.0)
            r_all_actions.append(action_clamped)
            obs, _, terminated, truncated, info = env_reach.step(action_clamped)

            r_all_errors_left.append(torch.norm(info['pos_world_left']  - r_targets_left,  dim=-1))
            r_all_errors_right.append(torch.norm(info['pos_world_right'] - r_targets_right, dim=-1))

            if (terminated.any() if hasattr(terminated, 'any') else terminated) or \
               (truncated.any()  if hasattr(truncated,  'any') else truncated):
                break

        r_errors_l = torch.stack(r_all_errors_left,  dim=0)
        r_errors_r = torch.stack(r_all_errors_right, dim=0)
        r_actions  = torch.stack(r_all_actions,       dim=0)

        r_weight_left  = torch.ones(batch_size, device=device)
        r_weight_right = torch.ones(batch_size, device=device)
        r_weight_right[:half_batch] = config['lambda_holding']
        r_weight_left[half_batch:]  = config['lambda_holding']

        reach_traj_loss = (r_errors_l.mean(dim=0) * r_weight_left).mean() + \
                          (r_errors_r.mean(dim=0) * r_weight_right).mean()
        reach_energy    = r_actions.pow(2).mean()
        reach_loss      = reach_traj_loss + config['lambda_energy'] * reach_energy

        # Holding phase.
        obs_h, info_h = env_hold.reset(batch_size=batch_size)

        hold_targets_left  = info_h['start_pos_left'].clone()
        hold_targets_right = info_h['start_pos_right'].clone()
        env_hold.set_current_targets(
            targets_left  = hold_targets_left,
            targets_right = hold_targets_right,
        )
        h_targets_left  = env_hold.current_targets_left.clone()
        h_targets_right = env_hold.current_targets_right.clone()

        h_all_actions      = []
        h_all_errors_left  = []
        h_all_errors_right = []
        h_all_pos_left     = []
        h_all_pos_right    = []

        hidden_state = None
        model.reset_buffers(batch_size)
        obs = obs_h

        for step in range(max_steps):
            obs_input = obs.unsqueeze(1)
            result = model(obs_input, hidden_state=hidden_state)
            action = result[0].squeeze(1)
            hidden_states = result[1]

            if (step + 1) % config['tbptt_k'] == 0:
                hidden_state = (hidden_states[0][:, -1, :].detach(),
                               hidden_states[1][:, -1, :].detach())
            else:
                hidden_state = (hidden_states[0][:, -1, :],
                               hidden_states[1][:, -1, :])

            action_clamped = action.clamp(0.0, 1.0)
            h_all_actions.append(action_clamped)
            obs, _, terminated, truncated, info = env_hold.step(
                action_clamped,
                perturbation_mask=build_hold_perturbation_mask(batch_size, device),
            )

            pos_left  = info['pos_world_left']
            pos_right = info['pos_world_right']
            h_all_pos_left.append(pos_left)
            h_all_pos_right.append(pos_right)
            h_all_errors_left.append(torch.norm(pos_left  - h_targets_left,  dim=-1))
            h_all_errors_right.append(torch.norm(pos_right - h_targets_right, dim=-1))

            if (terminated.any() if hasattr(terminated, 'any') else terminated) or \
               (truncated.any()  if hasattr(truncated,  'any') else truncated):
                break

        h_errors_l = torch.stack(h_all_errors_left,  dim=0)
        h_errors_r = torch.stack(h_all_errors_right, dim=0)
        h_actions  = torch.stack(h_all_actions,       dim=0)

        h_weight_left  = torch.ones(batch_size, device=device)
        h_weight_right = torch.ones(batch_size, device=device)
        h_weight_right[:half_batch] = config['lambda_holding']
        h_weight_left[half_batch:]  = config['lambda_holding']

        hold_traj_loss = (h_errors_l.mean(dim=0) * h_weight_left).mean() + \
                         (h_errors_r.mean(dim=0) * h_weight_right).mean()

        if len(h_all_pos_left) >= 2:
            pos_l = torch.stack(h_all_pos_left,  dim=0)
            pos_r = torch.stack(h_all_pos_right, dim=0)
            variance_loss = (pos_l.var(dim=0).sum(dim=-1).mean() +
                             pos_r.var(dim=0).sum(dim=-1).mean()) / 2
        else:
            variance_loss = torch.tensor(0.0, device=device, requires_grad=True)

        hold_energy = h_actions.pow(2).mean()
        hold_loss   = hold_traj_loss + config['variance_weight'] * variance_loss + \
                      config['lambda_energy'] * hold_energy

        # Update parameters once from both task objectives.
        reach_scale = 1.0 if epoch == 0 else 0.99 * reach_scale + 0.01 * reach_loss.detach().item()
        hold_scale  = 1.0 if epoch == 0 else 0.99 * hold_scale  + 0.01 * hold_loss.detach().item()
        total_loss  = reach_loss / (reach_scale + 1e-6) + hold_loss / (hold_scale + 1e-6)

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # Compute endpoint summaries for monitoring and stopping.
        final_err_l = (
            select_half_batch(r_errors_l[-1], half_batch, 'left').mean().item()
            + select_half_batch(h_errors_l[-1], half_batch, 'left').mean().item()
        ) / 2
        final_err_r = (
            select_half_batch(r_errors_r[-1], half_batch, 'right').mean().item()
            + select_half_batch(h_errors_r[-1], half_batch, 'right').mean().item()
        ) / 2

        # Write compact optimisation traces periodically.
        if epoch % 200 == 0:
            writer.add_scalar('Loss/total', total_loss.item(), epoch)
            writer.add_scalar('Loss/reach', reach_loss.item(), epoch)
            writer.add_scalar('Loss/hold',  hold_loss.item(),  epoch)
            writer.add_scalars('Error', {
                'left':  final_err_l * 100,
                'right': final_err_r * 100,
            }, epoch)
            writer.add_scalar('Variance', variance_loss.item() * 1e6, epoch)
            writer.add_scalar('Energy',   hold_energy.item(),         epoch)

            # Print objective components for training monitoring.
            if epoch % 100 == 0:
                print(f"    [loss components] epoch {epoch}: "
                  f"reach_traj={reach_traj_loss.item():.4f} reach_energy={reach_energy.item():.4f} | "
                  f"hold_traj={hold_traj_loss.item():.4f} hold_energy={hold_energy.item():.4f}")

        # Print periodic training progress.
        if epoch % 500 == 0 and epoch > 0:
            print(f"  Epoch {epoch}: Loss={total_loss.item():.4f}, "
                  f"Reach={reach_loss.item():.4f}, Hold={hold_loss.item():.4f}, "
                  f"ErrL={final_err_l*100:.2f}cm, ErrR={final_err_r*100:.2f}cm, "
                  f"Var={variance_loss.item()*1e6:.3f}mm^2")

        # Stop after a prolonged absence of endpoint-error reduction.
        if epoch >= early_stop_start:
            val_error = (final_err_l + final_err_r) / 2
            if val_error < best_val_error - early_stop_min_delta:
                best_val_error = val_error
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if epochs_without_improvement >= early_stop_patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    # Evaluate the trained controller after optimisation.
    model.eval()
    eval_results = run_eval(model, env_reach, env_hold, device,
                            batch_size=batch_size, max_steps=max_steps,
                            input_size=input_size)

    result = {
        '_model': model,

        # Store intact metrics with the shared result schema.
        'Final_err_int':      eval_results['Final_err_int'],
        'final_err_left':     eval_results['final_err_left'],
        'final_err_right':    eval_results['final_err_right'],
        'hold_err_left':      eval_results['hold_err_left'],
        'hold_err_right':     eval_results['hold_err_right'],
        'Err_traj_int':       eval_results['Err_traj_int'],
        'Var_move_int':       eval_results['Var_move_int'],
        'Var_hold_int':       eval_results['Var_hold_int'],
        'Ene_int':            eval_results['Ene_int'],
        'Ene_reach':          eval_results['Ene_reach'],
        'Ene_hold':           eval_results['Ene_hold'],
        'CCI':                eval_results['CCI'],
        'CCI_left':           eval_results['CCI_left'],
        'CCI_right':          eval_results['CCI_right'],
        # Store success rates with the shared result schema.
        **{k: eval_results[k] for k in eval_results if 'success_' in k},
    }

    return result


# ===== Result serialisation =====

def save_incremental_results(all_results, save_dir, exp_folder, part_idx, timestamp):
    """Write the Monolithic evaluation metrics collected so far."""
    if len(all_results) == 0:
        return

    out_file = save_dir / exp_folder / 'sweep' / f'sweep_part{part_idx}_{timestamp}.json'
    out_file.parent.mkdir(parents=True, exist_ok=True)

    serializable = []
    for r in all_results:
        sr = {
            'config':              r['config'],
            'seed':                r['seed'],
            # Store intact metrics with the shared result schema.
            'Final_err_int':      r.get('Final_err_int',      0),
            'final_err_left':     r.get('final_err_left',     0),
            'final_err_right':    r.get('final_err_right',    0),
            'Err_traj_int':       r.get('Err_traj_int',       0),
            'Var_move_int':       r.get('Var_move_int',       0),
            'Var_hold_int':       r.get('Var_hold_int',       0),
            'Hold_err_int':       (r.get('hold_err_left', 0) + r.get('hold_err_right', 0)) / 2,
            'hold_err_left':      r.get('hold_err_left',      0),
            'hold_err_right':     r.get('hold_err_right',     0),
            'Ene_int':            r.get('Ene_int',            0),
            'Ene_reach':          r.get('Ene_reach',          0),
            'Ene_hold':           r.get('Ene_hold',           0),
            'CCI':                r.get('CCI',                0),
            'CCI_left':           r.get('CCI_left',           0),
            'CCI_right':          r.get('CCI_right',          0),
            # Success rates
            **{k: r.get(k, 0.0) for k in r if 'success_' in k},
        }
        serializable.append(sr)

    with open(out_file, 'w') as f:
        json.dump(serializable, f, indent=2)

    print(f"  -> Saved: {len(all_results)} runs -> {out_file.name}")


# ===== Hyperparameter sweep =====

def run_sweep(n_seeds=10, part_idx=0, total_parts=1, exp_name=None):
    """Train the full Monolithic grid across the selected seeds."""
    save_dir  = Path('results_unilateral')
    save_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    if n_seeds < 1 or n_seeds > len(SEED_POOL):
        raise ValueError(f"n_seeds must be in [1, {len(SEED_POOL)}], got {n_seeds}")
    selected_seeds = SEED_POOL[:n_seeds]

    if exp_name is None:
        exp_folder = f'full_{timestamp}'
    else:
        exp_folder = exp_name

    param_names  = list(SWEEP_PARAMS.keys())
    param_values = list(SWEEP_PARAMS.values())
    all_combinations = list(product(*param_values))

    # Split configurations across optional distributed workers.
    if total_parts > 1:
        import math
        chunk_size = math.ceil(len(all_combinations) / total_parts)
        start_idx  = part_idx * chunk_size
        end_idx    = min((part_idx + 1) * chunk_size, len(all_combinations))
        all_combinations = all_combinations[start_idx:end_idx]
        print(f"=== [PARTITION] Part {part_idx+1}/{total_parts}: {start_idx} to {end_idx} ===")

    print("=" * 70)
    print("=== Monolithic Multi-Task Sweep ===")
    print("=" * 70)
    print(f"Parameters: {param_names}")
    print(f"Combinations: {len(all_combinations)}")
    print(f"Seeds per config: {len(selected_seeds)} ({selected_seeds})")
    print(f"Total runs: {len(all_combinations) * len(selected_seeds)}")
    print(f"Hidden size: {BASE_CONFIG['hidden_size']}")
    print()

    all_results = []

    for combo in all_combinations:
        config = BASE_CONFIG.copy()
        for name, value in zip(param_names, combo):
            config[name] = value


        config_str = f"l={config['lambda_energy']}_k={config['noise_gain']}"

        print(f"\n{'='*50}")
        print(f"Config: {config_str}")
        print(f"{'='*50}")

        for seed_idx, seed in enumerate(selected_seeds, start=1):
            log_dir     = save_dir / exp_folder / 'tensorboard' / f'{config_str}_seed{seed}'
            marker_file = log_dir / 'FINISHED'

            if log_dir.exists() and marker_file.exists():
                print(f"  Seed {seed} ({seed_idx}/{len(selected_seeds)}) [SKIPPING - Already Finished]")
                continue

            if log_dir.exists():
                print(f"  Seed {seed} ({seed_idx}/{len(selected_seeds)}) [RESUMING - Overwriting...]")

            print(f"\n  Seed {seed} ({seed_idx}/{len(selected_seeds)})")

            torch.manual_seed(seed)
            np.random.seed(seed)

            Path(log_dir).mkdir(parents=True, exist_ok=True)
            writer = SummaryWriter(log_dir)
            writer.add_text('config', json.dumps(config, indent=2))
            print(f"  [TensorBoard] log_dir={log_dir}")

            try:
                result = train_single_config(config, save_dir, writer)
                result['config'] = config.copy()
                result['seed']   = seed

                final_err = result['Final_err_int']

                # Save the trained controller checkpoint.
                if '_model' in result:
                    model_save_dir = save_dir / exp_folder / 'models'
                    model_save_dir.mkdir(parents=True, exist_ok=True)

                    model_filename = f'UNI_{config_str}_seed{seed}_err{final_err:.3f}.pth'
                    torch.save(result['_model'].state_dict(),
                               model_save_dir / model_filename)
                    print(f"  -> Saved model: {model_filename}")
                    del result['_model']

                all_results.append(result)
                print(f"  -> Final_err={final_err*100:.2f}cm, "
                      f"Var_hold={result['Var_hold_int']*1e6:.3f}mm^2")

                marker_file.parent.mkdir(parents=True, exist_ok=True)
                marker_file.touch()

            except Exception as e:
                import traceback
                print(f"  x Error: {e}")
                traceback.print_exc()

            writer.close()
            save_incremental_results(all_results, save_dir, exp_folder, part_idx, timestamp)

    print(f"\n{'='*70}")
    print(f"=== Sweep Complete: {len(all_results)} runs ===")
    print(f"{'='*70}")


# ===== Command-line interface =====

def main():
    """Parse sweep options and launch Monolithic training runs."""
    parser = argparse.ArgumentParser(description='Monolithic Multi-Task Sweep')
    parser.add_argument('--seeds',  type=int, default=10,
                        help='Seeds per config (uses first N of [0-9])')
    parser.add_argument('--part',   type=int, default=0,
                        help='Partition index for distributed run')
    parser.add_argument('--total',  type=int, default=1,
                        help='Total partitions')
    parser.add_argument('--device', type=str, default=None,
                        help='Device: cuda or cpu')
    parser.add_argument('--exp-name', type=str, default=None,
                        help='Output run folder name')

    args = parser.parse_args()

    if args.device:
        BASE_CONFIG['device'] = args.device

    run_sweep(
        n_seeds     = args.seeds,
        part_idx    = args.part,
        total_parts = args.total,
        exp_name    = args.exp_name,
    )


if __name__ == '__main__':
    main()
