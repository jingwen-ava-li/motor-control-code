from typing import Dict

import numpy as np
import torch


class SpecializationMetrics:
    """Compute performance, actuation and asymmetry measurements."""

    TAU_REACH = 0.02
    TAU_HOLD = 0.005

    @staticmethod
    def compute_contralateral_index(
        c_l: torch.Tensor, c_r: torch.Tensor, n_muscles_per_arm: int = 6
    ) -> Dict[str, torch.Tensor]:
        """Compute the contribution-based contralaterality index (CI)."""
        if c_l.dim() == 2:
            c_l = c_l.unsqueeze(1)
            c_r = c_r.unsqueeze(1)

        eps = 1e-8
        left_idx = list(range(n_muscles_per_arm))
        right_idx = list(range(n_muscles_per_arm, c_l.shape[-1]))

        c_l_to_left = torch.abs(c_l[..., left_idx]).mean()
        c_l_to_right = torch.abs(c_l[..., right_idx]).mean()
        c_r_to_left = torch.abs(c_r[..., left_idx]).mean()
        c_r_to_right = torch.abs(c_r[..., right_idx]).mean()

        ci_left = (c_l_to_right - c_l_to_left) / (c_l_to_right + c_l_to_left + eps)
        ci_right = (c_r_to_left - c_r_to_right) / (c_r_to_left + c_r_to_right + eps)
        ci_total = (ci_left + ci_right) / 2
        return {
            "contralateral_index_left": ci_left,
            "contralateral_index_right": ci_right,
            "contralateral_index_total": ci_total,
        }

    @staticmethod
    def compute_specialization_summary(
        model, c_l_tensor: torch.Tensor, c_r_tensor: torch.Tensor
    ) -> Dict[str, float]:
        """Return the CI fields saved by sweep scripts."""
        del model
        metrics = SpecializationMetrics.compute_contralateral_index(c_l_tensor, c_r_tensor)
        return {"contralateral_index": metrics["contralateral_index_total"].item()}

    @staticmethod
    def compute_cocontraction_index(
        actions: torch.Tensor, muscle_pairs: list = None, n_muscles_per_arm: int = 6
    ) -> Dict[str, float]:
        """Compute CCI across antagonist muscle pairs, time, and trials."""
        if actions.dim() == 2:
            actions = actions.unsqueeze(0)
        if actions.shape[1] < actions.shape[0]:
            actions = actions.transpose(0, 1)

        n_muscles_total = actions.shape[-1]
        if muscle_pairs is None:
            if n_muscles_total == 2 * n_muscles_per_arm:
                muscle_pairs = [
                    (offset + i, offset + i + 1)
                    for offset in (0, n_muscles_per_arm)
                    for i in range(0, n_muscles_per_arm, 2)
                ]
            else:
                muscle_pairs = [(i, i + 1) for i in range(0, n_muscles_total, 2)]

        per_pair = []
        for idx1, idx2 in muscle_pairs:
            a1 = actions[..., idx1]
            a2 = actions[..., idx2]
            per_pair.append((2.0 * torch.minimum(a1, a2) / (a1 + a2 + 1e-8)).mean().item())

        cci_total = float(np.mean(per_pair)) if per_pair else 0.0
        n_pairs_per_arm = n_muscles_per_arm // 2
        if n_muscles_total == 2 * n_muscles_per_arm:
            cci_left = float(np.mean(per_pair[:n_pairs_per_arm]))
            cci_right = float(np.mean(per_pair[n_pairs_per_arm:]))
        else:
            cci_left = cci_right = cci_total
        return {"CCI": cci_total, "CCI_left": cci_left, "CCI_right": cci_right}

    @staticmethod
    def compute_velocity_variance(velocities: torch.Tensor, k: float = 1.0) -> float:
        """Compute scaled velocity variance during reaching."""
        if velocities.size(0) < 2:
            return 0.0
        return k * velocities.var(dim=0).sum(dim=-1).mean().item()

    @staticmethod
    def compute_trajectory_error(
        positions: torch.Tensor, starts: torch.Tensor, targets: torch.Tensor
    ) -> float:
        """Compute mean perpendicular deviation from the straight reach path."""
        direction = targets - starts
        direction = direction / (torch.norm(direction, dim=-1, keepdim=True) + 1e-8)
        offset = positions - starts.unsqueeze(0)
        deviation = offset[..., 0] * direction[..., 1] - offset[..., 1] * direction[..., 0]
        return torch.abs(deviation).mean().item()

    @staticmethod
    def compute_holding_variance(positions: torch.Tensor) -> float:
        """Compute endpoint-position variance during holding."""
        if positions.size(0) < 2:
            return 0.0
        return positions.var(dim=0).sum(dim=-1).mean().item()

    @staticmethod
    def compute_energy_cost(actions: torch.Tensor) -> float:
        """Compute evaluation energy: summed over muscles, averaged over time/trials."""
        return actions.pow(2).sum(dim=-1).mean().item()

    @staticmethod
    def compute_ddi(
        intact_left: float,
        intact_right: float,
        lesion_l_left: float,
        lesion_l_right: float,
        lesion_r_left: float,
        lesion_r_right: float,
    ) -> dict:
        """Compute the double-dissociation index (DDI)."""
        contra_l = lesion_l_right - intact_right
        ipsi_l = lesion_l_left - intact_left
        contra_r = lesion_r_left - intact_left
        ipsi_r = lesion_r_right - intact_right
        ddi_l = (contra_l - ipsi_l) / (abs(contra_l) + abs(ipsi_l) + 1e-8)
        ddi_r = (contra_r - ipsi_r) / (abs(contra_r) + abs(ipsi_r) + 1e-8)
        return {"left_hem": ddi_l, "right_hem": ddi_r, "average": (ddi_l + ddi_r) / 2}

    @staticmethod
    def assemble_sweep_results(
        final_ddi: dict,
        final_specialization: dict,
        lesion_results: dict,
    ) -> dict:
        """Assemble evaluation outputs for a trained two-module controller."""
        intact = lesion_results["intact"]

        def avg(condition, key):
            """Average a paired metric across the two arms."""
            return (condition[f"{key}_left"] + condition[f"{key}_right"]) / 2.0

        result = {
            "Final_err_int": avg(intact, "final_err"),
            "final_err_left": intact["final_err_left"],
            "final_err_right": intact["final_err_right"],
            "Err_traj_int": avg(intact, "err_traj"),
            "Var_move_int": avg(intact, "var_move"),
            "Var_hold_int": avg(intact, "var_hold"),
            "Hold_err_int": avg(intact, "hold_err"),
            "hold_err_left": intact["hold_err_left"],
            "hold_err_right": intact["hold_err_right"],
            "DDI": final_ddi["average"],
            "CI": final_specialization["contralateral_index"],
            "Ene_int": intact["energy_cost"],
            "Ene_reach": intact["ene_reach"],
            "Ene_hold": intact["ene_hold"],
            "CCI": intact["CCI"],
            "CCI_left": intact["CCI_left"],
            "CCI_right": intact["CCI_right"],
        }
        result.update({k: v for k, v in intact.items() if "success_" in k})
        return result
