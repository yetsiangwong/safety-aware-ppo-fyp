"""Physical lateral-action constraints, independent of traffic risk/rewards."""
from typing import Any
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

MASK_RULE = 'target-lane-boundary-and-reachability-only-v1'
LABELS = {
    'none': 'PPO (v12 rewards, no mask)',
    'posthoc': 'PPO + invalid-action mask (evaluation-only diagnostic)',
    'trained': 'MaskablePPO + invalid-action mask (trained with mask)',
}


def checkpoint_uses_mask(model_path: Path) -> bool:
    metadata = model_path.parent/'masking_metadata.json'
    if not metadata.exists():
        return False
    data = json.loads(metadata.read_text(encoding='utf-8'))
    if data.get('condition') != 'trained':
        return False
    if data.get('mask_rule') != MASK_RULE:
        raise ValueError('Unsupported checkpoint mask rule')
    return True


def physical_lane_mask(env: Any) -> np.ndarray:
    raw = env.unwrapped
    labels = raw.action_type.actions
    if labels != {0: 'LANE_LEFT', 1: 'IDLE', 2: 'LANE_RIGHT', 3: 'FASTER', 4: 'SLOWER'}:
        raise ValueError('Mask experiment requires five-action DiscreteMetaAction')
    # Upstream availability also masks speed limits and uses current lane.
    # Restore longitudinal choices for this lane-only experiment, and align
    # lateral availability to ControlledVehicle.act's target-lane semantics.
    available = set(raw.get_available_actions())
    mask = np.array([i in available for i in range(5)], dtype=bool)
    mask[[1, 3, 4]] = True
    ego = raw.vehicle
    start, end, index = ego.target_lane_index
    network = raw.road.network
    for action, delta in ((0, -1), (2, 1)):
        candidate = index + delta
        mask[action] = bool(
            0 <= candidate < len(network.graph[start][end])
            and network.get_lane((start, end, candidate)).is_reachable_from(ego.position)
        )
    return mask


class PhysicalLaneMask(gym.Wrapper):
    """MaskablePPO queries action_masks during rollout collection and training.

    step is deliberately unchanged; never silently replace an action with IDLE.
    """
    def action_masks(self) -> np.ndarray:
        return physical_lane_mask(self)


def policy_distributions(model, observation, mask, mode):
    if mode not in LABELS:
        raise ValueError(f'Unknown masking mode: {mode}')
    model.policy.set_training_mode(False)
    with torch.no_grad():
        tensor, _ = model.policy.obs_to_tensor(observation)
        original = model.policy.get_distribution(tensor).distribution
        raw_probs = original.probs.detach().clone()
        logits = original.logits.detach().clone()
        if mode == 'trained':
            effective = model.policy.get_distribution(tensor, action_masks=mask).distribution
        elif mode == 'posthoc':
            mask_tensor = torch.as_tensor(mask, dtype=torch.bool, device=logits.device)
            if mask_tensor.shape != logits.shape[-1:] or not bool(mask_tensor.any()):
                raise ValueError('Expected a nonempty five-action mask')
            effective = torch.distributions.Categorical(logits=logits.masked_fill(~mask_tensor, -torch.inf))
        else:
            effective = torch.distributions.Categorical(logits=logits)
        return raw_probs, effective


def select_action(model, observation, env, mode, deterministic=True):
    mask = physical_lane_mask(env)
    raw_probs, effective = policy_distributions(model, observation, mask, mode)
    action = int(effective.probs.argmax(dim=-1).item() if deterministic else effective.sample().item())
    raw_values = raw_probs[0].cpu().tolist()
    probabilities = effective.probs[0].detach().cpu().tolist()
    diagnostics = {'safety/mask_excluded_probability': sum(p for p, allowed in zip(raw_values, mask) if not allowed),
                   'safety/mask_raw_argmax_invalid': not bool(mask[int(np.argmax(raw_values))])}
    for i, label in env.unwrapped.action_type.actions.items():
        diagnostics[f'safety/mask_allowed_{label}'] = bool(mask[i])
        diagnostics[f'safety/raw_probability_{label}'] = raw_values[i]
        diagnostics[f'safety/effective_probability_{label}'] = probabilities[i]
    if mode != 'none' and not mask[action]:
        raise RuntimeError('Selected an excluded action')
    return action, diagnostics
