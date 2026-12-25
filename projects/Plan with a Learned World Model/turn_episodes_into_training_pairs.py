import torch


def make_targets(states: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor, lengths: torch.Tensor) -> dict:
    """
    Returns the model inputs (state and action) and targets (change in state and reward) for every real step.
    """
    states = states.to(torch.float32)
    actions = actions.to(torch.float32)
    rewards = rewards.to(torch.float32)
    lengths = lengths.to(torch.int64)

    E, T, d = states.shape
    k = actions.shape[2]

    step_idx = torch.arange(T - 1, device=states.device).unsqueeze(0)
    mask = step_idx < lengths.unsqueeze(1)

    state_cur = states[:, :-1, :]
    state_next = states[:, 1:, :]
    act = actions
    rew = rewards.unsqueeze(-1)

    inputs_all = torch.cat([state_cur, act], dim=-1)
    state_diff = state_next - state_cur
    targets_all = torch.cat([state_diff, rew], dim=-1)

    inputs_flat = inputs_all[mask]
    targets_flat = targets_all[mask]

    return {
        "inputs": inputs_flat.to(torch.float32),
        "targets": targets_flat.to(torch.float32),
    }