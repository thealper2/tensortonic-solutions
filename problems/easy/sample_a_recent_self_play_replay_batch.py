import copy

def sample_recent_replay_batch(
    games: list | tuple,
    window_size: int,
    position_indices: list | tuple,
) -> tuple[list, int]:
    """
    Returns independent sampled records and the eligible position count.
    """
    if window_size >= len(games):
        window = games
    else:
        window = games[len(games) - window_size:] if window_size > 0 else []

    pool = []
    for game in window:
        for record in game:
            pool.append(record)

    eligible_count = len(pool)

    selected = [copy.deepcopy(pool[i]) for i in position_indices]

    return selected, eligible_count