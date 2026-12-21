from collections import Counter


def merge_most_frequent(ids: list, new_id: int) -> tuple:
    """
    Returns (pair, new_ids): the most frequent neighbouring pair and the list with it merged.
    """
    pairs = list(zip(ids, ids[1:]))
    counts = Counter(pairs)
    best_count = max(counts.values())
    for pair in pairs:
        if counts[pair] == best_count:
            best_pair = pair
            break

    result = []
    i = 0
    n = len(ids)
    while i < n:
        if i + 1 < n and (ids[i], ids[i + 1]) == best_pair:
            result.append(new_id)
            i += 2
        else:
            result.append(ids[i])
            i += 1

    return (best_pair, result)