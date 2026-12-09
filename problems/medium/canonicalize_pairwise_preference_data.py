import itertools


def canonical_preference_pairs(records: list) -> dict:
    """
    Returns a dict with pairs: a list of prompt_id, winner_id, loser_id dictionaries.
    """
    pairs = []
    for record in records:
        prompt_id = record["prompt_id"]
        candidates = sorted(record["candidates"], key=lambda c: c["rank"])
        for winner, loser in itertools.combinations(candidates, 2):
            pairs.append({
                "prompt_id": prompt_id,
                "winner_id": winner["id"],
                "loser_id": loser["id"],
            })

    return {"pairs": pairs}