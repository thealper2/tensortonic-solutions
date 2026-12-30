from collections import defaultdict


def point_in_time_join(events: list, feature_rows: list, ttl: int) -> list:
    """
    Returns one dictionary per event with the feature value that was known at that time.
    """
    rows_by_entity = defaultdict(list)
    for row in feature_rows:
        rows_by_entity[row["entity_id"]].append(row)
    for entity in rows_by_entity:
        rows_by_entity[entity].sort(key=lambda r: r["timestamp"])

    result = []
    for event in events:
        eid = event["entity_id"]
        ts = event["timestamp"]
        best = None
        for row in rows_by_entity.get(eid, []):
            if row["timestamp"] <= ts and ts - row["timestamp"] <= ttl:
                if best is None or row["timestamp"] > best["timestamp"]:
                    best = row
            elif row["timestamp"] > ts:
                break
        result.append({
            "entity_id": eid,
            "timestamp": ts,
            "value": best["value"] if best is not None else None,
        })
    return result