def kv_prefix_trie(cached_sequences: list, requests: list) -> dict:
    """
    Returns a dict with matches: records of matched_length, cache_node, and uncached_suffix.
    """
    children = [dict()]
    next_id = 1

    for seq in cached_sequences:
        node = 0
        for token in seq:
            if token in children[node]:
                node = children[node][token]
            else:
                new_node = next_id
                next_id += 1
                children.append(dict())
                children[node][token] = new_node
                node = new_node

    matches = []
    for req in requests:
        node = 0
        matched = 0
        for token in req:
            if token in children[node]:
                node = children[node][token]
                matched += 1
            else:
                break
        uncached = req[matched:]
        matches.append({
            "matched_length": matched,
            "cache_node": node,
            "uncached_suffix": list(uncached),
        })

    return {"matches": matches}