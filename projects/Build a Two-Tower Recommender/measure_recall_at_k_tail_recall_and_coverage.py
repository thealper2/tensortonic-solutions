def retrieval_metrics(top_items: list[list[int]], held_out: list[list[int]],
                      head_items: list[int], num_items: int) -> dict:
    """
    Returns Recall@K, tail recall and catalog coverage of the retrieved lists.
    """
    head_set = set(head_items)
    
    recall_sum = 0.0
    recall_users = 0
    
    tail_found = 0
    tail_total = 0
    
    retrieved_distinct = set()
    
    for items, hidden in zip(top_items, held_out):
        retrieved_distinct.update(items)
        if not hidden:
            continue
        
        retrieved_set = set(items)
        hits = sum(1 for h in hidden if h in retrieved_set)
        recall_sum += hits / len(hidden)
        recall_users += 1
        
        for h in hidden:
            if h not in head_set:
                tail_total += 1
                if h in retrieved_set:
                    tail_found += 1
    
    recall = recall_sum / recall_users
    tail_recall = (tail_found / tail_total) if tail_total > 0 else None
    coverage = len(retrieved_distinct) / num_items
    
    return {
        "recall": float(recall),
        "tail_recall": float(tail_recall) if tail_recall is not None else None,
        "coverage": float(coverage),
    }