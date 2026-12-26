def time_split(orders: list, cutoff: int) -> dict:
    """
    Returns {"train": sorted [customer, product] pairs, "test": sorted [customer, product, grade] rows}.
    """
    train_set = set()
    for c, p, t in orders:
        if t < cutoff:
            train_set.add((c, p))
    
    train_customers = set(c for c, p in train_set)
    train_products = set(p for c, p in train_set)
    
    future_counts = {}
    for c, p, t in orders:
        if t < cutoff:
            continue
        if (c, p) in train_set:
            continue
        if c not in train_customers:
            continue
        if p not in train_products:
            continue
        future_counts[(c, p)] = future_counts.get((c, p), 0) + 1
    
    train = [list(pair) for pair in sorted(train_set)]
    test = [[c, p, min(count, 3)] for (c, p), count in sorted(future_counts.items())]
    
    return {"train": train, "test": test}