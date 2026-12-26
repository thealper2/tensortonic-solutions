def walk_forward_splits(n_rows: int, first_test: int, n_folds: int, horizon: int, max_train: int) -> list[list[int]]:
    """
    Returns one [train_start, train_end, test_start, test_end] list per fold, in time order.
    """
    block = (n_rows - first_test) // n_folds
    folds = []
    
    for f in range(n_folds):
        test_start = first_test + f * block
        if f == n_folds - 1:
            test_end = n_rows
        else:
            test_end = test_start + block
        
        train_end = test_start - horizon + 1
        if max_train > 0:
            train_start = max(0, train_end - max_train)
        else:
            train_start = 0
        
        folds.append([train_start, train_end, test_start, test_end])
    
    return folds