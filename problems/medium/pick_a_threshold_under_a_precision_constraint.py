def choose_threshold(y_true: list, scores: list, min_precision: float) -> dict:
    """
    Returns the threshold with the highest recall whose precision is at least min_precision.
    """
    n = len(y_true)
    total_positives = sum(y_true)

    paired = sorted(zip(scores, y_true), key=lambda x: -x[0])

    best = None
    tp = 0
    fp = 0
    i = 0
    while i < n:
        s = paired[i][0]
        while i < n and paired[i][0] == s:
            if paired[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1

        predicted = tp + fp
        precision = tp / predicted
        recall = tp / total_positives

        if precision >= min_precision:
            if best is None:
                best = (float(s), float(precision), float(recall))
            else:
                _, b_prec, b_rec = best
                if recall > b_rec or (recall == b_rec and precision > b_prec):
                    best = (float(s), float(precision), float(recall))

    if best is None:
        return {"threshold": None, "precision": None, "recall": None}

    return {"threshold": best[0], "precision": best[1], "recall": best[2]}