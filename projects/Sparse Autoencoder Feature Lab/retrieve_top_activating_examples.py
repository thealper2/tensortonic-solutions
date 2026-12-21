import numpy as np

def top_activating_examples(features: np.ndarray, texts: list[str], feature_index: int, k: int, min_activation: float) -> list[dict]:
    """
    Returns ranked dictionaries with Python index, text, and activation values.
    """
    features = np.asarray(features, dtype=np.float64)
    column = features[:, feature_index]
    
    eligible = []
    for i in range(column.shape[0]):
        score = float(column[i])
        if score > min_activation:
            eligible.append((i, score))
    
    eligible.sort(key=lambda pair: (-pair[1], pair[0]))
    eligible = eligible[:k]
    
    return [
        {"index": int(i), "text": texts[i], "activation": float(score)}
        for i, score in eligible
    ]