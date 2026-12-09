def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    """
    Returns a dictionary of learned vocab entries and ordered merges.
    """
    id_to_bytes = {i: bytes([i]) for i in range(256)}
    next_id = 256

    tokenized = []
    for s in corpus:
        tokenized.append(list(s.encode("utf-8")))

    vocab = []
    merges = []

    while next_id < vocab_size:
        pair_counts = {}
        for seq in tokenized:
            for i in range(len(seq) - 1):
                pair = (seq[i], seq[i + 1])
                pair_counts[pair] = pair_counts.get(pair, 0) + 1

        if not pair_counts:
            break

        max_count = max(pair_counts.values())
        candidates = [p for p, c in pair_counts.items() if c == max_count]

        best = max(candidates, key=lambda p: (id_to_bytes[p[0]], id_to_bytes[p[1]]))

        left, right = best
        new_bytes = id_to_bytes[left] + id_to_bytes[right]
        id_to_bytes[next_id] = new_bytes

        vocab.append([next_id, list(new_bytes)])
        merges.append([left, right, next_id])

        new_tokenized = []
        for seq in tokenized:
            out = []
            i = 0
            while i < len(seq):
                if i < len(seq) - 1 and seq[i] == left and seq[i + 1] == right:
                    out.append(next_id)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            new_tokenized.append(out)
        tokenized = new_tokenized

        next_id += 1

    return {"vocab": vocab, "merges": merges}