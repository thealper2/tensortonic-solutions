def encode(text: str, merges: list[list[int]]) -> list[int]:
    """
    Returns token IDs after applying the ordered merge rules.
    """
    ids = list(text.encode("utf-8"))

    for left, right, new in merges:
        out = []
        i = 0
        n = len(ids)
        while i < n:
            if i < n - 1 and ids[i] == left and ids[i + 1] == right:
                out.append(new)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        ids = out

    return ids

def decode(ids: list[int], vocab: dict[int, list[int]]) -> str:
    """
    Returns the text reconstructed from the token bytes.
    """
    byte_seq = []
    for token in ids:
        byte_seq.extend(vocab[token])
    return bytes(byte_seq).decode("utf-8")
