def ring_all_reduce(vectors: list[list[float]]) -> dict:
    """
    Simulates ring all-reduce and returns the state after reduce-scatter, the final vectors, and the numbers each worker sent.
    """
    W = len(vectors)
    N = len(vectors[0])
    
    base = N // W
    extra = N % W
    chunks = []
    start = 0
    for c in range(W):
        size = base + (1 if c < extra else 0)
        chunks.append((start, start + size))
        start += size
    
    buf = [list(v) for v in vectors]
    sent = [0] * W
    
    def chunk_slice(c):
        s, e = chunks[c]
        return s, e
    
    for step in range(W - 1):
        messages = []
        for i in range(W):
            chunk_id = (i - step) % W
            s, e = chunk_slice(chunk_id)
            data = buf[i][s:e]
            messages.append((i, (i + 1) % W, chunk_id, data))
            sent[i] += len(data)
        for src, dst, chunk_id, data in messages:
            s, e = chunk_slice(chunk_id)
            for k in range(len(data)):
                buf[dst][s + k] += data[k]
    
    after_reduce_scatter = [list(v) for v in buf]
    
    for step in range(W - 1):
        messages = []
        for i in range(W):
            chunk_id = (i + 1 - step) % W
            s, e = chunk_slice(chunk_id)
            data = buf[i][s:e]
            messages.append((i, (i + 1) % W, chunk_id, data))
            sent[i] += len(data)
        for src, dst, chunk_id, data in messages:
            s, e = chunk_slice(chunk_id)
            for k in range(len(data)):
                buf[dst][s + k] = data[k]
    
    result = [list(v) for v in buf]
    
    return {
        "after_reduce_scatter": after_reduce_scatter,
        "result": result,
        "sent": sent,
    }