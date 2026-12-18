import hashlib
import json
import numpy as np

def minhash_signatures(documents: list, shingle_size: int, num_hashes: int, seed: int) -> dict:
    """
    Returns a dict: signatures (uint32 array), similarities (float64 array).
    """
    N = len(documents)
    MAX = 2**32 - 1

    sigs = np.full((N, num_hashes), MAX, dtype=np.uint32)

    for i, doc in enumerate(documents):
        if len(doc) < shingle_size:
            continue
        shingles = set()
        for j in range(len(doc) - shingle_size + 1):
            shingle = doc[j:j + shingle_size]
            encoded = json.dumps(shingle, ensure_ascii=False, separators=(',', ':'))
            shingles.add(encoded)

        for h in range(num_hashes):
            min_hash = MAX
            prefix = f"{seed}:{h}:"
            for sh in shingles:
                text = prefix + sh
                digest = hashlib.sha256(text.encode('utf-8')).digest()
                val = int.from_bytes(digest[:4], 'big')
                if val < min_hash:
                    min_hash = val
            sigs[i, h] = min_hash

    sims = np.zeros((N, N), dtype=np.float64)
    empty = np.all(sigs == MAX, axis=1)

    for i in range(N):
        for j in range(N):
            if i == j:
                sims[i, j] = 1.0
            elif empty[i] and empty[j]:
                sims[i, j] = 1.0
            elif empty[i] or empty[j]:
                sims[i, j] = 0.0
            else:
                matches = np.sum(sigs[i] == sigs[j])
                sims[i, j] = matches / num_hashes

    return {"signatures": sigs, "similarities": sims}
