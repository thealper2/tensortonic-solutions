import torch

def simulate_collectives(rank_tensors: list[torch.Tensor], collective: str) -> list[torch.Tensor]:
    """
    Returns one output tensor per rank, preserving dtype and device.
    """
    R = len(rank_tensors)
    device = rank_tensors[0].device
    dtype = rank_tensors[0].dtype
    L = rank_tensors[0].shape[0]

    xs = [t.clone() for t in rank_tensors]

    if collective == "all_gather":
        gathered = torch.cat(xs, dim=0)
        return [gathered.clone() for _ in range(R)]

    elif collective == "all_reduce":
        total = torch.zeros_like(xs[0])
        for t in xs:
            total = total + t
        return [total.clone() for _ in range(R)]

    elif collective == "reduce_scatter":
        total = torch.zeros_like(xs[0])
        for t in xs:
            total = total + t
        chunk_size = L // R
        chunks = torch.chunk(total, R, dim=0)
        return [c.clone() for c in chunks]

    elif collective == "all_to_all":
        chunk_size = L // R
        chunks_by_rank = [torch.chunk(t, R, dim=0) for t in xs]
        out = []
        for r in range(R):
            parts = [chunks_by_rank[s][r] for s in range(R)]
            out.append(torch.cat(parts, dim=0).clone())
        return out

    else:
        raise ValueError(f"Unknown collective: {collective}")