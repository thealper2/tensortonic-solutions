import torch


def quantize_int8(weight: torch.Tensor, granularity: str, block_size: int) -> dict:
    """
    Returns the int8 values, the scales, and the dequantized weight.
    """
    w = weight.to(torch.float32)
    rows, cols = w.shape
    
    if granularity == "tensor":
        amax = w.abs().max()
        scale = torch.where(amax > 0, amax / 127.0, torch.tensor(1.0, dtype=torch.float32, device=w.device))
        scales = scale.reshape(1)
        q_f = torch.round(w / scale)
        q_f = torch.clamp(q_f, -127, 127)
        q = q_f.to(torch.int8)
        dequant = q.to(torch.float32) * scale
        
    elif granularity == "row":
        amax = w.abs().amax(dim=1, keepdim=True)
        scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
        scales = scale.squeeze(1)
        q_f = torch.round(w / scale)
        q_f = torch.clamp(q_f, -127, 127)
        q = q_f.to(torch.int8)
        dequant = q.to(torch.float32) * scale
        
    elif granularity == "block":
        n_blocks = cols // block_size
        w_blocks = w.reshape(rows, n_blocks, block_size)
        amax = w_blocks.abs().amax(dim=2, keepdim=True)
        scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
        scales = scale.squeeze(2)
        
        q_blocks = torch.round(w_blocks / scale)
        q_blocks = torch.clamp(q_blocks, -127, 127)
        q = q_blocks.reshape(rows, cols).to(torch.int8)
        dequant = q_blocks.reshape(rows, cols).to(torch.float32) * scale.reshape(rows, n_blocks).repeat_interleave(block_size, dim=1)
        
    else:
        raise ValueError(f"Unknown granularity: {granularity}")
    
    return {
        "q": q,
        "scales": scales.to(torch.float32),
        "dequantized": dequant.to(torch.float32),
    }