import math
import torch
import torch.nn.functional as F

def ngram_memory_inject(hash_ids: torch.Tensor, embedding_table: torch.Tensor, prime_sizes: list[int], hidden_states: torch.Tensor, key_proj: torch.Tensor, value_proj: torch.Tensor, query_norm_weight: torch.Tensor, key_norm_weight: torch.Tensor, conv_norm_weight: torch.Tensor, conv_weight: torch.Tensor, dilation: int) -> torch.Tensor:
    """
    Returns the hidden states after the gated, convolved N-gram memory is added to every branch.
    """
    B, T, J = hash_ids.shape
    E = embedding_table
    H = hidden_states
    nr = H.shape[2]
    d = H.shape[3]
    dh = E.shape[1]
    w = conv_weight.shape[1]
    
    dtype = H.dtype
    device = H.device
    
    prime_sizes_list = [int(p) for p in prime_sizes]
    offsets = []
    acc = 0
    for Mj in prime_sizes_list:
        offsets.append(acc)
        acc += Mj
    
    head_rows = []
    for j in range(J):
        rows = E[offsets[j] + hash_ids[..., j]]
        head_rows.append(rows)
    e = torch.cat(head_rows, dim=-1)
    
    v = e @ value_proj.to(dtype).T
    
    def rms_norm(x, weight, eps):
        mean_sq = x.pow(2).mean(dim=-1, keepdim=True)
        return x / torch.sqrt(mean_sq + eps) * weight
    
    eps_gate = torch.finfo(dtype).eps
    
    gated_values = []
    for m in range(nr):
        Wk = key_proj[m].to(dtype)
        k_m = e @ Wk.T
        
        h_m = H[:, :, m, :]
        
        qn = rms_norm(h_m, query_norm_weight[m].to(dtype), eps_gate)
        kn = rms_norm(k_m, key_norm_weight[m].to(dtype), eps_gate)
        
        dot = (qn * kn).sum(dim=-1)
        alpha = torch.sigmoid(dot / (d ** 0.5))
        
        gated = alpha.unsqueeze(-1) * v
        gated_values.append(gated)
    
    V_tilde = torch.stack(gated_values, dim=2)
    channels = nr * d
    U_raw = V_tilde.reshape(B, T, channels)
    
    conv_w = conv_norm_weight.to(dtype).reshape(channels)
    eps_conv = 1e-5
    U_norm_list = []
    for m in range(nr):
        seg = U_raw[:, :, m*d:(m+1)*d]
        mean_sq = seg.pow(2).mean(dim=-1, keepdim=True)
        normed = seg / torch.sqrt(mean_sq + eps_conv) * conv_w[m*d:(m+1)*d]
        U_norm_list.append(normed)
    U_norm = torch.cat(U_norm_list, dim=-1)
    
    inp = U_norm.transpose(1, 2)
    weight_conv = conv_weight.to(dtype).unsqueeze(1)
    left_pad = (w - 1) * dilation
    padded = F.pad(inp, (left_pad, 0))
    conv_out = F.conv1d(padded, weight_conv, groups=channels, dilation=dilation)
    conv_out = conv_out.transpose(1, 2)
    
    Y = F.silu(conv_out) + V_tilde.reshape(B, T, channels)
    Y = Y.reshape(B, T, nr, d)
    
    return (H + Y).to(dtype)