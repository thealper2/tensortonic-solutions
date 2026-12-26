import torch
import torch.nn.functional as F
import math


def transformer_block(x: torch.Tensor, heads: int, weights: dict) -> torch.Tensor:
    """
    Returns the (B, N, D) tokens after one pre-norm transformer block.
    """
    x = x.to(torch.float32)
    B, N, D = x.shape
    head_dim = D // heads
    
    ln1_w = weights["ln1_weight"].to(torch.float32)
    ln1_b = weights["ln1_bias"].to(torch.float32)
    qkv_w = weights["qkv_weight"].to(torch.float32)
    qkv_b = weights["qkv_bias"].to(torch.float32)
    proj_w = weights["proj_weight"].to(torch.float32)
    proj_b = weights["proj_bias"].to(torch.float32)
    ln2_w = weights["ln2_weight"].to(torch.float32)
    ln2_b = weights["ln2_bias"].to(torch.float32)
    fc1_w = weights["fc1_weight"].to(torch.float32)
    fc1_b = weights["fc1_bias"].to(torch.float32)
    fc2_w = weights["fc2_weight"].to(torch.float32)
    fc2_b = weights["fc2_bias"].to(torch.float32)
    
    h = F.layer_norm(x, (D,), ln1_w, ln1_b, eps=1e-5)
    qkv = h @ qkv_w + qkv_b
    
    q, k, v = qkv.split(D, dim=-1)
    
    def split_heads(t):
        return t.reshape(B, N, heads, head_dim).transpose(1, 2)
    
    q = split_heads(q)
    k = split_heads(k)
    v = split_heads(v)
    
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v)
    
    out = out.transpose(1, 2).reshape(B, N, D)
    out = out @ proj_w + proj_b
    
    x_prime = x + out
    
    h2 = F.layer_norm(x_prime, (D,), ln2_w, ln2_b, eps=1e-5)
    mlp = F.gelu(h2 @ fc1_w + fc1_b, approximate="none")
    mlp = mlp @ fc2_w + fc2_b
    
    y = x_prime + mlp
    return y.to(torch.float32)