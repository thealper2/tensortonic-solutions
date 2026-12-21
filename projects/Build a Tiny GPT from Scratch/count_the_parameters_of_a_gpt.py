def count_parameters(vocab_size: int, block_size: int, n_layer: int, n_embd: int, tie_weights: bool) -> dict:
    """
    Returns the number of learned numbers in each part of a GPT-2 style model, plus the total.
    """
    d = n_embd
    V = vocab_size
    T = block_size
    L = n_layer
    
    token_embedding = V * d
    position_embedding = T * d
    
    attn_per_block = (d * 3 * d + 3 * d) + (d * d + d)
    attention = L * attn_per_block
    
    mlp_per_block = (d * 4 * d + 4 * d) + (4 * d * d + d)
    mlp = L * mlp_per_block
    
    layer_norm = (2 * L + 1) * (2 * d)
    
    lm_head = 0 if tie_weights else d * V
    
    total = token_embedding + position_embedding + attention + mlp + layer_norm + lm_head
    
    return {
        "token_embedding": int(token_embedding),
        "position_embedding": int(position_embedding),
        "attention": int(attention),
        "mlp": int(mlp),
        "layer_norm": int(layer_norm),
        "lm_head": int(lm_head),
        "total": int(total),
    }