def lora_memory(base_params: int, adapted_shapes: list[list[int]], rank: int, base_bytes_per_param: float) -> dict:
    """
    Returns the trainable parameter count, its fraction, and the memory of full and LoRA fine-tuning.
    """
    trainable = sum(rank * (out_f + in_f) for out_f, in_f in adapted_shapes)
    fraction = trainable / base_params
    full_bytes = 16 * base_params
    lora_bytes = int(base_params * base_bytes_per_param) + 16 * trainable
    return {
        "trainable_params": int(trainable),
        "trainable_fraction": float(fraction),
        "full_finetune_bytes": int(full_bytes),
        "lora_bytes": int(lora_bytes),
    }