import torch

def assistant_only_sft_mask(
    input_ids: torch.Tensor, role_ids: torch.Tensor,
    attention_mask: torch.Tensor, assistant_role: int = 1,
) -> dict:
    """
    Returns a dict: labels (input token dtype), loss_mask (Boolean tensor).
    """
    labels = torch.full_like(input_ids, -100)

    src_tokens = input_ids[:, :-1]
    src_attn = attention_mask[:, :-1]
    tgt_tokens = input_ids[:, 1:]
    tgt_roles = role_ids[:, 1:]
    tgt_attn = attention_mask[:, 1:]

    eligible = src_attn & tgt_attn & (tgt_roles == assistant_role)

    labels[:, :-1] = torch.where(eligible, tgt_tokens, torch.full_like(tgt_tokens, -100))

    loss_mask = labels != -100

    return {"labels": labels, "loss_mask": loss_mask}