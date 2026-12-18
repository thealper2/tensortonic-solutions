import torch
import triton
import triton.language as tl


@triton.jit
def cross_entropy_kernel(
    logits_ptr, target_ptr, loss_out_ptr,
    stride_logits_row,
    B, C,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < C

    row_ptr = logits_ptr + row * stride_logits_row
    logits = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)

    row_max = tl.max(logits, axis=0)
    exp_logits = tl.exp(logits - row_max)
    sum_exp = tl.sum(exp_logits, axis=0)
    lse = tl.log(sum_exp) + row_max

    t = tl.load(target_ptr + row)
    target_logit = tl.load(row_ptr + t).to(tl.float32)

    row_loss = lse - target_logit
    tl.atomic_add(loss_out_ptr, row_loss)


def solve(logits: torch.Tensor, target: torch.Tensor, loss_out: torch.Tensor) -> None:
    """Launch the cross-entropy kernel: one program per row, atomic accumulate, then divide by B."""
    B, C = logits.shape
    BLOCK_SIZE = triton.next_power_of_2(C)
    loss_out.zero_()
    grid = (B,)
    cross_entropy_kernel[grid](
        logits, target, loss_out,
        logits.stride(0),
        B, C,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    loss_out.div_(B)