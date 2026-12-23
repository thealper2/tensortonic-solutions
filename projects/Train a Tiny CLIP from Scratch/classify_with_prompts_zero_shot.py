import torch
import torch.nn.functional as F


def zero_shot_predict(image_emb: torch.Tensor, prompt_emb: torch.Tensor) -> list[int]:
    """
    Returns the predicted class index for every picture.
    """
    img = image_emb.to(torch.float32)
    prompts = prompt_emb.to(torch.float32)
    prompt_norm = prompts / prompts.norm(dim=2, keepdim=True)
    class_avg = prompt_norm.mean(dim=1)
    class_proto = class_avg / class_avg.norm(dim=1, keepdim=True)
    img_norm = img / img.norm(dim=1, keepdim=True)
    sim = img_norm @ class_proto.T
    preds = torch.argmax(sim, dim=1).tolist()
    return [int(p) for p in preds]