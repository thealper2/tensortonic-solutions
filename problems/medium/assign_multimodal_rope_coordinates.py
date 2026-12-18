import torch

def multimodal_rope_coordinates(segments: list) -> dict:
    """
    Returns a dict with coordinates, a CPU int64 tensor of shape (3, packed_length).
    """
    t_list = []
    h_list = []
    w_list = []
    offset = 0
    
    for seg in segments:
        typ = seg["type"]
        if typ == "text":
            length = seg["length"]
            if length == 0:
                continue
            for j in range(length):
                val = offset + j
                t_list.append(val)
                h_list.append(val)
                w_list.append(val)
            offset += length
        elif typ == "separator":
            t_list.append(offset)
            h_list.append(offset)
            w_list.append(offset)
            offset += 1
        elif typ == "image":
            H = seg["height"]
            W = seg["width"]
            if H == 0 or W == 0:
                continue
            for r in range(H):
                for c in range(W):
                    t_list.append(offset)
                    h_list.append(offset + r)
                    w_list.append(offset + c)
            offset += max(H, W)
        elif typ == "video":
            F = seg["frames"]
            H = seg["height"]
            W = seg["width"]
            s = seg.get("frame_stride", 1)
            if F == 0 or H == 0 or W == 0:
                continue
            for f in range(F):
                for r in range(H):
                    for c in range(W):
                        t_list.append(offset + f * s)
                        h_list.append(offset + r)
                        w_list.append(offset + c)
            offset += max((F - 1) * s + 1, H, W)
    
    if len(t_list) == 0:
        return {"coordinates": torch.zeros((3, 0), dtype=torch.int64)}
    
    coords = torch.tensor([t_list, h_list, w_list], dtype=torch.int64)
    return {"coordinates": coords}