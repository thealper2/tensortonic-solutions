import torch


def frames_to_segments(decisions: torch.Tensor, frame_length: int, hop_length: int, sample_rate: int,
                       max_gap: int, min_frames: int) -> list:
    """
    Returns a list of [start_seconds, end_seconds] pairs, one per detected stretch of speech.
    """
    runs = []
    for i, d in enumerate(decisions):
        if d:
            if runs and (i - runs[-1][1] - 1) <= max_gap:
                runs[-1][1] = i
            else:
                runs.append([i, i])

    segments = []
    for first, last in runs:
        length = last - first + 1
        if length >= min_frames:
            start = first * hop_length / sample_rate
            end = (last * hop_length + frame_length) / sample_rate
            segments.append([float(start), float(end)])

    return segments