"""Reuse CPU storage while retaining the release's FP64 tile and reduction order."""
import torch


def tiles(vectors, *, width=262144):
    """Yield a borrowed contiguous FP64 tile. Consume it before requesting the next."""
    if len(vectors) not in (2, 8, 16) or width < 1:
        raise ValueError("Expected a batch basis or a complete score group")
    work = torch.empty(len(vectors) * width, dtype=torch.float64)
    for layer in zip(*vectors, strict=True):
        if any(value.shape != layer[0].shape or value.device.type != "cpu"
               or value.dtype != torch.float32 or value.requires_grad for value in layer):
            raise ValueError("Expected aligned detached CPU FP32 gradients")
        rows = [value.flatten() for value in layer]
        for start in range(0, rows[0].numel(), width):
            stop = min(start + width, rows[0].numel())
            block = work[:len(rows) * (stop - start)].view(len(rows), -1)
            torch.stack([row[start:stop] for row in rows], out=block)
            yield block


def accelerated_reductions():
    """Use a private binding so other experiments can still call the original functions."""
    import gram11
    from probe_paired_step import scoped

    if gram11.BLOCK != 262144:
        raise ValueError("Unexpected parameter tile width")
    return (scoped(gram11.gram_matrix, _tiles=tiles), scoped(gram11._verification, _tiles=tiles))
