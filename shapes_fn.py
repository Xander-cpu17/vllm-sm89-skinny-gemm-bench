"""The function that shapes.py sends to the workers. It lives in its own module so that worker processes can import it by name."""


def collect(model):
    import torch

    out = []
    for name, m in model.named_modules():
        method = type(getattr(m, "quant_method", None)).__name__
        w = getattr(m, "weight", None)
        if method in ("UnquantizedLinearMethod", "UnquantizedEmbeddingMethod", "Qwen4ExpLowLatencyLinearMethod",
                      "Qwen4ExpLowLatencyEmbeddingMethod") and w is not None and w.dim() == 2 and w.dtype == torch.bfloat16:
            if "embed_tokens" not in name and "visual" not in name:
                out.append((name, w.shape[0], w.shape[1]))
    return out
