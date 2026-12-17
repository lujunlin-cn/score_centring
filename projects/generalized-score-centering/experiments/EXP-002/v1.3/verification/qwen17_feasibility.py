"""One-step 1.7B full-parameter feasibility probe. No update and no checkpoint writes."""
import json
import os
import time
from pathlib import Path

import torch


def main():
    import torch_npu
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = Path("/root/work/filestorage/models/Qwen3-1.7B")
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    started = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, torch_dtype=torch.bfloat16,
        device_map={"": device}, low_cpu_mem_usage=True,
    )
    model.train()
    text = "Using the numbers 3, 7, 8, 9, create an equation that equals 24."
    batch = tokenizer(text, return_tensors="pt").to(device)
    labels = batch["input_ids"].clone()
    with torch.enable_grad():
        output = model(**batch, labels=labels, use_cache=False)
        loss = output.loss
        loss.backward()
    grad_norm = torch.sqrt(sum(
        (parameter.grad.float().square().sum() for parameter in model.parameters()
         if parameter.grad is not None)
    ))
    torch.npu.synchronize()
    result = {
        "status": "PASS",
        "model": str(model_path),
        "device": str(device),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "loss_finite": bool(torch.isfinite(loss).item()),
        "grad_norm_finite": bool(torch.isfinite(grad_norm).item()),
        "loss": float(loss.detach().cpu()),
        "grad_norm": float(grad_norm.detach().cpu()),
        "hbm_peak_bytes": int(torch.npu.max_memory_allocated()),
        "elapsed_s": time.time() - started,
        "visible": os.environ.get("ASCEND_VISIBLE_DEVICES"),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
