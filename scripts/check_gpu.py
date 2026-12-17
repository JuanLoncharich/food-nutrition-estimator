"""Sanity check: is PyTorch built for this GPU, and can it actually compute on it?"""

import torch

print(f"torch {torch.__version__} | built for CUDA {torch.version.cuda}")
assert torch.cuda.is_available(), "CUDA not available"

name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
print(f"GPU: {name} | compute capability sm_{cap[0]}{cap[1]}")
print(f"arch list in this build: {torch.cuda.get_arch_list()}")

# A matmul on the GPU, checked against the CPU result.
a = torch.randn(512, 512)
b = torch.randn(512, 512)
gpu = (a.cuda() @ b.cuda()).cpu()
cpu = a @ b
err = (gpu - cpu).abs().max().item()
print(f"matmul max |gpu - cpu| = {err:.2e}")
assert err < 1e-2, "GPU result differs from CPU"

# bf16 autocast is what we'll use for training later.
with torch.autocast("cuda", dtype=torch.bfloat16):
    y = a.cuda() @ b.cuda()
print(f"bf16 autocast OK, dtype={y.dtype}")
print("GPU OK")
