"""Run first on the college computer:  python check_gpu.py"""
import platform
import sys

print("Python", sys.version.split()[0], "on", platform.system())
try:
    import torch
except ImportError:
    sys.exit("PyTorch is not installed. Run the setup script first.")
print("PyTorch", torch.__version__, "| built for CUDA", torch.version.cuda)
if not torch.cuda.is_available():
    sys.exit("CUDA is NOT available. Install the CUDA build of PyTorch (see README, step 2).")
p = torch.cuda.get_device_properties(0)
real_bf16 = p.major >= 8
print(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GB, bf16 supported: {real_bf16}"
      + ("" if real_bf16 else "  (fine: training will use fp16 mixed precision)"))
x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16 if real_bf16 else torch.float16)
print("Test matmul OK:", float((x @ x).float().abs().mean()) > 0)
for name in ("transformers", "peft", "accelerate", "safetensors"):
    try:
        mod = __import__(name)
        print(f"{name} {mod.__version__}")
    except ImportError:
        print(f"{name} MISSING: pip install -r requirements.txt")
