"""Run a script with plain cuBLAS for matrix multiplies (fix for a hang on old NVIDIA drivers).

    python cublas_run.py train_lora.py [options]
"""
import runpy
import sys

import torch

torch.backends.cuda.preferred_blas_library("cublas")
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
