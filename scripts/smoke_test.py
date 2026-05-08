"""GPU smoke test — validates CUDA + PyTorch on Blackwell (sm_120)."""

import torch


def main():
    print(f"PyTorch:  {torch.__version__}")
    print(f"CUDA:     {torch.version.cuda}")

    if not torch.cuda.is_available():
        print("ERROR: CUDA not available!")
        raise SystemExit(1)

    print(f"Device:   {torch.cuda.get_device_name(0)}")
    cap = torch.cuda.get_device_capability(0)
    print(f"Compute:  {cap[0]}.{cap[1]}")
    print(f"VRAM:     {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # fp16 matmul
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    y = x @ x.T
    print(f"\nfp16 matmul:  OK  shape={y.shape}")

    # bf16 matmul
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    y = x @ x.T
    print(f"bf16 matmul:  OK  shape={y.shape}")

    # Larger allocation test
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    y = x @ x.T
    allocated = torch.cuda.memory_allocated() / 1e9
    print(f"Large bf16:   OK  VRAM used={allocated:.2f} GB")

    # Transformer-style ops
    batch, seq, dim = 4, 512, 3072
    hidden = torch.randn(batch, seq, dim, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16)
    out = hidden @ weight
    print(f"Xformer op:   OK  shape={out.shape}")

    print("\n=== All smoke tests passed ===")


if __name__ == "__main__":
    main()
