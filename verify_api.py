from pipeline_factory import build_lahaina_pipeline
from datetime import datetime

print("Building pipeline...")
assembler, _ = build_lahaina_pipeline(
    firms_map_key="196cea365180b347e7a75588bb154ae0",
    validate_steps=1,
)

print("Fetching tensor...")
tensor = assembler.get_tensor(datetime(2023, 8, 8, 16, 30))

print(f"Shape:    {tensor.shape}")          # torch.Size([22, H, W])
print(f"NaN count: {tensor.isnan().sum()}") # ideally 0
print(f"Min:      {tensor.min():.3f}")
print(f"Max:      {tensor.max():.3f}")

# Per-channel NaN check — tells you exactly which source failed if any
from config import CHANNEL_NAMES
print("\nPer-channel NaN count:")
for i, name in enumerate(CHANNEL_NAMES):
    n = tensor[i].isnan().sum().item()
    status = "✓" if n == 0 else f"✗ {n} NaNs"
    print(f"  [{i:02d}] {name:<22} {status}")