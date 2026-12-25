import torch
from src.fusion.attention import make_fusion

torch.manual_seed(0)
h_cf, h_ct = torch.rand(4, 32), torch.rand(4, 32)
for kind in ["attention", "concat", "average", "gated"]:
    z, alpha = make_fusion(kind, 32)(h_cf, h_ct)
    print(f"{kind:<10} fused shape {tuple(z.shape)}",
          "| weights sum to 1:" if alpha is not None else "| (no weights)",
          alpha.sum(1).tolist() if alpha is not None else "")