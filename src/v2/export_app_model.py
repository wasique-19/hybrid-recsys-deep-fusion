import argparse
import json
import numpy as np
import torch
from src.config import MODELS
from src.v2.experiment import load_data, build_from_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="e.g. hybrid_mf_attention_v2 (see models/v2_*.json)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    meta_path = MODELS / f"v2_{args.tag}_seed{args.seed}.json"
    if not meta_path.exists():
        raise SystemExit(f"{meta_path} not found. Train that model first.")
    cfg = json.loads(meta_path.read_text())["cfg"]
    movies, train, val, test, u2i, i2i = load_data()
    model = build_from_cfg(cfg, train, u2i, i2i)
    model.load_state_dict(torch.load(MODELS / f"v2_{args.tag}_seed{args.seed}.pt"))
    model.eval()
    with torch.no_grad():
        U, I, b = (t.detach().cpu().numpy() for t in model.embeddings())
    np.savez(MODELS / "v2_app_export.npz", U=U, I=I, b=b)

    cfg_path = MODELS / "app_config.json"
    app_cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    app_cfg["v2_export"] = "v2_app_export.npz"
    app_cfg["v2_model_tag"] = f"{args.tag}_seed{args.seed}"
    cfg_path.write_text(json.dumps(app_cfg, indent=2))
    print("Exported", U.shape, I.shape, "-> models/v2_app_export.npz")
    print("app_config.json now:", app_cfg)


if __name__ == "__main__":
    main()