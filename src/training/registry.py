import json
import torch
from src.config import MODELS
from src.embeddings.mf import MFModel
from src.embeddings.ncf import NCFRegressor
from src.embeddings.content_branch import ContentOnlyRegressor
from src.fusion.model import FusionRecommender
from src.training.data import set_seed
from src.training.trainer import fit

DEFAULT_FUSION_CFG = dict(emb_dim=32, dim=32, dropout=0.2, lr=1e-3, weight_decay=1e-5)
CFG_PATH = MODELS / "best_fusion_config.json"


def load_fusion_cfg():
    cfg = dict(DEFAULT_FUSION_CFG)
    if CFG_PATH.exists():
        cfg.update(json.loads(CFG_PATH.read_text()))
    return cfg


def build_model(name, n_users, n_items, content, mu, cfg=None):
    cfg = cfg or load_fusion_cfg()
    if name == "mf":
        return MFModel(n_users, n_items, dim=32, global_mean=mu)
    if name == "ncf":
        return NCFRegressor(n_users, n_items, global_mean=mu, emb_dim=32,
                            hidden=(64,), out_dim=32, dropout=0.2)
    if name == "content":
        return ContentOnlyRegressor(n_users, content, global_mean=mu)
    if name.startswith("fusion_"):
        return FusionRecommender(n_users, n_items, content, mu,
                                 fusion=name.split("_", 1)[1], emb_dim=cfg["emb_dim"],
                                 dim=cfg["dim"], dropout=cfg["dropout"])
    raise ValueError(f"Unknown model name: {name}")


def train_params(name, cfg=None):
    if name.startswith("fusion_"):
        cfg = cfg or load_fusion_cfg()
        return dict(lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    return dict(lr=1e-3, weight_decay=1e-5)


def model_path(name, seed):
    return MODELS / f"{name}_seed{seed}.pt"


def train_model(name, seed, loaders, n_users, n_items, content, mu,
                cfg=None, verbose=False):
    """Build + train one model with a fixed seed. Returns (model, info dict)."""
    set_seed(seed)
    model = build_model(name, n_users, n_items, content, mu, cfg)
    info = fit(model, loaders, verbose=verbose, **train_params(name, cfg))
    info["params"] = sum(p.numel() for p in model.parameters())
    return model, info