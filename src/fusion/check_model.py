import torch
from src.training.data import get_loaders, load_content_matrix, set_seed
from src.fusion.model import FusionRecommender

set_seed()
loaders, u2i, i2i, mu = get_loaders(256)
content = load_content_matrix()
model = FusionRecommender(len(u2i), len(i2i), content, mu, fusion="attention")
u, i, y = next(iter(loaders["train"]))
pred = model(u, i)
alpha = model.attention_weights(u, i)
print("prediction shape:", tuple(pred.shape), "| attention shape:", tuple(alpha.shape))
print("first 3 predictions:", [round(v, 2) for v in pred[:3].tolist()])
print("first 3 attention weights [cf, content]:", alpha[:3].round(decimals=3).tolist())
print("trainable parameters:", sum(p.numel() for p in model.parameters()))