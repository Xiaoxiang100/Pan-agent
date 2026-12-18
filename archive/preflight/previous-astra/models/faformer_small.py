"""Parameter-budget variant of FAFormer with 8 dimensions per head."""
from .faformer import Core_Module


def build():
    return Core_Module(n_feats=16, n_blocks=(1, 1, 2), iab_iters=(2, 1), head_dim=8)
