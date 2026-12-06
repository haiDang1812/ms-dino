"""Frozen DINOv3 encoder — paper §III-A.

Eight intermediate layers are averaged rather than one being selected, because
the best single depth is category-dependent (can peaks at 11, wallplugs at 23)
and the pipeline runs one configuration for every category. CLS and register
tokens are discarded, leaving one 1024-d descriptor per 16x16 patch.
"""
import numpy as np
import torch
from PIL import Image

from . import config

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


class Backbone:
    """Wraps a HuggingFace ViT so ``extract`` returns patch tokens only."""

    def __init__(self, model, patch, n_reg, n_layers, device, name=''):
        self.model = model.to(device).eval()
        self.patch = patch
        self.n_reg = n_reg
        self.n_layers = n_layers
        self.device = device
        self.name = name

    @torch.no_grad()
    def extract(self, imgs, layers):
        """imgs [B,3,R,R] -> [B, N_patches, C], mean over ``layers``."""
        with torch.autocast('cuda', dtype=torch.float16,
                            enabled=config.AMP and self.device.startswith('cuda')):
            out = self.model(pixel_values=imgs.to(self.device),
                             output_hidden_states=True)
            hidden = out.hidden_states
            skip = 1 + self.n_reg          # drop CLS + register tokens
            feats = [hidden[min(l, len(hidden) - 1)][:, skip:, :] for l in layers]
            return torch.stack(feats, dim=1).mean(dim=1).float()


def load_backbone(name, device):
    """``name`` is an alias from config.HF_ALIASES or a raw HuggingFace id."""
    from transformers import AutoModel

    hf_id = config.HF_ALIASES.get(name, name)
    try:
        model = AutoModel.from_pretrained(hf_id)
    except Exception:
        # DINOv3 weights are gated and may need trust_remote_code on older
        # transformers releases.
        model = AutoModel.from_pretrained(hf_id, trust_remote_code=True)
    cfg = model.config
    return Backbone(model,
                    patch=getattr(cfg, 'patch_size', 16),
                    n_reg=getattr(cfg, 'num_register_tokens', 0) or 0,
                    n_layers=getattr(cfg, 'num_hidden_layers', 24),
                    device=device,
                    name=name)


def resolve_layers(backbone, layers=None):
    """Rescale 12-layer-scale indices onto the backbone's real depth.

    [2..9] on a 24-layer ViT-L becomes [4,6,8,10,12,14,16,18].
    """
    layers = config.DEFAULT_LAYERS if layers is None else layers
    return sorted({max(1, min(backbone.n_layers - 1,
                              round(l / 12 * backbone.n_layers)))
                   for l in layers})


def to_tensor(pil, res):
    """PIL crop -> normalised square tensor at ``res``."""
    pil = pil.convert('RGB').resize((res, res), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0).permute(2, 0, 1)
    for c in range(3):
        x[c] = (x[c] - config.IMAGENET_MEAN[c]) / config.IMAGENET_STD[c]
    return x
