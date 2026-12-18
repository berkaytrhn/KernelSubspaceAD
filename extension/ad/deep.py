"""DINOv2 patch features for the reference runs (not part of our method).

The model is the one SubspaceAD's code uses (with registers). Tokens of a few layers are
averaged; CLS and register tokens are dropped. Same shots, rotations, maps and metrics as the
handcrafted models; only the features and their input size differ.
"""

import numpy as np
import torch

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # DINOv2's preprocessing
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class DinoFeatures:
    def __init__(self, model_id, res, layers, device="cpu", half=False):
        from transformers import AutoModel

        try:  # cached weights (pod setup prefetches them): no network at all
            model = AutoModel.from_pretrained(model_id, local_files_only=True)
        except OSError:
            model = AutoModel.from_pretrained(model_id)
        self.model = model.eval().to(device)
        self.half = bool(half and str(device).startswith("cuda"))
        if self.half:
            self.model = self.model.half()
        cfg = self.model.config
        if res % cfg.patch_size:
            raise ValueError(f"resolution {res} is not a multiple of the patch size {cfg.patch_size}")
        n_hidden = cfg.num_hidden_layers + 1
        bad = [li for li in layers if not -n_hidden <= li < n_hidden]
        if bad:
            raise ValueError(f"layers {bad} out of range for {cfg.num_hidden_layers} layers")
        self.model_id, self.res, self.layers, self.device = model_id, res, tuple(layers), device
        self.grid = res // cfg.patch_size
        self.drop_front = 1 + getattr(cfg, "num_register_tokens", 0)
        self.dim = cfg.hidden_size
        self.info = {"model_id": model_id, "res": res, "layers": list(layers), "grid": self.grid,
                     "dim": self.dim, "n_layers": cfg.num_hidden_layers, "half": self.half}

    @torch.inference_mode()
    def __call__(self, images):
        """List of RGB uint8 (res, res, 3) -> (B, grid*grid, dim) float32 on the CPU."""
        x = (np.stack(images).astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(self.device)
        if self.half:
            x = x.half()
        hidden = self.model(pixel_values=x, output_hidden_states=True).hidden_states
        n = self.grid * self.grid
        tokens = [hidden[li][:, self.drop_front:self.drop_front + n].float() for li in self.layers]
        return torch.stack(tokens).mean(0).cpu()


def prefetch(model_ids):
    """Download the weights once (pod setup), so runs never wait on the network."""
    from huggingface_hub import snapshot_download

    for mid in model_ids:
        path = snapshot_download(mid)
        print(f"{mid}: {path}")
