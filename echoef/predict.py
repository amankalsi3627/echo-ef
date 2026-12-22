"""Load a trained model and predict on whole videos."""
import torch
import numpy as np

from .data import clip_indices, clip_starts, to_tensor
from .models import EF_STD, UNet, build


class Predictor:
    def __init__(self, checkpoint, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = build(self.ck["name"], pretrained=False).to(self.device).eval()
        self.model.load_state_dict(self.ck["model"])

    @torch.no_grad()
    def __call__(self, video, clips=5):
        """Return (EF, uncertainty in EF points), averaged over clips along the video."""
        ck, n = self.ck, len(video)
        starts = clip_starts(n, ck["length"], ck["period"], clips)
        x = torch.stack([
            to_tensor(video[clip_indices(n, ck["length"], ck["period"], s)], ck["mean"], ck["std"])
            for s in starts
        ])
        mu, logvar = self.model(x.to(self.device))
        # Noise the model expects, plus disagreement between clips.
        variance = EF_STD**2 * logvar.exp().mean() + mu.var(unbiased=False)
        return mu.mean().item(), variance.sqrt().item()


class Segmenter:
    def __init__(self, checkpoint, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = UNet().to(self.device).eval()
        self.model.load_state_dict(self.ck["model"])

    @torch.no_grad()
    def __call__(self, video, batch=64):
        x = ((torch.from_numpy(video).float() - self.ck["mean"]) / self.ck["std"])[:, None]
        masks = [(self.model(b.to(self.device)) > 0).cpu() for b in x.split(batch)]
        return torch.cat(masks)[:, 0].numpy().astype(np.uint8)
