"""Input-gradient saliency (all models) and Grad-CAM (CNN-type models)."""
import numpy as np, torch
import torch.nn.functional as F
from src.attacks.base import margins


def saliency(model, x, y, dev):
    xb = torch.as_tensor(x, dtype=torch.float32, device=dev).unsqueeze(0).requires_grad_(True)
    m = margins(model.eval()(xb), int(y))[0]; g, = torch.autograd.grad(m, xb); return g[0].abs().cpu().numpy()


def gradcam(model, x, y, dev):
    layer = model.gradcam_layer(); store = {}
    h = layer.register_forward_hook(lambda mod, i, o: store.__setitem__("a", o))
    xb = torch.as_tensor(x, dtype=torch.float32, device=dev).unsqueeze(0)
    m = margins(model.eval()(xb), int(y))[0]; a = store["a"]; h.remove()
    g, = torch.autograd.grad(m, a); w = g.mean((2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1, keepdim=True)); cam = F.interpolate(cam, size=(28, 28), mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().cpu().numpy(); return cam / (cam.max() + 1e-12)
