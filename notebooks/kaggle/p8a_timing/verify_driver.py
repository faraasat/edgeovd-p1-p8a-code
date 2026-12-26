"""CLIP and SigLIP scores for stored boxes (docs/phases/p8a-verifier-prereg.md). driver.py | driver.py part K OF [LIMIT]"""
import json, os, pathlib, subprocess, sys, time
import numpy as np
OUT, IN = pathlib.Path("/kaggle/working"), pathlib.Path("/kaggle/input")
MODELS = {"clip": "openai/clip-vit-base-patch32", "siglip": "google/siglip-base-patch16-224"}

def crop_box(box, w, h, context=0.15, min_side=16):  # copy of src/llmcv/verify.py
    x0, y0, x1, y1 = [float(v) for v in box]; pw, ph = (x1 - x0) * context, (y1 - y0) * context
    x0, x1, y0, y1 = x0 - pw, x1 + pw, y0 - ph, y1 + ph
    if x1 - x0 < min_side: cx = (x0 + x1) / 2; x0, x1 = cx - min_side / 2, cx + min_side / 2
    if y1 - y0 < min_side: cy = (y0 + y1) / 2; y0, y1 = cy - min_side / 2, cy + min_side / 2
    x0, y0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0))); x1, y1 = min(w, int(np.ceil(x1))), min(h, int(np.ceil(y1)))
    return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)

def models(names):
    import torch, torch.nn.functional as F, transformers
    M = {}
    for n, h in MODELS.items():
        proc, model = transformers.AutoProcessor.from_pretrained(h), transformers.AutoModel.from_pretrained(h).cuda().eval()
        kw, g = ({"padding": "max_length", "max_length": 64} if n == "siglip" else {"padding": True}), lambda o: o if torch.is_tensor(o) else o.pooler_output
        with torch.no_grad():
            t = torch.cat([g(model.get_text_features(**proc(text=[f"a photo of a {x}." for x in names[i:i + 128]], return_tensors="pt", **kw).to("cuda"))) for i in range(0, len(names), 128)])
        ip = proc.image_processor; M[n] = dict(proc=proc, t=(t / t.norm(dim=-1, keepdim=True)).float(), s=model.logit_scale.exp().item(), b=model.logit_bias.item() if hasattr(model, "logit_bias") else 0.0,
            mu=torch.tensor(ip.image_mean).view(3, 1, 1).cuda(), sd=torch.tensor(ip.image_std).view(3, 1, 1).cuda(), g=g, model=model)
    def prep(n, x):  # x: crop [3,h,w] in 0..1. CLIP: short side to 224 and centre crop; SigLIP: squeezed to 224 x 224
        h, w = x.shape[1:]
        if n == "clip": r = 224 / min(h, w); size = (max(224, int(h * r)), max(224, int(w * r)))
        else: size = (224, 224)
        y = F.interpolate(x[None] * 255, size=size, mode="bicubic", antialias=True, align_corners=False)[0].round().clamp(0, 255) / 255
        a, b = (y.shape[1] - 224) // 2, (y.shape[2] - 224) // 2
        return (y[:, a:a + 224, b:b + 224] - M[n]["mu"]) / M[n]["sd"]
    def score(n, X, c):
        with torch.no_grad(): f = M[n]["g"](M[n]["model"].get_image_features(pixel_values=torch.stack(X))).float()
        f = f / f.norm(dim=-1, keepdim=True); return (M[n]["s"] * (f * M[n]["t"][torch.as_tensor(c, device="cuda")]).sum(1) + M[n]["b"]).cpu().numpy()
    return prep, score, M
