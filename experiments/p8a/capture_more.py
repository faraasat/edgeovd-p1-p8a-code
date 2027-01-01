"""P8, Part A of docs/phases/p8a-more-detectors-prereg.md: detection pools of four more detectors. Measurement only.

  python capture_more.py setup DET                      # clone, weights, python packages
  python capture_more.py run DET OUT [--set=tune] [--n=200] [--shard=50] [--official] [--stop-after=SECONDS] [--full]
  python capture_more.py score DET OUT [--set=tune]     # quick AP of what is there
DET: omdet | detic | regionclip | ovdino. Env: W (work folder), LVIS (annotation json). One finished shard is one file, and a
rerun continues after the last one. Compiled parts of detectron2 and detrex are replaced by stubs or by their own Python versions.
"""
from __future__ import annotations

import io
import json
import os
import pathlib
import subprocess
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
FULL = "--full" in sys.argv  # the full run: only what the rules need (no "native" texts; OmDet in groups of 40 for every wording; OV-DINO bare names on 2,000 images)
W = pathlib.Path(os.environ.get("W", "/content/w"))
LVIS = os.environ.get("LVIS", str(W / "lvis_v1_val.json"))
K, POOL, NC = 12000, 1000, 1203
IOUS = (0.5, 0.6, 0.7, 0.8)
for a, b in (("float", float), ("int", int), ("bool", bool), ("object", object)):  # names old code still uses
    if a not in np.__dict__:
        setattr(np, a, b)


def sh(c):
    print(">>", c[:160], flush=True)
    subprocess.run(c, shell=True, check=True)


def stub(name, **k):
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].__dict__.update(k)


def old_names(root):
    """small parts that the 2021 to 2023 code expects and current Python packages no longer have"""
    from PIL import Image

    if not hasattr(Image, "LINEAR"):
        Image.LINEAR = Image.BILINEAR

    def resource_filename(pkg, f):  # both projects keep their settings in <root>/configs
        f = f[len("configs/"):] if f.startswith("configs/") else f
        return str(root / "configs" / f)

    import torch

    torch.ops.detectron2.nms_rotated = None  # looked up on import, never called here
    np.lib.pad = np.pad
    stub("detectron2._C")
    stub("pkg_resources", resource_filename=resource_filename)
    stub("diffdist")


def get(url, f):
    if not pathlib.Path(f).exists():
        sh(f"wget -q -O '{f}.part' '{url}' && mv '{f}.part' '{f}'")


# ------------------------------------------------------------------ setup
def setup(det):
    W.mkdir(parents=True, exist_ok=True)
    if not pathlib.Path(LVIS).exists():
        sh(f"cd {W} && wget -q https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip && unzip -q -o lvis_v1_val.json.zip")
    pip = f"{sys.executable} -m pip install -q "
    if det != "omdet":
        sh(pip + "yacs iopath 'omegaconf>=2.1' hydra-core cloudpickle tabulate termcolor pycocotools lvis addict ftfy regex gdown open_clip_torch")
        sh(pip + "--no-deps fvcore portalocker fairscale")
    if det == "detic":
        if not (W / "Detic").exists():
            sh(f"cd {W} && git clone -q --depth 1 https://github.com/facebookresearch/detectron2 && git clone -q --depth 1 https://github.com/facebookresearch/Detic && cd Detic && git submodule update -q --init --depth 1")
        sh(pip + f"--no-deps --target {W}/timm054 timm==0.5.4")
        get("https://dl.fbaipublicfiles.com/detic/Detic_LbaseI_CLIP_R5021k_640b64_4x_ft4x_max-size.pth", W / "detic.pth")
    if det == "regionclip":
        if not (W / "RegionCLIP").exists():
            sh(f"cd {W} && git clone -q --depth 1 https://github.com/microsoft/RegionCLIP")
        import gdown

        want = ("regionclip_finetuned-lvis_rn50.pth", "rpn_lvis_866_lsj.pth", "lvis_866_base_cls_emb.pth", "lvis_1203_cls_emb.pth")
        if not all((W / f).exists() for f in want):
            fs = gdown.download_folder(id="1hzrJBvcCrahoRcqJRqzkIGFO_HUSJIii", skip_download=True, quiet=True)
            for f in fs:
                n = pathlib.Path(f.path).name
                if n in want and not (W / n).exists():
                    print(f.path, gdown.download(id=f.id, output=str(W / n), quiet=True), flush=True)
        assert all((W / f).exists() for f in want), sorted(p.name for p in W.iterdir())
    if det == "ovdino":
        if not (W / "OV-DINO").exists():
            sh(f"cd {W} && git clone -q --depth 1 --filter=blob:limit=2m https://github.com/wanghao9610/OV-DINO")
        sh(pip + "einops timm transformers scipy wandb")
        get("https://huggingface.co/hao9610/OV-DINO/resolve/main/ovdino_swint_ogc-coco50.2_lvismv40.1_lvis32.9.pth", W / "ovdino.pth")


# ------------------------------------------------------------------ texts
def wordings(meta):
    """{wording: (flat texts, class of each text)}"""
    n, r = meta["names"], list(range(NC))
    return {"name": (n, r), "photo": ([f"a photo of a {x}" for x in n], r),
            "syn": ([s for ss in meta["syns"] for s in ss], [i for i, ss in enumerate(meta["syns"]) for _ in ss])}


def mean_by_class(e, own, torch):
    e = e / e.norm(dim=-1, keepdim=True)
    m = torch.zeros(NC, e.shape[1], device=e.device).index_add_(0, torch.tensor(own, device=e.device), e)
    return m / m.norm(dim=-1, keepdim=True)


def clip_embed(arch, texts, dev, torch):
    import open_clip

    m, _, _ = open_clip.create_model_and_transforms(arch, pretrained="openai", force_quick_gelu=True)
    m, tok, out = m.to(dev).float().eval(), open_clip.get_tokenizer(arch), []
    with torch.no_grad():
        for i in range(0, len(texts), 256):
            out.append(m.encode_text(tok(texts[i:i + 256]).to(dev)))
    e = torch.cat(out).float()
    return e / e.norm(dim=-1, keepdim=True)


def check_embed(tag, mine, theirs, torch):
    a, b = mine / mine.norm(dim=-1, keepdim=True), theirs / theirs.norm(dim=-1, keepdim=True)
    s = a @ b.T
    hit = (s.argmax(1) == torch.arange(len(s), device=s.device)).float().mean()
    print(f"TEXT {tag}: mean cosine with the published file {s.diagonal().mean():.4f}, own class nearest {hit:.3f}", flush=True)


# ------------------------------------------------------------------ detectors: __call__(rgb) -> {wording: (box px [n,4], prob [n,1203])}
def d2_input(img, torch, short=800, long=1333):
    from PIL import Image

    h, w = img.shape[:2]
    s = short / min(h, w)
    nh, nw = (short, s * w) if h < w else (s * h, short)
    if max(nh, nw) > long:
        q = long / max(nh, nw)
        nh, nw = nh * q, nw * q
    nh, nw = int(nh + 0.5), int(nw + 0.5)
    a = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
    return {"image": torch.from_numpy(a.copy()).permute(2, 0, 1), "height": h, "width": w}, torch.tensor([w / nw, h / nh] * 2)


class Detic:
    def __init__(self, meta, dev):
        import torch

        self.t, self.dev = torch, dev
        sys.path[:0] = [str(W / "timm054"), str(W / "detectron2"), str(W / "Detic"), str(W / "Detic/third_party/CenterNet2")]
        old_names(W / "detectron2")
        import open_clip.tokenizer as ot

        stub("clip")
        stub("clip.simple_tokenizer", SimpleTokenizer=ot.SimpleTokenizer)
        os.chdir(W / "Detic")
        from centernet.config import add_centernet_config
        from detectron2.checkpoint import DetectionCheckpointer
        from detectron2.config import get_cfg
        from detectron2.modeling import build_model
        from detic.config import add_detic_config
        from detic.modeling.utils import reset_cls_test
        import detic.modeling.roi_heads.detic_roi_heads as R

        cfg = get_cfg()
        add_centernet_config(cfg)
        add_detic_config(cfg)
        cfg.merge_from_file("configs/Detic_LbaseI_CLIP_R5021k_640b64_4x_ft4x_max-size.yaml")
        cfg.MODEL.DEVICE, cfg.MODEL.MASK_ON = dev, False
        cfg.MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH = "datasets/metadata/lvis_v1_clip_a+cname.npy"
        self.m = build_model(cfg).eval()
        r = DetectionCheckpointer(self.m).load(str(W / "detic.pth"))
        print("not loaded:", getattr(r, "missing_keys", None), flush=True)
        nat = torch.tensor(np.load(cfg.MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH), dtype=torch.float32, device=dev)
        check_embed("detic 'a {name}'", clip_embed("ViT-B-32", [f"a {n}" for n in meta["names"]], dev, torch), nat, torch)
        w = {k: mean_by_class(clip_embed("ViT-B-32", tx, dev, torch), own, torch) for k, (tx, own) in wordings(meta).items()}
        nat = nat / nat.norm(dim=-1, keepdim=True)
        if not FULL:
            w["native"] = nat
        self.keys, self.cap, self.orig = list(w), {}, R.fast_rcnn_inference
        self.all, self.nat, self.reset = torch.cat(list(w.values())).T, nat.T, reset_cls_test

        def hook(boxes, scores, shapes, *a, **k):
            self.cap = {"box": boxes[0], "prob": scores[0][:, :-1], "shape": shapes[0]}
            if self.off:
                return self.orig(boxes, scores, shapes, *a, **k)
            return self.orig(boxes, [s[:, :2] * 0 for s in scores], shapes, *a, **k)

        R.fast_rcnn_inference, self.off = hook, False
        reset_cls_test(self.m, self.all, self.all.shape[1])

    def __call__(self, img):
        x, sc = d2_input(img, self.t)
        self.m.inference([x], do_postprocess=False)
        b = clip_box(self.cap["box"], self.cap["shape"]) * sc.to(self.dev)
        return {k: (b, self.cap["prob"][:, i * NC:(i + 1) * NC]) for i, k in enumerate(self.keys)}

    def official(self, img):
        self.off = True
        self.reset(self.m, self.nat, NC)
        x, _ = d2_input(img, self.t)
        r = self.m.inference([x])[0]["instances"]
        self.reset(self.m, self.all, self.all.shape[1])
        self.off = False
        return r.pred_boxes.tensor, r.scores, r.pred_classes


def clip_box(b, shape):
    h, w = shape
    b = b.clone()
    b[:, 0::2] = b[:, 0::2].clamp(0, w)
    b[:, 1::2] = b[:, 1::2].clamp(0, h)
    return b


class RegionCLIP:
    def __init__(self, meta, dev):
        import torch

        self.t, self.dev = torch, dev
        sys.path.insert(0, str(W / "RegionCLIP"))
        old_names(W / "RegionCLIP")
        os.chdir(W / "RegionCLIP")
        from detectron2.checkpoint import DetectionCheckpointer
        from detectron2.config import get_cfg
        from detectron2.modeling import build_model
        import detectron2.modeling.roi_heads.fast_rcnn as F

        cfg = get_cfg()
        cfg.merge_from_file("configs/LVISv1-InstanceSegmentation/CLIP_fast_rcnn_R_50_C4.yaml")
        cfg.merge_from_list(["MODEL.WEIGHTS", str(W / "regionclip_finetuned-lvis_rn50.pth"), "MODEL.DEVICE", dev,
                             "MODEL.CLIP.OFFLINE_RPN_CONFIG", "configs/LVISv1-InstanceSegmentation/mask_rcnn_R_50_FPN_1x.yaml",
                             "MODEL.CLIP.BB_RPN_WEIGHTS", str(W / "rpn_lvis_866_lsj.pth"),
                             "MODEL.CLIP.TEXT_EMB_PATH", str(W / "lvis_866_base_cls_emb.pth"),
                             "MODEL.CLIP.OPENSET_TEST_TEXT_EMB_PATH", str(W / "lvis_1203_cls_emb.pth"),
                             "MODEL.CLIP.OFFLINE_RPN_LSJ_PRETRAINED", True, "MODEL.ROI_HEADS.SOFT_NMS_ENABLED", True, "MODEL.MASK_ON", False])
        self.m = build_model(cfg).eval()
        ck = DetectionCheckpointer(self.m, bb_rpn_weights=False)
        r = ck.load(cfg.MODEL.WEIGHTS)
        print("not loaded:", [k for k in getattr(r, "missing_keys", []) or []][:12], flush=True)
        # the second file holds only the box proposals; loading it sets the running mean and variance of the class network to 0 and 1
        own = {k: v.clone() for k, v in self.m.state_dict().items() if not k.startswith("offline")}
        off0 = {k: v.clone() for k, v in self.m.state_dict().items() if k.startswith("offline")}
        DetectionCheckpointer(self.m, bb_rpn_weights=True).load(cfg.MODEL.CLIP.BB_RPN_WEIGHTS)
        now = self.m.state_dict()
        hurt = [k for k, v in own.items() if not torch.equal(v, now[k])]
        for k in hurt:
            now[k].copy_(own[k])
        now = self.m.state_dict()
        assert all(torch.equal(v, now[k]) for k, v in own.items())
        print(f"load: {len(hurt)} values of the class network put back, e.g. {hurt[:2]}; {sum(not torch.equal(v, now[k]) for k, v in off0.items())} of {len(off0)} proposal values changed by the second file", flush=True)
        nat = torch.load(W / "lvis_1203_cls_emb.pth", map_location=dev).float()
        self.w = {k: mean_by_class(clip_embed("RN50", tx, dev, torch), own, torch) for k, (tx, own) in wordings(meta).items()}
        check_embed("regionclip bare name", self.w["name"], nat, torch)
        self.off, self.cap = False, {}
        if not FULL:
            self.w["native"] = nat
        bp, orig = self.m.roi_heads.box_predictor, F.fast_rcnn_inference
        fwd, inf = bp.forward, bp.inference

        def forward(x):
            self.x = x
            return fwd(x)

        def hook(boxes, scores, shapes, *a, **k):
            ok = torch.isfinite(scores[0]).all(1) & torch.isfinite(boxes[0]).all(1)  # as in the official code: boxes with negative objectness go
            self.cap = {"box": boxes[0][ok], "prob": scores[0][ok, :-1], "shape": shapes[0]}
            return orig(boxes, scores, shapes, *a, **k) if self.off else ([], [])

        def inference(preds, props):
            if self.off:
                return inf(preds, props)
            self.res = {}
            for k, v in self.w.items():
                bp.test_cls_score.weight.data = v
                inf(fwd(self.x), props)
                self.res[k] = self.cap
            bp.test_cls_score.weight.data = nat
            raise StopIteration  # the rest of the forward pass is not needed

        F.fast_rcnn_inference, bp.forward, bp.inference = hook, forward, inference
        import detectron2.layers.soft_nms as S

        soft = S._soft_nms

        def soft_cpu(kind, iou, boxes, scores, *a, **k):  # the original mixes a CPU index with GPU boxes, which current PyTorch refuses
            r = soft(kind, iou, boxes.cpu(), scores.cpu(), *a, **k)
            return tuple(v.to(boxes.device) for v in r)

        S._soft_nms = soft_cpu

    def __call__(self, img):
        x, sc = d2_input(img, self.t)
        try:
            self.m.inference([x], do_postprocess=False)
        except StopIteration:
            pass
        return {k: (clip_box(c["box"], c["shape"]) * sc.to(self.dev), c["prob"]) for k, c in self.res.items()}

    def official(self, img):
        self.off = True
        x, _ = d2_input(img, self.t)
        r = self.m.inference([x])[0]["instances"]
        self.off = False
        return r.pred_boxes.tensor, r.scores, r.pred_classes


def groups_of(n, size):
    """groups of ``size`` class ids; the last one is filled up by repeating its last id, which changes no maximum"""
    g = [list(range(i, min(i + size, n))) for i in range(0, n, size)]
    return [x + [x[-1]] * (size - len(x)) for x in g]


class OmDet:
    def __init__(self, meta, dev):
        import torch
        import transformers as tf

        self.t, self.dev, name = torch, dev, "omlab/omdet-turbo-swin-tiny-hf"
        self.p, self.m = tf.AutoProcessor.from_pretrained(name), tf.OmDetTurboForObjectDetection.from_pretrained(name).to(dev).eval()
        self.names, tok = meta["names"], self.p.tokenizer
        enc = lambda tx: tok(tx, padding="max_length", truncation=True, max_length=77, return_tensors="pt").to(dev)
        self.task = lambda names: self.m.get_cached_task_embeddings(*[enc(["Detect " + ", ".join(names) + "."])[k] for k in ("input_ids", "attention_mask")])
        self.cls = {}
        for k, (tx, own) in wordings(meta).items():
            e = []
            for i in range(0, len(tx), 128):
                q = enc(tx[i:i + 128])
                e.append(self.m.get_cached_class_embeddings(q.input_ids, q.attention_mask))
            e = torch.cat(e)
            self.cls[k] = e if k != "syn" else mean_by_class(e, own, torch) * e.norm(dim=-1).mean()
        self.one = {k: self.task(wordings(meta)[k][0][:NC] if k != "syn" else meta["names"]) for k in self.cls}
        self.g = groups_of(NC, 40)
        self.gt = {}
        for k in self.cls if FULL else ("name",):  # the task text lists the names of the group in the same wording as the one-pass version
            tx = wordings(meta)["name" if k == "syn" else k][0]
            gt = [self.task([tx[c] for c in g]) for g in self.g]
            self.gt[k] = torch.cat([a for a, _ in gt], 1), torch.cat([b for _, b in gt], 0)

    def _px(self, o, hw):
        c, s = o.decoder_coords[-1], o.decoder_classes[-1].sigmoid()
        b = self.t.cat([c[..., :2] - c[..., 2:] / 2, c[..., :2] + c[..., 2:] / 2], -1).clamp(0, 1)
        return b * self.t.tensor([hw[1], hw[0]] * 2, device=self.dev), s

    def __call__(self, img):
        x = self.p.image_processor(images=img, return_tensors="pt")["pixel_values"].to(self.dev)
        f = self.m.encoder(self.m.vision_backbone(x), return_dict=True).extracted_states
        out = {}
        for k, e in () if FULL else self.cls.items():
            b, s = self._px(self.m.decoder(f, e[:, None], *self.one[k], return_dict=True), img.shape)
            out[k] = (b[0], s[0])
        n = len(self.g)
        for k, (gtask, gmask) in self.gt.items():
            ce = self.t.stack([self.cls[k][g] for g in self.g], 1)  # [40, groups, dim]
            b, s = self._px(self.m.decoder([z.expand(n, -1, -1, -1) for z in f], ce, gtask, gmask, return_dict=True), img.shape)
            out[k if FULL else "g40"] = scatter(b, s, self.g, self.t)
        return out

    def official(self, img):
        i = self.p(img, text=[self.names], return_tensors="pt").to(self.dev)
        r = self.p.post_process_grounded_object_detection(self.m(**i), text_labels=[self.names], threshold=0.0, nms_threshold=0.5, target_sizes=[img.shape[:2]], max_num_det=300)[0]
        return r["boxes"], r["scores"], r["labels"]


def scatter(b, s, g, torch):
    """[groups, q, 4] and [groups, q, size] -> boxes [groups*q, 4], prob [groups*q, 1203] (0 where a box was not asked about a class)"""
    n, q, z = s.shape
    p = torch.zeros(n * q, NC, device=s.device)
    for i, c in enumerate(g):
        u = list(dict.fromkeys(c))
        p[i * q:(i + 1) * q, u[0]:u[-1] + 1] = s[i, :, :len(u)]
    return b.reshape(-1, 4), p


class OVDINO:
    def __init__(self, meta, dev):
        import torch

        self.t, self.dev, r = torch, dev, W / "OV-DINO/ovdino"
        sys.path[:0] = [str(r), str(r / "detectron2-717ab9")]
        old_names(r)
        stub("detrex._C")
        os.chdir(r)
        from detectron2.config import LazyConfig, instantiate
        from transformers import PreTrainedTokenizerBase as T

        if not hasattr(T, "batch_encode_plus"):
            T.batch_encode_plus = T.__call__
        import detrex.layers.multi_scale_deform_attn as A

        A.MultiScaleDeformableAttnFunction = types.SimpleNamespace(apply=lambda v, sh_, st, loc, w, im: A.multi_scale_deformable_attn_pytorch(v, sh_, loc, w))
        if dev == "cpu":  # code test only: the text model calls .cuda() itself
            torch.Tensor.cuda = lambda x, *a, **k: x
        cfg = LazyConfig.load("projects/ovdino/configs/ovdino_swin_tiny224_bert_base_eval_lvis.py")
        cfg.model.device = dev
        self.m = instantiate(cfg.model).to(dev).eval()
        sd = torch.load(W / "ovdino.pth", map_location="cpu", weights_only=False)
        print("load:", str(self.m.load_state_dict(sd.get("model", sd), strict=False))[:600], flush=True)
        self.g, self.txt = groups_of(NC, 40), {}
        m, enc = self.m, self.m.transformer.encoder.forward
        for k, tpl in (("name", "identity"), ("native", "full"))[:1 if FULL else 2]:
            m.inference_template, e = tpl, []
            for i in range(0, NC, 40):
                nm = meta["names"][i:i + 40]
                _, tx = m.preprocess_image_and_name([{"image": torch.zeros(3, 32, 32), "category_names": nm}])
                q = torch.stack([m.language_backbone(t) for t in tx]).mean(1) if isinstance(tx[0], list) else m.language_backbone(tx)
                e.append(q.reshape(len(nm), -1))
            self.txt[k] = torch.cat(e)
        m.inference_template = "full"

        def once(**k):  # the image encoder does not see the names, so it runs once and is shared by all groups
            n = k["query"].shape[0]
            return enc(**{a: (v[:1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == n and a not in ("spatial_shapes", "level_start_index") else v) for a, v in k.items()}).expand(n, -1, -1)

        self.enc, self.once = enc, once
        self.names = meta["names"]

    def __call__(self, img):
        t, m, n = self.t, self.m, len(self.g)
        from detrex.utils import inverse_sigmoid

        x, _ = d2_input(img, t)
        x = m.normalizer(x["image"].to(self.dev))[None]
        fs = m.neck(m.backbone(x))
        ms = [t.zeros(1, *f.shape[-2:], dtype=t.bool, device=self.dev) for f in fs]
        ps = [m.position_embedding(z) for z in ms]
        ex = lambda v: [a.expand(n, *a.shape[1:]) for a in v]
        m.transformer.encoder.forward, out = self.once, {}
        for k, e in self.txt.items():
            te = t.stack([e[g] for g in self.g])
            st, r0, rs, _, _ = m.transformer(ex(fs), ex(ms), ex(ps), (None, None), attn_masks=[None] * 3, class_embed=te)
            L = st.shape[0] - 1
            s = m.class_embed[L](st[L], te).sigmoid().sqrt()
            c = (m.bbox_embed[L](st[L]) + inverse_sigmoid(rs[L - 1])).sigmoid()
            b = t.cat([c[..., :2] - c[..., 2:] / 2, c[..., :2] + c[..., 2:] / 2], -1).clamp(0, 1) * t.tensor([img.shape[1], img.shape[0]] * 2, device=self.dev)
            out[k] = scatter(b, s, self.g, t)
        m.transformer.encoder.forward = self.enc
        return out

    def official(self, img):
        x, _ = d2_input(img, self.t)
        r = [self.m([{**x, "category_names": self.names[i:i + 40], "category_start_index": i, "chunk_index": i // 40}])[0]["instances"] for i in range(0, NC, 40)]
        return self.t.cat([a.pred_boxes.tensor for a in r]), self.t.cat([a.scores for a in r]), self.t.cat([a.pred_classes for a in r])


DET = {"omdet": OmDet, "detic": Detic, "regionclip": RegionCLIP, "ovdino": OVDINO}


# ------------------------------------------------------------------ run
def pools(box, prob, ious, agn, torch, tv):
    q = prob.flatten()
    n = min(K, int((q > 0).sum()))
    sv, ix = torch.topk(q, n)
    b, c = box[ix // NC], ix % NC
    ob, out = b.double() + (c.double() * (b.double().max() + 1.0))[:, None], {}
    for t in ious:
        out[f"iou{t}"] = tv.ops.nms(ob, sv.double(), t)[:POOL]
    if agn:
        out["agn0.7"] = tv.ops.nms(b, sv, 0.7)[:POOL]
    return {k: (b[i], sv[i], c[i]) for k, i in out.items()}


def eligible(ann_path):
    ann = json.loads(pathlib.Path(ann_path).read_text())
    ix = {c: i for i, c in enumerate(sorted(c["id"] for c in ann["categories"]))}
    el = {im["id"]: {ix[c] for c in im["neg_category_ids"]} for im in ann["images"]}
    for a in ann["annotations"]:
        el[a["image_id"]].add(ix[a["category_id"]])
    return el


def run(det, out, which, n, shard, official, stop):
    import torch
    import torchvision as tv
    from PIL import Image

    from capture import build_meta, fetch

    out = pathlib.Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    dev, meta, el = "cuda" if torch.cuda.is_available() else "cpu", build_meta(LVIS), eligible(LVIS)
    todo = [(p, im) for p, im in enumerate(meta["images"]) if im["set"] in which.split(",")][:n or None]
    if FULL and det == "ovdino" and which == "confirm":  # the 2,000 images of the plan, in their old order
        todo = [todo[i] for i in sorted(np.random.default_rng(2).choice(len(todo), 2000, replace=False))]
    parts = [todo[i:i + shard] for i in range(0, len(todo), shard)]
    parts = [c for c in parts if not (out / f"{det}_{c[0][0]:06d}.npz").exists()]
    t0 = time.time()
    with torch.no_grad():
        D = DET[det](meta, dev)
        print(f"READY {det} {dev} torch {torch.__version__} load {time.time() - t0:.0f}s", flush=True)
        ex, tick = ThreadPoolExecutor(24), time.time()
        fut = [[ex.submit(fetch, im["url"]) for _, im in c] for c in parts[:2]]
        for j, c in enumerate(parts):
            if j + 2 < len(parts):
                fut.append([ex.submit(fetch, im["url"]) for _, im in parts[j + 2]])
            rows, tm, to, t1 = {}, 0.0, 0.0, time.time()
            for (pos, im), f in zip(c, fut[j]):
                img = np.asarray(Image.open(io.BytesIO(f.result())).convert("RGB"))
                t2 = time.time()
                res = {}
                for w, (b, p) in D(img).items():
                    main = w in ("name", "g40")
                    for k, v in pools(b, p, IOUS if main else (0.5, 0.7) if w == "native" else (0.7,), main, torch, tv).items():
                        res[k if w == "name" else f"{w}_{k}"] = v
                if dev == "cuda":
                    torch.cuda.synchronize()
                tm += time.time() - t2
                if official:
                    t2 = time.time()
                    b, s, l = D.official(img)
                    o = s.argsort(descending=True)
                    res["official"] = (b[o], s[o], l[o])
                    to += time.time() - t2
                ok = torch.tensor(sorted(el[im["id"]]), device=dev)
                for k, (b, s, l) in res.items():  # only what LVIS can score, with its rank among all boxes
                    i = torch.isin(l, ok).nonzero()[:, 0]
                    rows.setdefault(k, []).append((np.full(len(i), pos, np.int32), b[i].float().cpu().numpy(), s[i].float().cpu().numpy(), l[i].cpu().numpy().astype(np.int16), i.cpu().numpy().astype(np.int32), len(s)))
            fut[j] = None
            if j == 0:  # so that the log shows what was found
                print("CHECK", det, " ".join(f"{k}: {v[0][5]} boxes, {len(v[0][0])} scorable, top {np.sort(v[0][2])[::-1][:3].round(3).tolist()};" for k, v in rows.items()), flush=True)
                print("DIFF", det, " ".join(f"{k}:{abs(sum(float(r[2].sum()) for r in v) - sum(float(r[2].sum()) for r in rows['name' if 'name' in rows else 'iou0.7'])):.3f}" for k, v in rows.items()), flush=True)
            flat = {f"{k}_{a}": np.concatenate([r[i] for r in v]) for k, v in rows.items() for i, a in enumerate(("img", "box", "score", "cls", "rank"))}
            f = out / f"{det}_{c[0][0]:06d}.npz"
            np.savez_compressed(str(f) + ".part.npz", pos=np.array([p for p, _ in c]), **flat)
            os.replace(str(f) + ".part.npz", f)
            mem = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0
            print(f"SAVED {det} {j + 1}/{len(parts)} images {len(c)} detector {1000 * tm / len(c):.0f} ms/img official {1000 * to / len(c):.0f} ms/img wall {1000 * (time.time() - t1) / len(c):.0f} ms/img mem {mem:.1f} GB {f.stat().st_size // 1024} KB", flush=True)
            if stop and time.time() - tick > stop:
                print("STOP time limit", flush=True)
                break


def score(det, out, which):
    from llmcv.cascade import LvisFast

    from capture import build_meta

    fs = [np.load(f) for f in sorted(pathlib.Path(out).glob(f"{det}_*.npz"))]
    meta, pos = build_meta(LVIS), np.concatenate([f["pos"] for f in fs])
    L = LvisFast(json.loads(pathlib.Path(LVIS).read_text()), [meta["images"][p]["id"] for p in pos])
    at = {int(p): i for i, p in enumerate(pos)}
    res = {"images": len(pos)}
    for k in sorted({a[:-6] for a in fs[0].files if a.endswith("_score")}):
        g = {a: np.concatenate([f[f"{k}_{a}"] for f in fs]) for a in ("img", "box", "score", "cls", "rank")}
        for B in (100, 300, 1000):
            m = g["rank"] < B
            if not m.any():  # no box of a scorable class in this small sample
                print("CHECK", det, k, B, "no scorable boxes", flush=True)
                res[f"{k}@{B}"] = None
                continue
            L.set_detections(np.array([at[int(i)] for i in g["img"][m]]), g["cls"][m], g["box"][m])
            res[f"{k}@{B}"] = [round(100 * float(x), 2) for x in L.ap(g["score"][m])[0]]
    print("AP", det, json.dumps(res), flush=True)
    (pathlib.Path(out) / f"{det}_ap.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    import faulthandler

    faulthandler.dump_traceback_later(float(os.environ.get("DUMP", 1e6)), repeat=True)
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    o = dict((x[2:].split("=") + ["1"])[:2] for x in sys.argv[1:] if x.startswith("--"))
    if a[0] == "setup":
        setup(a[1])
    elif a[0] == "run":
        run(a[1], a[2], o.get("set", "tune"), int(o.get("n", 0)), int(o.get("shard", 50)), "official" in o, float(o.get("stop-after", 0)))
    else:
        score(a[1], a[2], o.get("set", "tune"))
