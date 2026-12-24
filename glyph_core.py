"""Glyph — visual handwritten word recognition & local, reversible personalization.

Self-contained single-module implementation covering:
  1. macOS arm64 sysctlbyname preflight (runs safely before importing PyTorch)
  2. Image normalization (32×W grayscale ink strips) & CTC alphabet/decoding
  3. Neural recognizers: CRNN (v1) and SE-CRNNv2 (v2), unrestricted CTC loss
  4. Weight-frozen writer conditioning: FiLM visual gradients (1,920-d / 2,688-d) + frame memory
  5. Stateless inference, alignment-free CTC-rescoring ensemble, and training helpers
  6. Local, bounded, atomic, exactly reversible user profiles (GlyphEngine)

No dictionary, spellchecker, semantic correction, language model, or cloud uploads.
"""
from __future__ import annotations

import base64
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import ctypes
from dataclasses import asdict, dataclass, field
import errno
import fcntl
import hashlib
import importlib.metadata
from itertools import groupby
import json
import math
import os
from pathlib import Path
import platform
import secrets
import string
import sys
import tempfile
from threading import RLock
import zlib

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent

# =============================================================================
# 1. macOS arm64 Preflight Guard (NEVER imports PyTorch)
# =============================================================================

_REQUIRED_SYSCTL = (
    "hw.optional.armv8_1_atomics",
    "hw.optional.floatingpoint",
    "hw.optional.neon",
    "hw.optional.armv8_crc32",
    "hw.optional.arm.FEAT_JSCVT",
)
_OPTIONAL_SYSCTL = (
    "hw.ncpu", "hw.cacheconfig", "hw.l1icachesize", "hw.l1dcachesize",
    "hw.l2cachesize", "hw.l3cachesize", "hw.optional.arm.FEAT_FP16",
    "hw.optional.arm.FEAT_SME", "hw.perflevel1.logicalcpu",
)


def probe_sysctl(keys=_REQUIRED_SYSCTL) -> dict[str, str]:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return {}
    libc = ctypes.CDLL(None, use_errno=True)
    get = libc.sysctlbyname
    get.argtypes = [
        ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p, ctypes.c_size_t,
    ]
    get.restype = ctypes.c_int
    out = {}
    for key in keys:
        buf = ctypes.create_string_buffer(512)
        size = ctypes.c_size_t(8 if key in _REQUIRED_SYSCTL else len(buf))
        rc = get(key.encode("ascii"), buf, ctypes.byref(size), None, 0)
        code = ctypes.get_errno() if rc else 0
        out[key] = "OK" if rc == 0 else errno.errorcode.get(code, str(code))
    return out


def ensure_safe() -> None:
    """Stop cleanly before PyTorch import if macOS sandbox blocks CPU feature reads."""
    checks = probe_sysctl(_REQUIRED_SYSCTL)
    failed = [k for k in _REQUIRED_SYSCTL if checks.get(k, "OK") != "OK"]
    if failed:
        raise RuntimeError(
            "Stopped before importing PyTorch. macOS denied required CPU feature reads: "
            + ", ".join(failed)
            + ". Run in an ordinary macOS Terminal outside the restrictive sandbox."
        )


def preflight_report() -> dict:
    checks = probe_sysctl(_REQUIRED_SYSCTL + _OPTIONAL_SYSCTL)
    return dict(
        interpreter=sys.executable,
        python=platform.python_version(),
        arch=platform.machine(),
        os=platform.mac_ver()[0],
        torch_version=importlib.metadata.version("torch"),
        sysctl=checks,
        failed_required=[k for k in _REQUIRED_SYSCTL if checks.get(k, "OK") != "OK"],
        torch_imported="torch" in sys.modules,
    )


ensure_safe()

import torch
from torch import nn
from torch.nn import functional as F

# =============================================================================
# 2. Preprocessing, Alphabet, CTC Decoding & Edit Metrics
# =============================================================================

ALPHABET = string.digits + string.ascii_uppercase + string.ascii_lowercase + """!"#&'()*+,-./:;?"""
INDEX = {c: i + 1 for i, c in enumerate(ALPHABET)}  # 0 is reserved for the CTC blank
HEIGHT = 32
STRIDE = 4
MAX_WIDTH = 384
BUCKETS = (32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384)


def valid_text(text: str) -> bool:
    return (
        isinstance(text, str)
        and 0 < len(text) <= 64
        and all(c in INDEX for c in text)
        and any(c.isalnum() for c in text)
    )


def encode_text(text: str) -> list[int]:
    if not valid_text(text):
        raise ValueError("Expected one case-sensitive single word containing a letter or digit.")
    return [INDEX[c] for c in text]


def min_ctc_steps(text: str) -> int:
    """Repeated adjacent characters need a blank frame between them: 'oo' -> 3 steps."""
    return len(text) + sum(a == b for a, b in zip(text, text[1:]))


def bucket_width(width: int) -> int:
    if not 1 <= width <= MAX_WIDTH:
        raise ValueError(f"Invalid strip width: {width}")
    return next(b for b in BUCKETS if b >= width)


def to_grayscale(image) -> Image.Image:
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            return to_grayscale(im)
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8 or image.ndim not in (2, 3):
            raise ValueError("Expected uint8 grayscale or RGB array")
        image = Image.fromarray(image)
    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL Image, uint8 numpy array, or file path")
    im = ImageOps.exif_transpose(image)
    if "A" in im.getbands() or "transparency" in im.info:
        rgba = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
    return im.convert("L")


def trim_margin(image) -> Image.Image:
    """Trim excess blank outer paper from an isolated word crop (handles either polarity)."""
    im = to_grayscale(image)
    lo, hi = im.getextrema()
    if hi - lo < 12 or min(im.size) < 2 or im.width * im.height > 16_000_000:
        raise ValueError("Expected an isolated, nonblank word crop")
    a = np.asarray(im)
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    if np.median(edge) < (lo + hi) / 2:
        im = ImageOps.invert(im)
        lo, hi = im.getextrema()
    ink = im.point(lambda p: 255 if p < lo + 0.60 * (hi - lo) else 0)
    box = ink.getbbox()
    if box is None:
        raise ValueError("No ink found in image")
    left, top, right, bottom = box
    thr = max(2, round(0.06 * (bottom - top)))
    bounds = (
        left if left > thr else 0,
        top if top > thr else 0,
        right if im.width - right > thr else im.width,
        bottom if im.height - bottom > thr else im.height,
    )
    if bounds[2] - bounds[0] < 2 or bounds[3] - bounds[1] < 2:
        raise ValueError("Ink region is too small")
    return im.crop(bounds)


def strip(image) -> np.ndarray:
    """Normalize a word image into a 32×W uint8 white-ink-on-zero strip (W % 4 == 0)."""
    im = to_grayscale(image)
    w, h = im.size
    if min(w, h) < 2 or w * h > 16_000_000:
        raise ValueError("Invalid word image dimensions")
    lo, hi = im.getextrema()
    if hi - lo < 12:
        raise ValueError("Insufficient foreground contrast")
    hist = np.asarray(im.histogram())
    if hist[: (lo + hi) // 2].sum() > w * h * 0.65:
        im = ImageOps.invert(im)
    width = min(MAX_WIDTH - 8, max(8, round(34 * w / h)))
    ink = ImageOps.invert(ImageOps.autocontrast(im, cutoff=(0, 1)))
    resized = np.array(ink.resize((width, 28), Image.Resampling.LANCZOS))
    out = np.zeros((HEIGHT, ((width + 11) // 4) * 4), dtype=np.uint8)
    out[2:30, 4 : 4 + width] = resized
    if not out.any():
        raise ValueError("Empty word strip")
    return out


def fingerprint(arr: np.ndarray) -> str:
    h = hashlib.sha256(str(arr.shape).encode())
    h.update(arr.tobytes())
    return h.hexdigest()


def batch_images(images: list[np.ndarray], width: int | None = None) -> np.ndarray:
    width = width or bucket_width(max(x.shape[1] for x in images))
    out = np.zeros((len(images), 1, HEIGHT, width), dtype=np.uint8)
    for j, a in enumerate(images):
        out[j, 0, :, : a.shape[1]] = a
    return out


def decode(path) -> str:
    """CTC collapse: merge consecutive duplicates FIRST, then drop blank (0)."""
    return "".join(ALPHABET[i - 1] for i, _ in groupby(map(int, path)) if i)


def greedy(logits: np.ndarray, lengths: list[int]) -> list[str]:
    return [decode(row[:n]) for row, n in zip(logits.argmax(-1), lengths, strict=True)]


def _logsumexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = a if a >= b else b
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def ctc_prefix_beam_decode(logits: torch.Tensor, beam_size: int = 8) -> str:
    """Lexicon-free visual CTC prefix beam search (no language model or dictionary)."""
    beams = top_k_prefix_beams(logits, beam_size=beam_size)
    return beams[0] if beams else ""


def top_k_prefix_beams(logits: torch.Tensor, beam_size: int = 4) -> list[str]:
    """Return top-K lexicon-free visual CTC prefix beam strings (highest probability first)."""
    log_p = logits.log_softmax(-1).numpy()
    T, C = log_p.shape
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -math.inf)}
    k = min(beam_size + 2, C)
    for t in range(T):
        row = log_p[t]
        top_chars = np.argpartition(row, -k)[-k:]
        nxt: dict[tuple[int, ...], list[float]] = defaultdict(lambda: [-math.inf, -math.inf])
        for prefix, (pb, pnb) in beams.items():
            p_tot = _logsumexp(pb, pnb)
            for c in top_chars:
                c = int(c)
                lp = float(row[c])
                if c == 0:
                    nb = nxt[prefix]
                    nb[0] = _logsumexp(nb[0], p_tot + lp)
                else:
                    new_p = prefix + (c,)
                    if prefix and c == prefix[-1]:
                        nxt[prefix][1] = _logsumexp(nxt[prefix][1], pnb + lp)
                        nxt[new_p][1] = _logsumexp(nxt[new_p][1], pb + lp)
                    else:
                        nxt[new_p][1] = _logsumexp(nxt[new_p][1], p_tot + lp)
        ranked = sorted(nxt.items(), key=lambda kv: _logsumexp(kv[1][0], kv[1][1]), reverse=True)
        beams = {p: (v[0], v[1]) for p, v in ranked[:beam_size]}
    out = [
        "".join(ALPHABET[i - 1] for i in p)
        for p, _ in sorted(beams.items(), key=lambda kv: _logsumexp(kv[1][0], kv[1][1]), reverse=True)
    ]
    return [s for s in out if s]


def edits(ref: str, pred: str) -> tuple[int, int, int]:
    """Minimum Levenshtein (substitutions, insertions, deletions) with diagonal tie-break."""
    if ref == pred:
        return 0, 0, 0
    prev = [(j, 0, j, 0) for j in range(len(pred) + 1)]
    for i, c in enumerate(ref, 1):
        cur = [(i, 0, 0, i)]
        for j, d in enumerate(pred, 1):
            e, s, ins, dl = prev[j - 1]
            if c == d:
                cur.append(prev[j - 1])
            elif e <= cur[-1][0] and e <= prev[j][0]:
                cur.append((e + 1, s + 1, ins, dl))
            elif cur[-1][0] < prev[j][0]:
                e, s, ins, dl = cur[-1]
                cur.append((e + 1, s, ins + 1, dl))
            else:
                e, s, ins, dl = prev[j]
                cur.append((e + 1, s, ins, dl + 1))
        prev = cur
    return prev[-1][1:]


def evaluate_predictions(refs: list[str], preds: list[str], writers: list[str]) -> dict:
    words = chars = exact = subs = ins = dels = 0
    w_ok, w_tot = Counter(), Counter()
    for r, p, w in zip(refs, preds, writers, strict=True):
        s, a, d = edits(r, p)
        words += 1
        chars += len(r)
        exact += int(r == p)
        subs += s
        ins += a
        dels += d
        w_tot[w] += 1
        w_ok[w] += int(r == p)
    return dict(
        words=words,
        characters=chars,
        exact=exact,
        substitutions=subs,
        insertions=ins,
        deletions=dels,
        accuracy=exact / words,
        wer=1.0 - exact / words,
        cer=(subs + ins + dels) / chars,
        writers=len(w_tot),
        writer_accuracy=float(np.mean([w_ok[w] / n for w, n in w_tot.items()])),
    )


# =============================================================================
# 3. Recognizer Architectures (CRNN v1 & SE-CRNNv2) + CTC Loss
# =============================================================================

def _conv_bn_silu(cin: int, cout: int, k=3, padding=1) -> list[nn.Module]:
    return [nn.Conv2d(cin, cout, k, padding=padding, bias=False), nn.BatchNorm2d(cout), nn.SiLU()]


class Block(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.main = nn.Sequential(
            *_conv_bn_silu(cin, cout),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
        )
        self.skip = (
            nn.Identity()
            if cin == cout
            else nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))
        )

    def forward(self, x):
        return F.silu(self.skip(x) + self.main(x))


class SEBlock(nn.Module):
    """Residual conv block with lightweight Squeeze-and-Excitation channel gating."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.main = nn.Sequential(
            *_conv_bn_silu(cin, cout),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
        )
        mid = max(8, cout // 8)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(cout, mid, 1),
            nn.SiLU(),
            nn.Conv2d(mid, cout, 1),
            nn.Sigmoid(),
        )
        self.skip = (
            nn.Identity()
            if cin == cout
            else nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))
        )

    def forward(self, x):
        y = self.main(x)
        y = y * self.se(y)
        return F.silu(self.skip(x) + y)


class CRNN(nn.Module):
    """Phase 1 CNN–BiLSTM–CTC recognizer (horizontal stride = 4, 1.18M params)."""

    def __init__(self, hidden: int = 128, dropout: float = 0.2, sequence: str = "lstm", depth: int = 2):
        super().__init__()
        self.stem = nn.Sequential(*_conv_bn_silu(1, 16), *_conv_bn_silu(16, 16))
        self.trunk = nn.Sequential(
            nn.MaxPool2d(2), Block(16, 32),
            nn.MaxPool2d(2), Block(32, 64),
            nn.MaxPool2d((2, 1)), Block(64, 128),
            nn.MaxPool2d((2, 1)), nn.Dropout2d(dropout * 0.5),
            *_conv_bn_silu(128, 2 * hidden, (2, 1), 0),
        )
        self.sequence = sequence
        self.context = nn.LSTM(
            2 * hidden, hidden, num_layers=depth,
            dropout=dropout if depth > 1 else 0.0,
            batch_first=True, bidirectional=True,
        )
        self.drop = nn.Dropout(dropout)
        self.readout = nn.Linear(2 * hidden, len(ALPHABET) + 1)
        with torch.no_grad():
            self.readout.bias[0] = 2.0  # favor blank at epoch 0 for stable CTC alignment

    def visual(self, x):
        return self.trunk(self.stem(x)).squeeze(2).transpose(1, 2).contiguous()

    def contextual(self, v):
        return self.context(v)[0]

    def forward(self, x, features: bool = False):
        v = self.visual(x)
        h = self.contextual(v)
        z = self.readout(self.drop(h))
        return (z, h, v) if features else z


class CRNNv2(nn.Module):
    """Phase 2 wider SE-CRNN–BiLSTM–CTC recognizer (2.49M params)."""

    def __init__(self, hidden: int = 192, dropout: float = 0.25, depth: int = 2, use_se: bool = True):
        super().__init__()
        B = SEBlock if use_se else Block
        self.stem = nn.Sequential(*_conv_bn_silu(1, 24), *_conv_bn_silu(24, 24))
        self.trunk = nn.Sequential(
            nn.MaxPool2d(2), B(24, 48),
            nn.MaxPool2d(2), B(48, 96),
            nn.MaxPool2d((2, 1)), B(96, 160),
            nn.MaxPool2d((2, 1)), nn.Dropout2d(dropout * 0.5),
            *_conv_bn_silu(160, 2 * hidden, (2, 1), 0),
        )
        self.context = nn.LSTM(
            2 * hidden, hidden, num_layers=depth,
            dropout=dropout if depth > 1 else 0.0,
            batch_first=True, bidirectional=True,
        )
        self.drop = nn.Dropout(dropout)
        self.readout = nn.Linear(2 * hidden, len(ALPHABET) + 1)
        with torch.no_grad():
            self.readout.bias[0] = 2.0

    def visual(self, x):
        return self.trunk(self.stem(x)).squeeze(2).transpose(1, 2).contiguous()

    def contextual(self, v):
        return self.context(v)[0]

    def forward(self, x, features: bool = False):
        v = self.visual(x)
        h = self.contextual(v)
        z = self.readout(self.drop(h))
        return (z, h, v) if features else z


def ctc_loss(logits, targets, lengths, target_lengths, reduction: str = "mean"):
    """Run CTC loss on CPU (differentiable through the MPS→CPU copy)."""
    return F.ctc_loss(
        logits.cpu().log_softmax(-1).transpose(0, 1),
        targets, lengths, target_lengths,
        blank=0, zero_infinity=False, reduction=reduction,
    )


def load_checkpoint(path: str | Path, device: str = "cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("alphabet") != ALPHABET:
        raise ValueError("Incompatible checkpoint alphabet")
    fmt = state.get("format")
    if fmt == "glyph-word-1":
        model = CRNN(**state["model_config"])
    elif fmt == "glyph-phase2-1":
        model = CRNNv2(**state["model_config"]) if state["arch"] == "crnn_v2" else CRNN(**state["model_config"])
    else:
        raise ValueError(f"Unknown checkpoint format: {fmt!r}")
    model.load_state_dict(state["weights"])
    if any(not torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError("Nonfinite tensor in checkpoint")
    return model.eval().to(device).requires_grad_(False), state


def build_model(arch: str = "crnn_v2", model_config: dict | None = None, *, seed: int | None = None) -> tuple[nn.Module, dict]:
    """Construct a CRNN (v1) or CRNNv2 model with its serializable config."""
    if seed is not None:
        torch.manual_seed(seed)
    if arch == "crnn_v2":
        cfg = dict(hidden=192, dropout=0.25, depth=2, use_se=True)
        if model_config:
            cfg.update(model_config)
        return CRNNv2(**cfg), cfg
    if arch == "crnn":
        cfg = dict(hidden=128, dropout=0.2, sequence="lstm", depth=2)
        if model_config:
            cfg.update(model_config)
        return CRNN(**cfg), cfg
    raise ValueError(f"Unknown architecture: {arch!r}")


def save_checkpoint(model: nn.Module, path: str | Path, *, arch: str, model_config: dict, meta: dict | None = None) -> Path:
    """Save a model in the exact format read by load_checkpoint()."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        format="glyph-phase2-1",
        arch=arch,
        alphabet=ALPHABET,
        model_config=dict(model_config),
        weights={k: v.detach().cpu() for k, v in model.state_dict().items()},
    )
    if meta:
        payload["meta"] = meta
    torch.save(payload, out)
    return out


def sha256_file(path: str | Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# =============================================================================
# 4. Frozen-Base FiLM Conditioning & CTC Support Gradients
# =============================================================================

def bn_channels(model: nn.Module) -> list[int]:
    return [m.num_features for m in model.modules() if isinstance(m, nn.BatchNorm2d)]


def code_size(model: nn.Module) -> int:
    """Two FiLM parameters (gain, offset) per BatchNorm2d channel (1,920 for CRNN v1)."""
    return 2 * sum(bn_channels(model))


def visual_with_code(model: nn.Module, x: torch.Tensor, code: torch.Tensor) -> torch.Tensor:
    """Functional FiLM at every BatchNorm2d output: y' = y * (1 + gain) + offset.

    Leaves every global weight tensor untouched. Supports both Block and SEBlock.
    """
    if model.training:
        raise ValueError("Conditioned inference requires eval() mode")
    if code.ndim != 2 or code.shape[1] != code_size(model) or code.shape[0] not in (1, len(x)):
        raise ValueError("Incompatible writer FiLM code shape")
    pos = 0

    def walk(op, a):
        nonlocal pos
        if isinstance(op, nn.Sequential):
            for child in op:
                a = walk(child, a)
            return a
        if isinstance(op, SEBlock):
            y = walk(op.main, a)
            y = y * op.se(y)
            return F.silu(walk(op.skip, a) + y)
        if isinstance(op, Block):
            return F.silu(walk(op.main, a) + walk(op.skip, a))
        y = op(a)
        if isinstance(op, nn.BatchNorm2d):
            c = op.num_features
            gain, offset = code[:, pos : pos + 2 * c].chunk(2, dim=1)
            pos += 2 * c
            y = y * (1.0 + gain[:, :, None, None]) + offset[:, :, None, None]
        return y

    v = walk(model.trunk, walk(model.stem, x))
    if pos != code.shape[1]:
        raise ValueError("Unconsumed FiLM coordinates")
    return v.squeeze(2).transpose(1, 2).contiguous()


def conditioned(model: nn.Module, x: torch.Tensor, code: torch.Tensor | None = None):
    if code is None:
        return model(x, features=True)
    v = visual_with_code(model, x, code)
    h = model.contextual(v)
    return model.readout(h), h, v


def unit_frames(v: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    return torch.cat([F.normalize(v, dim=-1), F.normalize(h, dim=-1)], dim=-1) * (0.5 ** 0.5)


@dataclass(frozen=True)
class Evidence:
    direction: torch.Tensor
    key: torch.Tensor | None
    residual: torch.Tensor | None


@torch.enable_grad()
def extract_evidence(
    model: nn.Module,
    x: torch.Tensor,
    widths: list[int],
    texts: list[str],
    temperature: float = 2.0,
    *,
    memory: bool = True,
) -> list[Evidence]:
    """Compute per-example negative softened-CTC gradient w.r.t. zero FiLM code + frame residuals.

    Uses reduction='sum' so batching never rescales an individual example's gradient.
    """
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Evidence extraction requires a frozen eval() model")
    # PyTorch 2.16 macOS arm64 CPU singleton backward workaround (matches finite diffs at batch >= 2).
    if len(x) == 1 and x.device.type == "cpu":
        return extract_evidence(
            model, torch.cat((x, x)), [widths[0]] * 2, [texts[0]] * 2, temperature, memory=memory
        )[:1]
    labels = [encode_text(t) for t in texts]
    lengths = [int(w) // STRIDE for w in widths]
    if any(n > x.shape[-1] // STRIDE or n < min_ctc_steps(t) for n, t in zip(lengths, texts)):
        raise ValueError("Confirmed text cannot align to image width")
    code = torch.zeros(len(x), code_size(model), device=x.device, dtype=x.dtype, requires_grad=True)
    z, h, v = conditioned(model, x, code)
    softened = z.cpu() / temperature
    loss = ctc_loss(
        softened,
        torch.tensor([c for seq in labels for c in seq], dtype=torch.long),
        torch.tensor(lengths, dtype=torch.long),
        torch.tensor([len(seq) for seq in labels], dtype=torch.long),
        reduction="sum",
    )
    dz, dcode = torch.autograd.grad(loss, (softened, code))
    if not (torch.isfinite(dcode).all() and torch.isfinite(dz).all()):
        raise ArithmeticError("Nonfinite CTC alignment gradient")
    direction = -dcode.cpu()
    if memory:
        keys = unit_frames(v.detach().cpu(), h.detach().cpu())
        resid = -dz
    return [
        Evidence(
            direction[i].clone(),
            keys[i, :n].clone() if memory else None,
            resid[i, :n].clone() if memory else None,
        )
        for i, n in enumerate(lengths)
    ]


def normalize_direction(g: torch.Tensor, sizes: list[int], eps: float = 1e-4) -> torch.Tensor:
    """Per-layer RMS normalization + clamp [-3, 3] so one outlier word cannot dominate."""
    parts = []
    for part in g.split([2 * c for c in sizes], dim=-1):
        scale = (part.square().mean(dim=-1, keepdim=True) + eps * eps).sqrt()
        parts.append((part / scale).clamp(-3.0, 3.0))
    return torch.cat(parts, dim=-1)


def gradient_code(samples: list[Evidence], sizes: list[int], scale: float = 0.025, shrink: float = 4.0):
    unit = normalize_direction(torch.stack([s.direction for s in samples]), sizes)
    return scale * unit.sum(dim=0) / (len(samples) + shrink)


# =============================================================================
# 5. Personalization Rule, Local Residual Kernel & Reversible State
# =============================================================================

@dataclass(frozen=True)
class Rule:
    method: str = "gradient"
    scale: float = 0.025
    shrink: float = 4.0
    local: float = 9.0
    sharpness: float = 8.0
    minimum: int = 5
    region: str = "all"

    @property
    def need_memory(self) -> bool:
        return self.method in {"local"} or self.local > 0


@dataclass
class State:
    code: torch.Tensor | None = None
    keys: torch.Tensor | None = None
    values: torch.Tensor | None = None
    kind: str = "fixed"
    sharpness: float = 8.0


def active_frames(residual: torch.Tensor) -> torch.Tensor:
    return residual.abs().sum(dim=-1) > 0.01


def compact_evidence(ev: Evidence, rule: Rule) -> Evidence:
    if not rule.need_memory or ev.residual is None or ev.key is None:
        return Evidence(ev.direction, None, None)
    mask = active_frames(ev.residual)
    return Evidence(ev.direction, ev.key[mask].clone(), ev.residual[mask].clone())


@torch.no_grad()
def build_state(samples: list[Evidence], rule: Rule, sizes: list[int]) -> State:
    """Order-independent aggregation so deletion/editing gives exact unlearning."""
    n = len(samples)
    if not n or rule.method == "fixed" or n < rule.minimum:
        return State()
    st = State(kind=rule.method, sharpness=rule.sharpness)
    if rule.method == "gradient":
        st.code = gradient_code(samples, sizes, rule.scale, rule.shrink)
    if rule.need_memory:
        keys = torch.cat([s.key for s in samples if s.key is not None and len(s.key)])
        resid = torch.cat([s.residual for s in samples if s.residual is not None and len(s.residual)])
        if len(keys):
            mask = active_frames(resid)
            if mask.any():
                rate = rule.scale if rule.method == "local" else rule.local
                st.keys = keys[mask]
                st.values = resid[mask] * (rate * n / (n + rule.shrink))
    return st


def apply_local_residual(logits: torch.Tensor, h: torch.Tensor, v: torch.Tensor, st: State | None):
    if st is None or st.keys is None or st.values is None or not len(st.keys):
        return logits
    q = unit_frames(v, h)
    sim = q @ st.keys.T
    w = (st.sharpness * (sim - 1.0)).exp()
    delta = (w @ st.values) / (1.0 + w.sum(dim=-1, keepdim=True)).sqrt()
    return logits + delta.clamp(-4.0, 4.0)


# =============================================================================
# 6. Stateless Recognizer, Alignment-Free Rescoring & Local Profile Engine
# =============================================================================

DEFAULT_RULE = Rule(method="gradient", scale=0.025, shrink=8.0, local=9.0, sharpness=8.0, minimum=5)


def discover_models(root: Path = ROOT) -> dict[str, tuple[str, Path]]:
    found: dict[str, tuple[str, Path]] = {}
    candidates = [
        ("v2_iam_gnhk", "Balanced", root / "artifacts/v2_iam_gnhk.pt"),
        ("v2_iam_extra", "Alternate", root / "artifacts/v2_iam_extra.pt"),
        ("crnn410", "Fast", root / "artifacts/crnn410.pt"),
    ]
    seen: set[Path] = set()
    for key, label, path in candidates:
        if path.is_file():
            found[key] = (label, path)
            seen.add(path.resolve())
    art_dir = root / "artifacts"
    if art_dir.is_dir():
        for path in sorted(art_dir.glob("*.pt")):
            if path.stem == "charnet" or path.stem.startswith("charnet_"):
                continue
            if path.resolve() not in seen and path.is_file():
                found[path.stem] = (f"{path.stem} (local checkpoint)", path)
    return found


class Recognizer:
    """Stateless inference wrapper; writer State is always passed per call."""

    def __init__(self, checkpoint: str | Path, device: str = "cpu", *, cpu_evidence: bool = True):
        self.device = device
        self.model, self.info = load_checkpoint(checkpoint, device)
        self.info.pop("weights", None)
        self.support_model = load_checkpoint(checkpoint, "cpu")[0] if (cpu_evidence and device != "cpu") else self.model
        self.support_device = "cpu" if (cpu_evidence and device != "cpu") else device
        self.identity = sha256_file(checkpoint)
        self.sizes = bn_channels(self.support_model)

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        *,
        device: str = "cpu",
        identity: str = "in-memory-model",
        arch: str = "crnn_v2",
        model_config: dict | None = None,
        cpu_evidence: bool = True,
    ) -> Recognizer:
        """Build a frozen Recognizer directly from an in-memory model (e.g. untrained fresh-clone demo)."""
        obj = cls.__new__(cls)
        obj.device = device
        cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        obj.model = model.eval().to(device).requires_grad_(False)
        obj.info = dict(format="in-memory", arch=arch, model_config=dict(model_config or {}))
        if cpu_evidence and device != "cpu":
            sup, _ = build_model(arch, model_config)
            sup.load_state_dict(cpu_state)
            obj.support_model = sup.eval().to("cpu").requires_grad_(False)
            obj.support_device = "cpu"
        else:
            obj.support_model = obj.model
            obj.support_device = device
        obj.identity = identity
        obj.sizes = bn_channels(obj.support_model)
        return obj

    def evidence(self, images: list[np.ndarray], texts: list[str], *, memory: bool = True) -> list[Evidence]:
        out: list[Evidence | None] = [None] * len(images)
        groups = defaultdict(list)
        for i, im in enumerate(images):
            groups[bucket_width(im.shape[1])].append(i)
        for width, ids in sorted(groups.items()):
            cap = max(1, min(64, 160 * 64 // width))
            for s in range(0, len(ids), cap):
                ch = ids[s : s + cap]
                x = torch.from_numpy(batch_images([images[i] for i in ch])).to(self.support_device, dtype=torch.float32) / 255.0
                evs = extract_evidence(
                    self.support_model, x, [images[i].shape[1] for i in ch], [texts[i] for i in ch], memory=memory
                )
                for i, ev in zip(ch, evs, strict=True):
                    out[i] = ev
        return out  # type: ignore[return-value]

    def adapt(self, evidences: list[Evidence], rule: Rule) -> State:
        return build_state(evidences, rule, self.sizes)

    @torch.no_grad()
    def score(self, images: list[np.ndarray], states=None, batch: int = 128) -> list[torch.Tensor]:
        if states is None or isinstance(states, State):
            states = [states] * len(images)
        groups = defaultdict(list)
        for i, im in enumerate(images):
            groups[bucket_width(im.shape[1])].append(i)
        out: list[torch.Tensor | None] = [None] * len(images)
        for width, ids in sorted(groups.items()):
            cap = max(1, min(batch, 160 * batch // width))
            for s in range(0, len(ids), cap):
                ch = ids[s : s + cap]
                x = torch.from_numpy(batch_images([images[i] for i in ch])).to(self.device, dtype=torch.float32) / 255.0
                sts = [states[i] for i in ch]
                codes = None
                if any(st is not None and st.code is not None for st in sts):
                    z0 = torch.zeros(2 * sum(self.sizes))
                    codes = torch.stack([st.code if st is not None and st.code is not None else z0 for st in sts]).to(self.device)
                z, h, v = conditioned(self.model, x, codes)
                z = z.cpu()
                need_adj = any(st is not None and st.keys is not None for st in sts)
                if need_adj:
                    h, v = h.cpu(), v.cpu()
                for j, i in enumerate(ch):
                    n_f = images[i].shape[1] // STRIDE
                    a = z[j, :n_f]
                    if need_adj:
                        a = apply_local_residual(a, h[j, :n_f], v[j, :n_f], sts[j])
                    out[i] = a.clone()
        return out  # type: ignore[return-value]

    def predict(self, images: list[np.ndarray], states=None, batch: int = 128) -> list[str]:
        return [decode(z.argmax(-1).tolist()) for z in self.score(images, states, batch)]


def shear_tensor(x: torch.Tensor, slant: float) -> torch.Tensor:
    """Apply mild horizontal affine shear for test-time slant augmentation."""
    if slant == 0.0:
        return x
    n, _, h, w = x.shape
    theta = torch.zeros((n, 2, 3), dtype=x.dtype, device=x.device)
    theta[:, 0, 0] = 1.0
    theta[:, 0, 1] = slant * h / w
    theta[:, 1, 1] = 1.0
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)


def score_slant_tta(
    rec: Recognizer,
    arr: np.ndarray,
    state: State | None = None,
    slants: tuple[float, ...] = (-0.12, 0.0, 0.12),
) -> list[torch.Tensor]:
    """Score one strip across mild slant views (supports frozen or adapted State)."""
    x0 = torch.from_numpy(batch_images([arr])).to(rec.device, dtype=torch.float32) / 255.0
    xs = torch.cat([shear_tensor(x0, s) for s in slants], dim=0)
    codes = None
    if state is not None and state.code is not None:
        codes = state.code.unsqueeze(0).expand(len(slants), -1).to(rec.device)
    with torch.no_grad():
        z, h, v = conditioned(rec.model, xs, codes)
        z = z.cpu()
        n_f = arr.shape[1] // STRIDE
        outs = []
        need_adj = state is not None and state.keys is not None
        if need_adj:
            h, v = h.cpu(), v.cpu()
        for j in range(len(slants)):
            a = z[j, :n_f]
            if need_adj:
                a = apply_local_residual(a, h[j, :n_f], v[j, :n_f], state)
            outs.append(a.clone())
    return outs


def ctc_rescore_ensemble(
    logits_per_model: list[torch.Tensor],
    weights: list[float] | None = None,
    *,
    beam_candidates: bool = False,
    beam_size: int = 4,
) -> str:
    """Alignment-free CTC log-likelihood rescoring across independently trained models/views.

    Avoids peak-frame shift collisions that break naive frame-by-frame logit averaging.
    When beam_candidates=True and greedy decodes disagree, also rescores top-K prefix beams.
    """
    ws = weights or [1.0] * len(logits_per_model)
    greedy_cands = {decode(z.argmax(-1).tolist()) for z in logits_per_model}
    if len(greedy_cands) == 1:
        return next(iter(greedy_cands))
    cands = {s for s in greedy_cands if s and valid_text(s)}
    if beam_candidates:
        for z in logits_per_model:
            for s in top_k_prefix_beams(z, beam_size=beam_size):
                if valid_text(s):
                    cands.add(s)
    if len(cands) == 1:
        return next(iter(cands))
    log_ps = [z.log_softmax(-1).unsqueeze(1) for z in logits_per_model]  # [T, 1, C]
    T = logits_per_model[0].shape[0]
    best_s, best_score = "", -1e18
    for s in cands:
        if T < min_ctc_steps(s):
            continue
        tgt = torch.tensor(encode_text(s), dtype=torch.long)
        score = 0.0
        for lp, w in zip(log_ps, ws, strict=True):
            score -= w * float(
                F.ctc_loss(lp, tgt, torch.tensor([T]), torch.tensor([len(tgt)]), blank=0, zero_infinity=True)
            )
        if score > best_score:
            best_score, best_s = score, s
    return best_s


@dataclass(frozen=True)
class Example:
    image: np.ndarray
    text: str
    evidence: Evidence


@dataclass(eq=False, repr=False)
class Profile:
    _owner: object
    _id: str
    _limit: int
    _persistent: bool
    _revision: str | None = None
    _examples: dict[str, Example] = field(default_factory=dict)
    _state: State = field(default_factory=State)
    _deleted: bool = False

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(self._examples)


def _atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=f".{path.name}.", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            json.dump(obj, tmp, indent=2, sort_keys=True)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            tmp_path.replace(path)
        finally:
            tmp_path.unlink(missing_ok=True)


def _user_key(user_id: str) -> str:
    if not isinstance(user_id, str) or not user_id.strip() or len(user_id) > 512:
        raise ValueError("Provide a nonempty local profile identifier")
    return hashlib.sha256(user_id.encode("utf-8")).hexdigest()


def _unpack_strip(record: dict) -> np.ndarray:
    w = record["width"]
    if not isinstance(w, int) or w % 4 or not 16 <= w <= MAX_WIDTH:
        raise ValueError("Invalid profile strip width")
    raw = zlib.decompress(base64.b64decode(record["ink"], validate=True))
    if len(raw) != HEIGHT * w:
        raise ValueError("Corrupted profile strip payload")
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(HEIGHT, w).copy()
    if fingerprint(arr) != record["id"] or not valid_text(record["text"]):
        raise ValueError("Profile integrity check failed")
    return arr


class GlyphEngine:
    """Local, isolated, atomic, exactly reversible writer-personalization engine."""

    FORMAT = 1

    def __init__(self, recognizer: Recognizer, rule: Rule, profile_dir: Path, model_id: str):
        self.recognizer = recognizer
        self.rule = rule
        self.path = Path(profile_dir)
        self.identity = model_id
        self._owner = object()
        self._live: dict[str, Profile] = {}
        self._mutex = RLock()

    @classmethod
    def load(cls, checkpoint: str | Path | None = None, *, profile_dir=None, rule: Rule | None = None, device: str | None = None):
        dev = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        if checkpoint is None:
            models = discover_models()
            if not models:
                raise FileNotFoundError("No model checkpoint found in artifacts/ (expected .pt file)")
            checkpoint = next(iter(models.values()))[1]
        active_rule = rule or DEFAULT_RULE
        rec = Recognizer(checkpoint, dev, cpu_evidence=True)
        ident = hashlib.sha256(
            json.dumps(dict(checkpoint=rec.identity, rule=asdict(active_rule)), sort_keys=True).encode()
        ).hexdigest()
        return cls(rec, active_rule, Path(profile_dir or ROOT / "profiles/words"), ident)

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        *,
        arch: str = "crnn_v2",
        model_config: dict | None = None,
        identity: str = "in-memory-model",
        profile_dir=None,
        rule: Rule | None = None,
        device: str | None = None,
    ):
        dev = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        active_rule = rule or DEFAULT_RULE
        rec = Recognizer.from_model(
            model, device=dev, identity=identity, arch=arch, model_config=model_config, cpu_evidence=True
        )
        ident = hashlib.sha256(
            json.dumps(dict(checkpoint=rec.identity, rule=asdict(active_rule)), sort_keys=True).encode()
        ).hexdigest()
        return cls(rec, active_rule, Path(profile_dir or ROOT / "profiles/words"), ident)

    def _file(self, p: Profile) -> Path:
        return self.path / f"{p._id}.json"

    @contextmanager
    def _lock(self, p: Profile, *, creating: bool = False):
        with self._mutex:
            if p._owner is not self._owner or p._deleted:
                raise ValueError("Inactive profile or different engine")
            if not p._persistent:
                yield
                return
            self.path.mkdir(parents=True, mode=0o700, exist_ok=True)
            fd = os.open(self.path / ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                path = self._file(p)
                if path.is_symlink():
                    raise ValueError("Refusing symlink profile file")
                if creating and path.exists():
                    raise FileExistsError("Profile already exists; load it instead.")
                if not creating and p._revision is not None:
                    if not path.is_file() or json.loads(path.read_text())["revision"] != p._revision:
                        p._examples.clear()
                        p._state = State()
                        p._deleted = True
                        self._live.pop(p._id, None)
                        raise RuntimeError("Profile changed or was deleted; reload it.")
                yield
            finally:
                os.close(fd)

    def _commit(self, p: Profile, items: dict[str, Example]) -> None:
        state = self.recognizer.adapt([e.evidence for e in items.values()], self.rule)
        if p._persistent:
            rev = secrets.token_hex(16)
            records = [
                dict(
                    id=k, text=e.text, width=int(e.image.shape[1]),
                    ink=base64.b64encode(zlib.compress(e.image.tobytes(), 3)).decode("ascii"),
                )
                for k, e in items.items()
            ]
            _atomic_write_json(
                self._file(p),
                dict(format=self.FORMAT, model=self.identity, revision=rev, owner=p._id, limit=p._limit, examples=records),
            )
            p._revision = rev
        p._state, p._examples = state, items

    def _make_example(self, x: np.ndarray, text: str) -> Example:
        if not valid_text(text) or min_ctc_steps(text) > x.shape[1] // STRIDE:
            raise ValueError("Confirmed text must be valid and alignable to image width")
        ev = self.recognizer.evidence([x], [text], memory=self.rule.need_memory)[0]
        arr = x.copy()
        arr.flags.writeable = False
        return Example(arr, text, compact_evidence(ev, self.rule))

    def create_profile(self, user_id: str, *, limit: int = 100, persistent: bool = True) -> Profile:
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Retention limit must be 1–100 words")
        p = Profile(self._owner, _user_key(user_id), limit, persistent)
        with self._lock(p, creating=True):
            self._commit(p, {})
            if persistent:
                self._live[p._id] = p
        return p

    def load_profile(self, user_id: str) -> Profile:
        k = _user_key(user_id)
        with self._mutex:
            if k in self._live:
                p = self._live[k]
                with self._lock(p):
                    return p
            p = Profile(self._owner, k, 100, True)
            with self._lock(p):
                doc = json.loads(self._file(p).read_text())
                if doc["format"] != self.FORMAT or doc["model"] != self.identity or doc["owner"] != k:
                    raise ValueError("Incompatible profile format, model, or owner")
                items = {it["id"]: self._make_example(_unpack_strip(it), it["text"]) for it in doc["examples"]}
                p._examples = items
                p._state = self.recognizer.adapt([e.evidence for e in items.values()], self.rule)
                p._limit = doc["limit"]
                p._revision = doc["revision"]
                self._live[k] = p
            return p

    def learn(self, profile: Profile, image, confirmed_text: str) -> str:
        return self.learn_strip(profile, strip(image), confirmed_text)

    def learn_strip(self, p: Profile, x: np.ndarray, text: str) -> str:
        with self._lock(p):
            ident = fingerprint(x)
            if ident in p._examples:
                if p._examples[ident].text != text:
                    raise ValueError("Duplicate image with different text; use correct().")
                return ident
            updated = dict(p._examples)
            updated[ident] = self._make_example(x, text)
            if len(updated) > p._limit:
                updated.pop(next(iter(updated)))
            self._commit(p, updated)
            return ident

    def correct(self, p: Profile, example_id: str, corrected_text: str) -> None:
        with self._lock(p):
            updated = dict(p._examples)
            updated[example_id] = self._make_example(updated[example_id].image, corrected_text)
            self._commit(p, updated)

    def remove(self, p: Profile, example_id: str) -> None:
        with self._lock(p):
            updated = dict(p._examples)
            del updated[example_id]
            self._commit(p, updated)

    def rebuild(self, p: Profile) -> None:
        with self._lock(p):
            self._commit(p, {k: self._make_example(e.image, e.text) for k, e in p._examples.items()})

    def reset(self, p: Profile) -> None:
        with self._lock(p):
            self._commit(p, {})

    def delete_profile(self, p: Profile) -> None:
        with self._lock(p):
            if p._persistent:
                self._file(p).unlink()
                self._live.pop(p._id, None)
            p._examples.clear()
            p._state = State()
            p._deleted = True

    def statistics(self, p: Profile) -> dict:
        with self._lock(p):
            return dict(
                examples=len(p._examples),
                limit=p._limit,
                minimum=self.rule.minimum,
                active=p._state.kind != "fixed",
                film_norm=float(p._state.code.norm().item()) if p._state.code is not None else 0.0,
                active_frames=int(p._state.keys.shape[0]) if p._state.keys is not None else 0,
                unique_types=len({e.text.casefold() for e in p._examples.values()}),
                bytes=self._file(p).stat().st_size if p._persistent else 0,
            )

    def predict(self, image, profile: Profile | None = None) -> str:
        return self.predict_strip(strip(image), profile)

    def predict_strip(self, x: np.ndarray, profile: Profile | None = None) -> str:
        if profile is None:
            return self.recognizer.predict([x])[0]
        with self._lock(profile):
            return self.recognizer.predict([x], profile._state)[0]


# =============================================================================
# 7. Compact Local Corpus Reader & Training Reference Helpers
# =============================================================================

@dataclass(frozen=True)
class SampleRow:
    writer: str
    text: str
    width: int
    pad: int
    offset: int
    nbytes: int


class LocalCorpus:
    """Memory-mapped reader for compact <prefix>.csv + <prefix>.u8 word strips."""

    def __init__(self, prefix: str | Path):
        p = Path(prefix)
        csv_path = p.with_suffix(".csv")
        u8_path = p.with_suffix(".u8")
        if not csv_path.is_file() or not u8_path.is_file():
            raise FileNotFoundError(f"Missing local corpus files for {prefix}")
        self.rows: list[SampleRow] = []
        with csv_path.open() as f:
            for r in csv.DictReader(f):
                w = int(r["width"])
                self.rows.append(
                    SampleRow(
                        r["writer"],
                        r["text"],
                        w,
                        int(r["pad"]) if "pad" in r else bucket_width(w),
                        int(r["offset"]),
                        HEIGHT * w,
                    )
                )
        self._buf = np.memmap(u8_path, mode="r", dtype=np.uint8)

    def __len__(self) -> int:
        return len(self.rows)

    def image(self, i: int) -> np.ndarray:
        r = self.rows[i]
        return np.array(self._buf[r.offset : r.offset + r.nbytes], dtype=np.uint8, copy=True).reshape(HEIGHT, r.width)

    def by_writer(self, min_words: int = 1) -> dict[str, list[int]]:
        groups: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(self.rows):
            groups[r.writer].append(i)
        return {w: ids for w, ids in sorted(groups.items()) if len(ids) >= min_words}


def augment_word_batch(x: torch.Tensor, rng: np.random.Generator, strength: float = 1.0) -> torch.Tensor:
    """Training augmentation: affine slant/scale/margin, stroke thin/thick, gamma jitter."""
    if strength <= 0 or rng.random() < 0.12:
        return x
    n, _, h, w = x.shape
    p = rng.uniform(-1, 1, (n, 6)).astype("f") * strength
    theta = np.zeros((n, 2, 3), "f")
    theta[:, 0, 0] = 1 + 0.07 * p[:, 0]
    theta[:, 0, 1] = 0.24 * p[:, 1] * h / w
    theta[:, 0, 2] = 4.0 * p[:, 2] / w
    theta[:, 1, 0] = 0.10 * p[:, 3]
    theta[:, 1, 1] = 1 + 0.12 * p[:, 4]
    theta[:, 1, 2] = 0.10 * p[:, 5]
    grid = F.affine_grid(torch.from_numpy(theta).to(x.device), x.shape, align_corners=False)
    y = F.grid_sample(x, grid, align_corners=False)
    if rng.random() < 0.40:
        sign = 1 if rng.random() < 0.6 else -1
        a = float(rng.uniform(0.08, 0.38)) * strength
        y = (1 - a) * y + a * sign * F.max_pool2d(sign * y, 3, 1, 1)
    if rng.random() < 0.35:
        y = y.clamp_min(1e-5).pow(float(rng.uniform(0.75, 1.35)))
    return y.clamp(0.0, 1.0)


def train_step(model: nn.Module, optimizer: torch.optim.Optimizer, images: list[np.ndarray], texts: list[str], device: str) -> float:
    """Single documented AdamW + CTC training step (reference for reproducing training)."""
    model.train()
    x = torch.from_numpy(batch_images(images)).to(device, dtype=torch.float32) / 255.0
    labels = [encode_text(t) for t in texts]
    y = torch.tensor([c for seq in labels for c in seq], dtype=torch.long)
    lengths = torch.tensor([im.shape[1] // STRIDE for im in images], dtype=torch.long)
    t_lens = torch.tensor([len(seq) for seq in labels], dtype=torch.long)
    optimizer.zero_grad(set_to_none=True)
    loss = ctc_loss(model(x), y, lengths, t_lens)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    optimizer.step()
    return float(loss.detach())


def train_corpus(
    corpus_prefix: str | Path,
    out_path: str | Path,
    *,
    arch: str = "crnn_v2",
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    val_writer_fraction: float = 0.1,
    aug_strength: float = 1.0,
    seed: int = 410,
    device: str | None = None,
) -> dict:
    """Train a CRNN/CRNNv2 checkpoint from a local <prefix>.csv + <prefix>.u8 corpus.

    Always splits train vs validation by writer (never random words) and saves the
    lowest-CER checkpoint (or final epoch when no validation writers are held out).
    """
    dev = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    corpus = LocalCorpus(corpus_prefix)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    # Filter to alignable, valid-alphabet rows and split strictly by writer.
    valid_ids = [i for i, r in enumerate(corpus.rows) if valid_text(r.text) and min_ctc_steps(r.text) <= r.width // STRIDE]
    by_w: dict[str, list[int]] = defaultdict(list)
    for i in valid_ids:
        by_w[corpus.rows[i].writer].append(i)
    writers = sorted(by_w)
    if val_writer_fraction > 0 and len(writers) >= 2:
        n_val = max(1, round(len(writers) * val_writer_fraction))
        val_set = set(rng.choice(writers, size=min(n_val, len(writers) - 1), replace=False).tolist())
    else:
        val_set = set()
    train_ids = [i for w in writers if w not in val_set for i in by_w[w]]
    val_ids = [i for w in writers if w in val_set for i in by_w[w]]
    if not train_ids:
        raise ValueError("No valid training rows found in corpus")

    model, model_config = build_model(arch, seed=seed)
    model.to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    def _score_val() -> dict | None:
        if not val_ids:
            return None
        model.eval()
        groups: dict[int, list[int]] = defaultdict(list)
        for i in val_ids:
            groups[corpus.rows[i].pad].append(i)
        refs, preds, ws = [], [], []
        with torch.no_grad():
            for pad_w, ids in sorted(groups.items()):
                for s in range(0, len(ids), 128):
                    ch = ids[s : s + 128]
                    imgs = [corpus.image(i) for i in ch]
                    x = torch.from_numpy(batch_images(imgs, width=pad_w)).to(dev, dtype=torch.float32) / 255.0
                    z = model(x).cpu().numpy()
                    lens = [im.shape[1] // STRIDE for im in imgs]
                    preds.extend(greedy(z, lens))
                    refs.extend(corpus.rows[i].text for i in ch)
                    ws.extend(corpus.rows[i].writer for i in ch)
        return evaluate_predictions(refs, preds, ws)

    best_cer = float("inf")
    best_metrics: dict | None = None
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        order = list(train_ids)
        rng.shuffle(order)
        groups: dict[int, list[int]] = defaultdict(list)
        for i in order:
            groups[corpus.rows[i].pad].append(i)
        batches = [ids[s : s + batch_size] for ids in groups.values() for s in range(0, len(ids), batch_size)]
        rng.shuffle(batches)
        total_loss, n_steps = 0.0, 0
        for ch in batches:
            imgs = [corpus.image(i) for i in ch]
            texts = [corpus.rows[i].text for i in ch]
            x = torch.from_numpy(batch_images(imgs)).to(dev, dtype=torch.float32) / 255.0
            if aug_strength > 0:
                x = augment_word_batch(x, rng, aug_strength)
            labels = [encode_text(t) for t in texts]
            y = torch.tensor([c for seq in labels for c in seq], dtype=torch.long)
            lengths = torch.tensor([im.shape[1] // STRIDE for im in imgs], dtype=torch.long)
            t_lens = torch.tensor([len(seq) for seq in labels], dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            loss = ctc_loss(model(x), y, lengths, t_lens)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.detach())
            n_steps += 1
        scheduler.step()
        avg_loss = total_loss / max(1, n_steps)
        metrics = _score_val()
        if metrics is not None:
            print(
                f"epoch {ep:02d}/{epochs}  loss={avg_loss:.4f}  val_exact={metrics['accuracy']:.4f}  val_cer={metrics['cer']:.4f}",
                flush=True,
            )
            if metrics["cer"] <= best_cer:
                best_cer = metrics["cer"]
                best_metrics = metrics
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            print(f"epoch {ep:02d}/{epochs}  loss={avg_loss:.4f}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    saved = save_checkpoint(
        model,
        out_path,
        arch=arch,
        model_config=model_config,
        meta=dict(train_words=len(train_ids), val_words=len(val_ids), epochs=epochs, seed=seed, val=best_metrics),
    )
    return dict(checkpoint=str(saved), train_words=len(train_ids), val_words=len(val_ids), best_val_cer=best_cer if val_ids else None)


def _cli(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Glyph core engine CLI (preflight, predict, train)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("preflight", help="Print macOS arm64 preflight report JSON")

    pp = sub.add_parser("predict", help="Transcribe a single word image from disk")
    pp.add_argument("--image", required=True)
    pp.add_argument("--checkpoint", default=None)
    pp.add_argument("--no-trim", action="store_true")
    pp.add_argument("--device", default=None)

    pt = sub.add_parser("train", help="Train a CRNN/CRNNv2 checkpoint from <prefix>.{csv,u8}")
    pt.add_argument("--corpus", required=True, help="Path prefix without .csv/.u8 extension")
    pt.add_argument("--out", required=True, help="Output .pt checkpoint path")
    pt.add_argument("--arch", choices=("crnn_v2", "crnn"), default="crnn_v2")
    pt.add_argument("--epochs", type=int, default=20)
    pt.add_argument("--batch-size", type=int, default=64)
    pt.add_argument("--lr", type=float, default=1.5e-3)
    pt.add_argument("--val-writers", type=float, default=0.1)
    pt.add_argument("--aug-strength", type=float, default=1.0)
    pt.add_argument("--seed", type=int, default=410)
    pt.add_argument("--device", default=None)

    args = p.parse_args(argv)
    if args.cmd == "preflight":
        print(json.dumps(preflight_report(), indent=2))
        return 0
    if args.cmd == "predict":
        eng = GlyphEngine.load(args.checkpoint, device=args.device)
        im = to_grayscale(args.image)
        if not args.no_trim:
            im = trim_margin(im)
        print(eng.predict(im))
        return 0
    if args.cmd == "train":
        res = train_corpus(
            args.corpus,
            args.out,
            arch=args.arch,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            val_writer_fraction=args.val_writers,
            aug_strength=args.aug_strength,
            seed=args.seed,
            device=args.device,
        )
        print(json.dumps(res, indent=2))
        return 0
    return 1


# =============================================================================
# 8. Isolated Character Recognizer (CharNet, EMNIST ByClass 62 classes + FiLM)
# =============================================================================

CHAR_ALPHABET = string.digits + string.ascii_uppercase + string.ascii_lowercase
CHAR_INDEX = {c: i for i, c in enumerate(CHAR_ALPHABET)}


def char_strip(image, *, box: int = 24, size: int = 28, blur: float = 0.8) -> np.ndarray:
    """Normalize an isolated letter/digit into an EMNIST-matched 28×28 uint8 white-ink-on-zero crop."""
    from PIL import ImageFilter

    im = trim_margin(image)
    w, h = im.size
    ink = ImageOps.invert(ImageOps.autocontrast(im, cutoff=(0, 1)))
    # Preserve aspect ratio, fitting the longest side inside `box` (EMNIST spans ~23–24px inside 28×28).
    scale = box / max(1, w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = ink.resize((nw, nh), Image.Resampling.LANCZOS)
    out = np.zeros((size, size), dtype=np.uint8)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    out[oy : oy + nh, ox : ox + nw] = np.asarray(resized, dtype=np.uint8)
    # Gently thicken ultra-thin mouse/stylus glyphs so strokes match EMNIST weight.
    if float((out > 40).mean()) < 0.095:
        thicker = ImageOps.invert(im.filter(ImageFilter.MinFilter(3)))
        thicker = ImageOps.autocontrast(thicker, cutoff=(0, 1)).resize((nw, nh), Image.Resampling.LANCZOS)
        out = np.zeros((size, size), dtype=np.uint8)
        out[oy : oy + nh, ox : ox + nw] = np.asarray(thicker, dtype=np.uint8)
    if blur > 0:
        # Match NIST SD19 / EMNIST Gaussian anti-aliasing halo before peak-normalizing.
        a = np.asarray(Image.fromarray(out).filter(ImageFilter.GaussianBlur(radius=blur)), dtype=np.float32)
        if a.max() > 0:
            out = np.clip(a * (255.0 / float(a.max())), 0.0, 255.0).astype(np.uint8)
    if not out.any():
        raise ValueError("Empty character crop")
    return out


class CharNet(nn.Module):
    """Compact SE-ResNet classifier for 28×28 isolated handwritten letters & digits (62 classes)."""

    def __init__(self, dropout: float = 0.25):
        super().__init__()
        self.stem = nn.Sequential(*_conv_bn_silu(1, 32), *_conv_bn_silu(32, 32))
        self.trunk = nn.Sequential(
            SEBlock(32, 48), nn.MaxPool2d(2),
            SEBlock(48, 96), nn.MaxPool2d(2),
            SEBlock(96, 160), nn.Dropout2d(dropout * 0.5),
            SEBlock(160, 160),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.readout = nn.Linear(160, len(CHAR_ALPHABET))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.readout(self.drop(self.pool(self.trunk(self.stem(x))).flatten(1)))


def char_logits_with_code(model: CharNet, x: torch.Tensor, code: torch.Tensor | None = None) -> torch.Tensor:
    """Functional FiLM at every BatchNorm2d output of CharNet (leaves weights untouched)."""
    if code is None:
        return model(x)
    if model.training:
        raise ValueError("Conditioned CharNet inference requires eval() mode")
    if code.ndim != 2 or code.shape[1] != code_size(model) or code.shape[0] not in (1, len(x)):
        raise ValueError("Incompatible CharNet writer FiLM code shape")
    pos = 0

    def walk(op, a):
        nonlocal pos
        if isinstance(op, nn.Sequential):
            for child in op:
                a = walk(child, a)
            return a
        if isinstance(op, SEBlock):
            y = walk(op.main, a)
            y = y * op.se(y)
            return F.silu(walk(op.skip, a) + y)
        y = op(a)
        if isinstance(op, nn.BatchNorm2d):
            c = op.num_features
            gain, offset = code[:, pos : pos + 2 * c].chunk(2, dim=1)
            pos += 2 * c
            y = y * (1.0 + gain[:, :, None, None]) + offset[:, :, None, None]
        return y

    feat = model.pool(walk(model.trunk, walk(model.stem, x))).flatten(1)
    if pos != code.shape[1]:
        raise ValueError("Unconsumed CharNet FiLM coordinates")
    return model.readout(feat)


def save_char_checkpoint(model: CharNet, path: str | Path, *, model_config: dict | None = None, meta: dict | None = None) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        format="glyph-char-1",
        arch="charnet",
        alphabet=CHAR_ALPHABET,
        model_config=dict(model_config or {}),
        weights={k: v.detach().cpu() for k, v in model.state_dict().items()},
    )
    if meta:
        payload["meta"] = meta
    torch.save(payload, out)
    return out


def load_char_checkpoint(path: str | Path, device: str = "cpu") -> tuple[CharNet, dict]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != "glyph-char-1" or state.get("alphabet") != CHAR_ALPHABET:
        raise ValueError("Incompatible CharNet checkpoint format or alphabet")
    model = CharNet(**state.get("model_config", {}))
    model.load_state_dict(state["weights"])
    if any(not torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError("Nonfinite tensor in CharNet checkpoint")
    return model.eval().to(device).requires_grad_(False), state


class CharRecognizer:
    """Stateless isolated-character recognizer with reversible FiLM writer calibration."""

    def __init__(self, checkpoint: str | Path, device: str = "cpu", *, scale: float = 0.04, shrink: float = 6.0, minimum: int = 3):
        self.device = device
        self.model, self.info = load_char_checkpoint(checkpoint, device)
        self.info.pop("weights", None)
        self.support_model = load_char_checkpoint(checkpoint, "cpu")[0] if device != "cpu" else self.model
        self.sizes = bn_channels(self.support_model)
        self.scale = scale
        self.shrink = shrink
        self.minimum = minimum

    @torch.enable_grad()
    def char_evidence(self, arr: np.ndarray, ch: str, temperature: float = 1.5) -> torch.Tensor:
        if ch not in CHAR_INDEX:
            raise ValueError(f"Unsupported character: {ch!r}")
        x = torch.from_numpy(arr[None, None].astype(np.float32) / 255.0)
        # Work around PyTorch 2.16 macOS arm64 CPU singleton backward bug.
        xx = torch.cat((x, x), dim=0)
        yy = torch.tensor([CHAR_INDEX[ch], CHAR_INDEX[ch]], dtype=torch.long)
        code = torch.zeros(2, code_size(self.support_model), dtype=torch.float32, requires_grad=True)
        z = char_logits_with_code(self.support_model, xx, code) / temperature
        loss = F.cross_entropy(z, yy, reduction="sum")
        (dcode,) = torch.autograd.grad(loss, (code,))
        return (-dcode[0]).detach().cpu().clone()

    def build_code(self, directions: list[torch.Tensor]) -> torch.Tensor | None:
        if len(directions) < self.minimum:
            return None
        unit = normalize_direction(torch.stack(directions), self.sizes)
        return self.scale * unit.sum(dim=0) / (len(directions) + self.shrink)

    @torch.no_grad()
    def predict(self, arr: np.ndarray, code: torch.Tensor | None = None, topk: int = 3) -> list[tuple[str, float]]:
        x = torch.from_numpy(arr[None, None].astype(np.float32) / 255.0).to(self.device)
        c = code.unsqueeze(0).to(self.device) if code is not None else None
        probs = char_logits_with_code(self.model, x, c)[0].softmax(-1).cpu()
        vals, idxs = probs.topk(min(topk, len(CHAR_ALPHABET)))
        return [(CHAR_ALPHABET[int(i)], float(v)) for v, i in zip(vals, idxs)]


if __name__ == "__main__":
    raise SystemExit(_cli())
