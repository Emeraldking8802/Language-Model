# LM_Phase7_v2.py
# LM Phase 6 — Customizable Architecture: per-layer spec system
#              Sliding Window Attention (SWA) · LayerSpec · HeterogeneousGPT
#              Preset patterns · Architecture designer menu · per-spec VRAM estimator
# Original author: hayden dunn
# Phase 3 bugfixes by review pass (2026-03-05)
# Phase 4 upgrades: MLA, MoE, MTP, Muon, BPE, WSD, grad accum, distillation,
#                   curriculum learning, torch.compile, bf16 auto-detect
#
# ── Table of Contents ────────────────────────────────────────────────────────
#  1.  Imports & CUDA knobs
#  2.  Utilities
#        Hardware   : gpu_info, vram_free_gb, estimate_vram_gb,
#                     auto_batch_size, pick_device (MPS/ROCm/CUDA/CPU)
#                     thermal_ok, log_gpu_stats
#        Precision  : pick_precision, autocast_ctx
#        General    : ask*, fmt_time, seed_everything
#  3.  Dataset loading  (PairStream, MultiPairStream, load_pairs)
#  4.  Tokenizer / Vocab
#        Word-level : build_vocab, encode_ctx, encode_tgt
#        BPE        : BPETokenizer (wraps HuggingFace tokenizers; graceful fallback)
#        Unified    : build_tokenizer, tok_encode_ctx, tok_encode_tgt
#  5.  PairIdxDataset  (supports scalar OR full-sequence labels for MTP)
#  6.  Cache  (CacheCfg, build_or_load_cache, IdxCacheCfg, build_or_load_idx_cache)
#  7.  Models
#        Phase-3 (backward-compat): TinyTransformer, TinyMLP, GPTAttention,
#                                   GPTBlock, GPTModel
#        Phase-4 (new):  MLAKVCache, MLAttention  ← Multi-Head Latent Attention
#                        DeepSeekMoEFFN            ← MoE with shared experts +
#                                                     aux-loss-free load balancing
#                        GPTBlockV2                ← MLA or standard + MoE or SwiGLU
#                        MTPModule                 ← Multi-Token Prediction head
#                        GPTModelV2                ← all Phase-4 features
#        Registry  : create_model
#  8.  Checkpoint IO  (save_checkpoint, load_checkpoint, build_model_from_ckpt)
#  9.  DataLoaders
#  10. Optimizers  (Muon, HybridOptimizer, make_optimizer)
#  11. Training helpers  (train_one_epoch — grad accum, distillation, MTP loss)
#  12. train_fresh / train_resume  (WSD schedule, curriculum, best-ckpt)
#  13. Generation  (generate_text w/ KV-cache + top-p, predict_loop)
#  14. Eval / diagnostics
#  15. Test/Bench
#  16. create_new_model
#  17. CLI / argparse
#  18. Menu
#  19. verify_core_functions + __main__
#
# Requirements: torch, tqdm
# Optional    : tokenizers  (pip install tokenizers)  for BPE vocab
# ─────────────────────────────────────────────────────────────────────────────
from __future__ import annotations
import argparse
import bisect
import hashlib
import json
import math
import os
import pickle
import re
import platform
import sys
import time
from collections import Counter
from contextlib import nullcontext, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
# ─────────────────────────────────────────────────────────────────────────────
# 1. CUDA Stability Knobs
# ─────────────────────────────────────────────────────────────────────────────
# Prevents rare AMP/FP16 GEMM crashes (CUBLAS_STATUS_INTERNAL_ERROR) on some
# laptop GPUs / drivers under sustained load.
if torch.cuda.is_available():
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    except Exception:
        pass
# ─────────────────────────────────────────────────────────────────────────────
# 2. Utilities
# ─────────────────────────────────────────────────────────────────────────────
def amp_autocast(enabled: bool):
    """Return an autocast context manager compatible across torch versions."""
    if not enabled:
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)
def amp_grad_scaler(enabled: bool, init_scale: float = 1024.0):
    """Return a GradScaler compatible across torch versions, with a safer default init_scale."""
    if not enabled:
        try:
            if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
                return torch.amp.GradScaler("cuda", enabled=False)
        except Exception:
            pass
        return torch.cuda.amp.GradScaler(enabled=False)
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=True, init_scale=float(init_scale))
        except TypeError:
            return torch.amp.GradScaler("cuda", enabled=True)
    try:
        return torch.cuda.amp.GradScaler(enabled=True, init_scale=float(init_scale))
    except TypeError:
        return torch.cuda.amp.GradScaler(enabled=True)
# ─────────────────────────────────────────────────────────────────────────────
# Hardware introspection helpers
# ─────────────────────────────────────────────────────────────────────────────
_IS_WINDOWS = platform.system() == "Windows"
def gpu_info() -> dict:
    """
    Return a dict of GPU properties for the current CUDA device.
    Safe to call on CPU-only machines (returns empty dict).
    Keys: name, vram_total_gb, vram_free_gb, compute_capability,
          is_ampere_or_newer, supports_bf16, tgp_class
    """
    if not torch.cuda.is_available():
        return {}
    try:
        props = torch.cuda.get_device_properties(0)
        total_gb = props.total_memory / 1024 ** 3
        free_bytes = torch.cuda.mem_get_info(0)[0]
        free_gb = free_bytes / 1024 ** 3
        cc = (props.major, props.minor)          # compute capability tuple
        is_ampere = cc >= (8, 0)
        return {
            "name":                props.name,
            "vram_total_gb":       round(total_gb, 2),
            "vram_free_gb":        round(free_gb, 2),
            "compute_capability":  f"{cc[0]}.{cc[1]}",
            "is_ampere_or_newer":  is_ampere,
            "supports_bf16":       torch.cuda.is_bf16_supported(),
            "tgp_class":           (
                "low_power"  if total_gb <= 4   else
                "mid_range"  if total_gb <= 8   else
                "high_end"   if total_gb <= 16  else
                "workstation"
            ),
        }
    except Exception:
        return {}
def vram_free_gb() -> float:
    """Return free VRAM in GB, or a large number on CPU."""
    if not torch.cuda.is_available():
        return 999.0
    try:
        return torch.cuda.mem_get_info(0)[0] / 1024 ** 3
    except Exception:
        return 999.0
def estimate_vram_gb(
    n_params: int,
    batch_size: int,
    seq_len: int,
    n_layers: int,
    d_model: int,
    precision: str = "bf16",
    use_grad_ckpt: bool = False,
    optimizer: str = "adamw",
) -> float:
    """
    Rough VRAM estimate for training (in GB).
    Breakdown:
      params          : 2 bytes each (bf16/fp16)
      gradients       : 2 bytes each (same dtype)
      optimizer states: AdamW needs 8 bytes/param (fp32 m1+m2); Muon ~4
      activations     : seq_len × d_model × n_layers × batch × bytes_per_elem
                        (with grad_ckpt: divided by n_layers, ~1 layer stored)
      overhead        : ~15% for fragmentation and misc buffers
    This is intentionally conservative — real usage can be 10-20% lower.
    """
    bytes_per_param = 2 if precision in ("bf16", "fp16") else 4
    opt_bytes       = 8 if optimizer == "adamw" else 4    # fp32 m+v for AdamW
    param_bytes  = n_params * bytes_per_param
    grad_bytes   = n_params * bytes_per_param
    opt_bytes_t  = n_params * opt_bytes
    # Activations: roughly batch × seq × d_model × n_layers × 4 bytes
    # (stored for backward pass; with grad_ckpt only 1 layer's worth)
    act_layers = 1 if use_grad_ckpt else n_layers
    act_bytes  = batch_size * seq_len * d_model * act_layers * 4
    total_bytes = (param_bytes + grad_bytes + opt_bytes_t + act_bytes) * 1.15
    return total_bytes / 1024 ** 3
def auto_batch_size(
    model: torch.nn.Module,
    seq_len: int,
    device: str,
    target_free_gb: float = 0.5,
    min_batch: int = 1,
    max_batch: int = 512,
    precision: str = "bf16",
    nonfinite_patience: int = 1,
    **_ignored,
) -> int:
    """
    Binary search for the largest batch size that fits in VRAM without OOM.
    Runs a single forward+backward probe at each candidate size. Falls back
    to min_batch on any error. Clears the cache after each probe.
    target_free_gb: headroom to keep free after the probe (prevents near-OOM
    instability from allocation spikes).
    nonfinite_patience is accepted for call-site compatibility; the auto-batch
    probe itself only checks fit/stability on a single step.
    """
    if device != "cuda":
        return max_batch   # CPU: no practical VRAM limit
    def _probe(bs: int) -> bool:
        torch.cuda.empty_cache()
        try:
            x = torch.zeros(bs, seq_len, dtype=torch.long, device=device)
            y = torch.zeros(bs, dtype=torch.long, device=device)
            with autocast_ctx(device, precision):
                out = model(x)
                if isinstance(out, (tuple, list)):
                    logits = out[0]
                    logits = logits[:, -1] if logits.dim() == 3 else logits
                else:
                    logits = out
                loss = torch.nn.functional.cross_entropy(logits, y)
            loss.backward()
            # Check headroom
            free = vram_free_gb()
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            return free >= target_free_gb
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            model.zero_grad(set_to_none=True)
            return False
        except Exception:
            torch.cuda.empty_cache()
            model.zero_grad(set_to_none=True)
            return False
    lo, hi   = min_batch, max_batch
    best     = min_batch
    print(f"[auto_batch] probing batch sizes {lo}..{hi} …")
    while lo <= hi:
        mid = (lo + hi) // 2
        ok  = _probe(mid)
        print(f"[auto_batch]   batch={mid:4d}  {'OK' if ok else 'OOM'}")
        if ok:
            best = mid
            lo   = mid + 1
        else:
            hi   = mid - 1
    torch.cuda.empty_cache()
    print(f"[auto_batch] selected batch_size={best}")
    return best
def thermal_ok(max_temp_c: float = 85.0) -> bool:
    """
    Return True if the GPU temperature is below max_temp_c.
    Uses pynvml if available; falls back to True (don't block training).
    """
    try:
        import pynvml  # pip install nvidia-ml-py
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        temp   = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        return temp < max_temp_c
    except Exception:
        return True   # can't check → assume OK
def log_gpu_stats(prefix: str = "") -> None:
    """
    Print a one-line summary of GPU memory and (optionally) temperature.
    Silently does nothing if CUDA is unavailable.
    """
    if not torch.cuda.is_available():
        return
    try:
        alloc   = torch.cuda.memory_allocated(0)  / 1024 ** 3
        reserv  = torch.cuda.memory_reserved(0)   / 1024 ** 3
        free, total = torch.cuda.mem_get_info(0)
        free_gb = free / 1024 ** 3
        line    = f"{prefix}GPU mem: alloc={alloc:.2f}GB  reserved={reserv:.2f}GB  free={free_gb:.2f}GB"
        try:
            import pynvml
            pynvml.nvmlInit()
            h    = pynvml.nvmlDeviceGetHandleByIndex(0)
            temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
            line += f"  temp={temp}°C"
        except Exception:
            pass
        print(line)
    except Exception:
        pass
def print_training_plan(cfg: dict, n_params: int, n_train: int, precision: str) -> None:
    """
    Print a pre-training summary that warns the user if their config is
    likely to exceed available VRAM on a 3060 (6 GB).
    Also prints Chinchilla-optimal dataset size for the chosen model,
    and estimates time per epoch based on a rough throughput heuristic.
    """
    info = gpu_info()
    vram_avail = info.get("vram_total_gb", 999.0)
    n_layers = int(cfg.get("n_layers", 4))
    d_model  = int(cfg.get("d_model", 256))
    seq_len  = int(cfg.get("seq_len", 256))
    bs       = int(cfg.get("batch_size", 32))
    accum    = max(1, int(cfg.get("accum_steps", 1)))
    opt_type = cfg.get("optimizer_type", "adamw")
    grad_ckpt = bool(cfg.get("grad_checkpoint", False))
    vram_est = estimate_vram_gb(
        n_params, bs, seq_len, n_layers, d_model,
        precision=precision, use_grad_ckpt=grad_ckpt, optimizer=opt_type,
    )
    chinchilla_tokens  = 20 * n_params
    avg_toks_per_pair  = max(1, seq_len)
    chinchilla_pairs   = chinchilla_tokens // avg_toks_per_pair
    print("\n" + "─" * 60)
    print("  TRAINING PLAN SUMMARY")
    print("─" * 60)
    if info:
        print(f"  GPU            : {info.get('name','?')}  ({info.get('vram_total_gb','?')} GB VRAM)")
        print(f"  Compute cap    : {info.get('compute_capability','?')}  bf16={info.get('supports_bf16','?')}")
    print(f"  Precision      : {precision}")
    print(f"  Model params   : {n_params:,}")
    print(f"  VRAM estimate  : ~{vram_est:.1f} GB  (available: {vram_avail} GB)")
    if vram_est > vram_avail * 0.9:
        print(f"  ⚠  VRAM WARNING: estimate ({vram_est:.1f} GB) close to or exceeds GPU VRAM.")
        if not grad_ckpt:
            print("     → Try: enable gradient checkpointing (grad_checkpoint=True)")
        print("     → Try: reduce batch_size or increase accum_steps")
        print("     → Try: smaller d_model / n_layers")
    print(f"  Effective batch: {bs * accum}")
    print(f"  Training pairs : {n_train:,}")
    print(f"  Chinchilla opt : ~{chinchilla_pairs:,} pairs  (20 × params / seq_len)")
    if n_train < chinchilla_pairs // 4:
        print("  ⚠  Dataset may be too small for this model size (Chinchilla).")
        rec_params = (n_train * seq_len) // 20
        print(f"     → Recommended model size for your data: ~{rec_params:,} params")
    print("─" * 60 + "\n")
def pick_precision(device: str, force: Optional[str] = None) -> str:
    """
    Auto-select the best floating-point precision for the device.
    Returns one of: "bf16", "fp16", "fp32"
    Priority:
      1. Use `force` override if provided ("bf16" | "fp16" | "fp32").
      2. On CUDA: prefer bf16 (Ampere+, includes RTX 3060), fall back to fp16.
      3. On MPS (Apple Silicon): bf16 supported from PyTorch 2.0.
      4. On CPU: always fp32.
    RTX 3060 laptop note: Ampere architecture → bf16 is natively supported
    and preferred. bf16 does not need a GradScaler, simplifying the training
    loop and avoiding fp16 overflow issues.
    """
    if force:
        return force.lower()
    if device == "cuda":
        return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    if device == "mps":
        # MPS bf16 support available from PyTorch 2.0
        return "bf16"
    return "fp32"
def autocast_ctx(device: str, precision: str):
    """Return an autocast context for the given device and precision string."""
    if device != "cuda" or precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", dtype=dtype)
    return torch.cuda.amp.autocast(dtype=dtype)
def now() -> float:
    return time.time()
def fmt_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    if m > 0:
        return f"{m}m {s:02d}s"
    return f"{s}s"
def seed_everything(seed: int = 1337) -> None:
    """
    Seed Python random, PyTorch, and CUDA RNGs.
    The modulus maps seed to [0, 2^32-2] for numpy/random compatibility.
    """
    import random
    rs = seed % (2 ** 32 - 1)
    random.seed(rs)
    torch.manual_seed(rs)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(rs)
def is_cuda_available() -> bool:
    return torch.cuda.is_available()
def pick_device(user_choice: str) -> str:
    """
    Resolve device string with full cross-hardware support:
      cuda  — NVIDIA GPU (CUDA)
      mps   — Apple Silicon (Metal Performance Shaders, PyTorch ≥ 2.0)
      rocm  — AMD GPU (ROCm; treated as 'cuda' by PyTorch)
      cpu   — CPU fallback
    Auto-detection order when user_choice is empty/auto:
      CUDA → MPS → CPU
    """
    c = (user_choice or "").strip().lower()
    if c in ("auto", ""):
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            print("[device] CUDA not found; using Apple MPS.")
            return "mps"
        return "cpu"
    if c in ("cuda", "rocm"):
        if torch.cuda.is_available():
            return "cuda"
        print("[warn] CUDA/ROCm not available; falling back to CPU.")
        return "cpu"
    if c == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        print("[warn] MPS not available; falling back to CPU.")
        return "cpu"
    if c == "cpu":
        return "cpu"
    print(f"[warn] unknown device '{c}'; falling back to auto-detect.")
    return pick_device("auto")
def ask(prompt: str, default: Optional[str] = None) -> str:
    if default is None:
        return input(f"{prompt}: ").strip()
    s = input(f"{prompt} (default {default}): ").strip()
    return s if s != "" else default
def ask_int(prompt: str, default: int, lo: Optional[int] = None, hi: Optional[int] = None) -> int:
    while True:
        s = ask(prompt, str(default))
        try:
            v = int(s)
        except Exception:
            print("[warn] enter an integer.")
            continue
        if lo is not None and v < lo:
            print(f"[warn] must be >= {lo}")
            continue
        if hi is not None and v > hi:
            print(f"[warn] must be <= {hi}")
            continue
        return v
def ask_float(prompt: str, default: float, lo: Optional[float] = None, hi: Optional[float] = None) -> float:
    while True:
        s = ask(prompt, f"{default}")
        try:
            v = float(s)
        except Exception:
            print("[warn] enter a number.")
            continue
        if lo is not None and v < lo:
            print(f"[warn] must be >= {lo}")
            continue
        if hi is not None and v > hi:
            print(f"[warn] must be <= {hi}")
            continue
        return v
def ask_yesno(prompt: str, default: bool = False) -> bool:
    """
    Robust yes/no prompt.
      default=True  → pressing Enter returns True  (shows 'default Y')
      default=False → pressing Enter returns False (shows 'default N')
    Keeps asking on unrecognised input.
    """
    d = "Y" if default else "N"
    while True:
        s = input(f"{prompt} [y/n] (default {d}): ").strip().lower()
        if s == "":
            return default
        if s in ("y", "yes"):
            return True
        if s in ("n", "no"):
            return False
        print("[warn] please type y or n (or press Enter).")
# ─────────────────────────────────────────────────────────────────────────────
# 3. Dataset loading
# ─────────────────────────────────────────────────────────────────────────────
Pair = Tuple[str, str]
class PairStream:
    """
    Random-access + iterable view over a streamed pickle dataset.
    File format (v1):
      - first object: dict {"format":"pair_stream_v1", ...optional meta...}
      - then: repeated pickle.dump((ctx_str, tgt_str))
    An index file '<dataset>.idx' stores uint64 offsets to each pair object.
    """
    def __init__(self, dataset_pkl: str):
        self.dataset_pkl = str(dataset_pkl)
        self.idx_path = self.dataset_pkl + ".idx"
        if not os.path.exists(self.idx_path):
            raise FileNotFoundError(f"Missing index file for streamed dataset: {self.idx_path}")
        from array import array
        self.offsets = array("Q")
        sz = os.path.getsize(self.idx_path)
        if sz % 8 != 0:
            raise ValueError(f"Corrupt index (size not multiple of 8): {self.idx_path}")
        n = sz // 8
        with open(self.idx_path, "rb") as f:
            self.offsets.fromfile(f, n)
        self._fh = None
        self._pid = None
    def __len__(self) -> int:
        return len(self.offsets)
    def __iter__(self):
        """Iterate all pairs sequentially — safe for diagnose_targets etc."""
        for i in range(len(self)):
            yield self[i]
    def _get_fh(self):
        pid = os.getpid()
        if self._fh is None or self._pid != pid:
            try:
                if self._fh is not None:
                    self._fh.close()
            except Exception:
                pass
            self._fh = open(self.dataset_pkl, "rb")
            self._pid = pid
        return self._fh
    def __getitem__(self, i: int) -> Pair:
        if i < 0:
            i = len(self.offsets) + i
        if i < 0 or i >= len(self.offsets):
            raise IndexError(i)
        fh = self._get_fh()
        fh.seek(int(self.offsets[i]))
        obj = pickle.load(fh)
        if (not isinstance(obj, tuple)) or len(obj) != 2:
            raise ValueError("Streamed dataset contains a non-pair object.")
        return obj  # (ctx_str, tgt_str)
    def __getstate__(self):
        # Make DataLoader worker-safe: don't pickle open file handles.
        return {"dataset_pkl": self.dataset_pkl}
    def __setstate__(self, state):
        self.__init__(state["dataset_pkl"])
class MultiPairStream:
    """
    Random-access + iterable view over a sharded streamed pickle dataset.
    Base .pkl is a tiny stub containing:
      {"format":"pair_stream_v1","sharded":true,"manifest":"<path>"}
    Manifest format (v1):
      {
        "format": "pair_stream_manifest_v1",
        "parts": [{"path": "...part000", "idx": "...part000.idx", "n_pairs": N}, ...]
      }
    Shard paths in the manifest are resolved relative to the manifest file's
    directory so they remain portable across machines/mount points.
    """
    def __init__(self, manifest_path: str):
        self.manifest_path = str(manifest_path)
        if not os.path.exists(self.manifest_path):
            raise FileNotFoundError(f"Missing manifest for sharded dataset: {self.manifest_path}")
        manifest_dir = Path(self.manifest_path).parent
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            man = json.load(f)
        if not isinstance(man, dict) or man.get("format") != "pair_stream_manifest_v1":
            raise ValueError(f"Unsupported manifest format: {self.manifest_path}")
        parts = man.get("parts", [])
        if not isinstance(parts, list) or not parts:
            raise ValueError(f"Manifest has no parts: {self.manifest_path}")
        self._streams: List[PairStream] = []
        self._cum = [0]
        total = 0
        for p in parts:
            path = p.get("path")
            if not path:
                continue
            # Resolve relative paths against the manifest directory
            resolved = str(manifest_dir / path) if not os.path.isabs(path) else path
            ps = PairStream(resolved)
            self._streams.append(ps)
            total += len(ps)
            self._cum.append(total)
        if not self._streams:
            raise ValueError(f"No valid part files found in manifest: {self.manifest_path}")
    def __len__(self) -> int:
        return self._cum[-1]
    def __iter__(self):
        for stream in self._streams:
            yield from stream
    def __getitem__(self, i: int) -> Pair:
        n = len(self)
        if i < 0:
            i = n + i
        if i < 0 or i >= n:
            raise IndexError(i)
        k = bisect.bisect_right(self._cum, i) - 1
        local_i = i - self._cum[k]
        return self._streams[k][local_i]
    def __getstate__(self):
        return {"manifest_path": self.manifest_path}
    def __setstate__(self, state):
        self.__init__(state["manifest_path"])
def load_pairs(dataset_pkl: str):
    """
    Load dataset in either legacy or streamed format.
    Legacy : pickled list of (context_str, target_str)
    Stream : header dict {"format":"pair_stream_v1", ...} then pickled pairs,
             plus '<pkl>.idx'
    """
    with open(dataset_pkl, "rb") as f:
        first = pickle.load(f)
    if isinstance(first, dict) and first.get("format") == "pair_stream_v1":
        if first.get("sharded"):
            manifest_path = first.get("manifest") or (dataset_pkl + ".manifest.json")
            return MultiPairStream(manifest_path)
        return PairStream(dataset_pkl)
    pairs = first
    if not isinstance(pairs, list) or (
        pairs and (not isinstance(pairs[0], tuple) or len(pairs[0]) != 2)
    ):
        raise ValueError(
            "Dataset must be either: (1) a pickled list of (context_str, target_str) pairs, "
            "or (2) a streamed dataset with header {'format':'pair_stream_v1'} plus a .idx file."
        )
    return pairs
def tok_ctx(ctx: str) -> List[str]:
    return ctx.strip().split()
def tok_tgt(tgt: str) -> List[str]:
    return tgt.strip().split()
# ─────────────────────────────────────────────────────────────────────────────
# 4. Tokenizer / Vocab
# ─────────────────────────────────────────────────────────────────────────────
SPECIAL = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
PAD, UNK, BOS, EOS = SPECIAL
# Architecture name aliases so both the human-readable names used in the menu
# and the canonical internal names work everywhere.
_ARCH_ALIASES: Dict[str, str] = {
    "transformer": "tiny_transformer",
    "mlp":         "tiny_mlp",
    "gpt":         "gpt2ish",
    "gptv2":       "gpt2ish_v2",
    "gpt_v2":      "gpt2ish_v2",
    "deepseek":    "gpt2ish_v2",
    "mla":         "gpt2ish_v2",
    "moe":         "gpt2ish_v2",
    "custom":      "custom",       # Phase-6 per-layer spec model
    "hetero":      "custom",
    "spec":        "custom",
}
@dataclass
class VocabCfg:
    max_vocab: int = 24000
    min_freq: int = 2
    vocab_sample_pairs: int = 250000
    vocab_stride: int = 25
def build_vocab(pairs, cfg: VocabCfg) -> Dict[str, int]:
    """
    Build a vocabulary from a (possibly very large) pair collection.
    Samples at most cfg.vocab_sample_pairs pairs with a stride.
    """
    tokens: Counter = Counter()
    n = len(pairs)
    stride = max(1, int(cfg.vocab_stride))
    cap = max(0, int(cfg.vocab_sample_pairs))
    seen = 0
    for i in range(0, n, stride):
        ctx, tgt = pairs[i]
        tokens.update(tok_ctx(ctx))
        tokens.update(tok_tgt(tgt))
        seen += 1
        if cap and seen >= cap:
            break
    kept = [(w, c) for (w, c) in tokens.items() if c >= cfg.min_freq and w not in SPECIAL]
    kept.sort(key=lambda x: (-x[1], x[0]))
    vocab = SPECIAL[:]
    if cfg.max_vocab and cfg.max_vocab > len(vocab):
        room = cfg.max_vocab - len(vocab)
        vocab.extend([w for w, _ in kept[:room]])
    return {w: i for i, w in enumerate(vocab)}
def invert_vocab(stoi: Dict[str, int]) -> List[str]:
    itos = [""] * (max(stoi.values()) + 1 if stoi else 0)
    for w, i in stoi.items():
        itos[i] = w
    return itos
def encode_ctx(ctx: str, stoi: Dict[str, int], seq_len: int) -> torch.Tensor:
    toks = tok_ctx(ctx)
    ids = [stoi.get(t, stoi[UNK]) for t in toks]
    if len(ids) >= seq_len:
        ids = ids[-seq_len:]
    else:
        ids = [stoi[PAD]] * (seq_len - len(ids)) + ids
    return torch.tensor(ids, dtype=torch.long)
def encode_tgt(tgt: str, stoi: Dict[str, int]) -> int:
    toks = tok_tgt(tgt)
    tok = toks[-1] if toks else UNK
    return int(stoi.get(tok, stoi[UNK]))
# ─────────────────────────────────────────────────────────────────────────────
# 4b. BPE Tokenizer  (optional — requires `pip install tokenizers`)
# ─────────────────────────────────────────────────────────────────────────────
try:
    from tokenizers import Tokenizer as _HFTokenizer
    from tokenizers.models import BPE as _BPE
    from tokenizers.trainers import BpeTrainer as _BpeTrainer
    from tokenizers.pre_tokenizers import Whitespace as _Whitespace
    _HAS_TOKENIZERS = True
except ImportError:
    _HAS_TOKENIZERS = False
class BPETokenizer:
    """
    Byte-Pair Encoding tokenizer wrapping HuggingFace `tokenizers`.
    Advantages over word-level:
      • Zero OOV rate — any string can be encoded (worst case character-level)
      • ~40% smaller vocab for the same corpus coverage
      • Subword sharing: "running"/"runner"/"runs" share a "run" piece
    Falls back to word-level with a warning if `tokenizers` is not installed.
    """
    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"
    SPECIAL   = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]
    def __init__(self):
        self._tok: Optional[Any] = None   # HFTokenizer or None
    # ── Build ─────────────────────────────────────────────────────────────────
    def train(self, texts, vocab_size: int = 32_000, min_freq: int = 2) -> None:
        """Train BPE on an iterable of strings."""
        if not _HAS_TOKENIZERS:
            raise RuntimeError(
                "BPETokenizer requires the `tokenizers` library. "
                "Install with:  pip install tokenizers"
            )
        tokenizer = _HFTokenizer(_BPE(unk_token=self.UNK_TOKEN))
        tokenizer.pre_tokenizer = _Whitespace()
        trainer = _BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_freq,
            special_tokens=self.SPECIAL,
            show_progress=False,
        )
        tokenizer.train_from_iterator(texts, trainer=trainer)
        self._tok = tokenizer
    def save(self, path: str) -> None:
        if self._tok is None:
            raise RuntimeError("Tokenizer not trained yet.")
        self._tok.save(str(path))
    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        if not _HAS_TOKENIZERS:
            raise RuntimeError("BPETokenizer requires `tokenizers` library.")
        obj = cls()
        obj._tok = _HFTokenizer.from_file(str(path))
        return obj
    # ── Vocab helpers ─────────────────────────────────────────────────────────
    @property
    def vocab_size(self) -> int:
        if self._tok is None:
            raise RuntimeError("Tokenizer not trained.")
        return self._tok.get_vocab_size()
    def stoi_itos(self) -> Tuple[Dict[str, int], List[str]]:
        """Return (stoi, itos) compatible with the rest of the pipeline."""
        v = self._tok.get_vocab()          # {token: id}
        itos = [""] * self._tok.get_vocab_size()
        for tok, idx in v.items():
            itos[idx] = tok
        return v, itos
    # ── Encoding ──────────────────────────────────────────────────────────────
    def encode_ctx(self, ctx: str, seq_len: int) -> torch.Tensor:
        """Encode a context string to a fixed-length int tensor."""
        if self._tok is None:
            raise RuntimeError("Tokenizer not trained.")
        ids = self._tok.encode(ctx.strip()).ids
        pad_id = self._tok.token_to_id(self.PAD_TOKEN) or 0
        if len(ids) >= seq_len:
            ids = ids[-seq_len:]
        else:
            ids = [pad_id] * (seq_len - len(ids)) + ids
        return torch.tensor(ids, dtype=torch.long)
    def encode_tgt(self, tgt: str) -> int:
        """Encode a target string and return the id of its first subword."""
        if self._tok is None:
            raise RuntimeError("Tokenizer not trained.")
        ids = self._tok.encode(tgt.strip()).ids
        if ids:
            return int(ids[0])
        return int(self._tok.token_to_id(self.UNK_TOKEN) or 1)
def build_tokenizer(cfg: dict, pairs, cache_dir: str = "cache"):
    """
    Return (tokenizer_obj_or_None, stoi, itos).
    tokenizer_type "bpe"  → trains/loads BPETokenizer, requires `tokenizers`
    tokenizer_type "word" → classic word-level (default)
    For BPE the returned stoi/itos come from the BPE vocabulary.
    For word-level the returned object is None and stoi/itos come from
    build_vocab (called by the cache system).
    """
    ttype = cfg.get("tokenizer_type", "word").lower()
    if ttype == "bpe":
        bpe_path = str(cfg.get("tokenizer_path") or
                       Path(cache_dir) / f"bpe_{cfg.get('max_vocab', 32000)}.json")
        if os.path.exists(bpe_path):
            print(f"[bpe] loading tokenizer <- {bpe_path}")
            bpe = BPETokenizer.load(bpe_path)
        else:
            if not _HAS_TOKENIZERS:
                print("[warn] `tokenizers` not installed — falling back to word-level vocab.")
                return None, None, None   # caller uses word-level
            print("[bpe] training tokenizer …")
            n = len(pairs)
            stride = max(1, n // 500_000)
            texts = (f"{pairs[i][0]} {pairs[i][1]}" for i in range(0, n, stride))
            bpe = BPETokenizer()
            bpe.train(texts, vocab_size=int(cfg.get("max_vocab", 32_000)),
                      min_freq=int(cfg.get("min_freq", 2)))
            os.makedirs(cache_dir, exist_ok=True)
            bpe.save(bpe_path)
            print(f"[bpe] saved -> {bpe_path}")
        stoi, itos = bpe.stoi_itos()
        print(f"[bpe] vocab_size={len(itos):,}")
        return bpe, stoi, itos
    return None, None, None   # word-level: caller uses build_vocab
# ─────────────────────────────────────────────────────────────────────────────
# 5. PairIdxDataset  (Phase 4: supports full-sequence labels for MTP)
# ─────────────────────────────────────────────────────────────────────────────
class PairIdxDataset(torch.utils.data.Dataset):
    """
    Dataset over (context_str, target_str) pairs, indexed by a list of integers.
    Encodes on-the-fly to keep RAM bounded.
    Phase-4 additions:
      full_seq_labels=True  → returns y as (seq_len,) tensor where
                              y[t] = x[t+1] for t < seq_len-1, y[-1] = target.
                              Used for full-sequence causal-LM loss (MTP signal).
      bpe_tokenizer         → if a BPETokenizer instance is provided, it is used
                              for encoding instead of the word-level stoi.
    """
    def __init__(
        self,
        pairs,
        idxs: List[int],
        seq_len: int,
        stoi: Dict[str, int],
        full_seq_labels: bool = False,
        bpe_tokenizer=None,
    ):
        self.pairs           = pairs
        self.seq_len         = int(seq_len)
        self.stoi            = stoi
        self.full_seq_labels = bool(full_seq_labels)
        self.bpe             = bpe_tokenizer
        n = len(pairs)
        bad = [i for i in idxs if i < 0 or i >= n]
        if bad:
            raise ValueError(
                f"PairIdxDataset: {len(bad)} out-of-bounds indices "
                f"(dataset has {n} pairs). First bad index: {bad[0]}"
            )
        self.idxs = idxs
    def __len__(self) -> int:
        return len(self.idxs)
    def _encode_ctx(self, ctx: str) -> torch.Tensor:
        if self.bpe is not None:
            return self.bpe.encode_ctx(ctx, self.seq_len)
        return encode_ctx(ctx, self.stoi, self.seq_len)
    def _encode_tgt(self, tgt: str) -> int:
        if self.bpe is not None:
            return self.bpe.encode_tgt(tgt)
        return encode_tgt(tgt, self.stoi)
    def __getitem__(self, i: int):
        ctx, tgt  = self.pairs[self.idxs[i]]
        x         = self._encode_ctx(ctx)              # (seq_len,)
        tgt_id    = self._encode_tgt(tgt)
        if self.full_seq_labels:
            # y[t] = next token at every position:
            #   positions 0..T-2 → x[t+1]  (within the context window)
            #   position    T-1  → target  (actual next word after context)
            y = torch.cat([x[1:], torch.tensor([tgt_id], dtype=torch.long)])
            return x, y                               # (T,), (T,)
        return x, torch.tensor(tgt_id, dtype=torch.long)  # (T,), ()


class TokenTensorDataset(torch.utils.data.Dataset):
    """Pre-tokenized dataset backed by cached integer tensors for throughput."""
    def __init__(self, x: torch.Tensor, y: torch.Tensor):
        if x.ndim != 2:
            raise ValueError("TokenTensorDataset expects x with shape (N, T).")
        self.x = x
        self.y = y
    def __len__(self) -> int:
        return int(self.x.shape[0])
    def __getitem__(self, i: int):
        xi = self.x[i].to(dtype=torch.long)
        yi = self.y[i].to(dtype=torch.long)
        return xi, yi

def build_or_load_pretok_cache(
    pairs,
    idxs: List[int],
    seq_len: int,
    stoi: Dict[str, int],
    cache_tag: str,
    full_seq_labels: bool = False,
    cache_dir: str = "cache",
) -> Tuple[TokenTensorDataset, str, bool]:
    """
    Build or load a pre-tokenized dataset cache.
    If cache writing fails (disk full / partial write / permissions), training
    falls back to the in-memory dataset instead of crashing.
    """
    os.makedirs(cache_dir, exist_ok=True)
    vocab_sig = hashlib.sha256(
        json.dumps(sorted(stoi.items()), separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:12]
    base = f"pretok_{cache_tag}_L{int(seq_len)}_FS{int(bool(full_seq_labels))}_V{len(stoi)}_{vocab_sig}.pt"
    cache_path = str(Path(cache_dir) / base)

    if os.path.exists(cache_path):
        try:
            blob = torch.load(cache_path, map_location="cpu")
            if isinstance(blob, dict) and blob.get("kind") == "pretokenized_v1":
                return TokenTensorDataset(blob["x"], blob["y"]), cache_path, True
        except Exception:
            try:
                os.remove(cache_path)
            except Exception:
                pass

    n = len(idxs)
    x = torch.empty((n, int(seq_len)), dtype=torch.int32)
    if full_seq_labels:
        y = torch.empty((n, int(seq_len)), dtype=torch.int32)
    else:
        y = torch.empty((n,), dtype=torch.int32)

    for row, src_i in enumerate(idxs):
        ctx, tgt = pairs[src_i]
        x_row = encode_ctx(ctx, stoi, int(seq_len)).to(dtype=torch.int32)
        tgt_id = int(encode_tgt(tgt, stoi))
        x[row] = x_row
        if full_seq_labels:
            y[row, :-1] = x_row[1:]
            y[row, -1] = tgt_id
        else:
            y[row] = tgt_id

    ds = TokenTensorDataset(x, y)

    blob = {
        "kind": "pretokenized_v1",
        "x": x,
        "y": y,
        "meta": {
            "seq_len": int(seq_len),
            "n": int(n),
            "full_seq_labels": bool(full_seq_labels),
            "cache_tag": str(cache_tag),
        },
    }

    tmp = cache_path + ".tmp"
    try:
        torch.save(blob, tmp)
        os.replace(tmp, cache_path)
        return ds, cache_path, False
    except Exception as e:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
        print(f"[warn] pretok_cache write failed; continuing without saved cache: {type(e).__name__}: {e}")
        return ds, cache_path, False


class PackedTokenDataset(torch.utils.data.Dataset):
    """Contiguous token-chunk dataset for faster full-sequence training."""
    def __init__(self, x: torch.Tensor, y: torch.Tensor):
        if x.ndim != 2 or y.ndim != 2:
            raise ValueError("PackedTokenDataset expects x/y with shape (N, T).")
        self.x = x
        self.y = y
    def __len__(self) -> int:
        return int(self.x.shape[0])
    def __getitem__(self, i: int):
        return self.x[i].to(dtype=torch.long), self.y[i].to(dtype=torch.long)

def build_or_load_packed_cache(
    pairs,
    idxs: List[int],
    seq_len: int,
    stoi: Dict[str, int],
    cache_tag: str,
    cache_dir: str = "cache",
) -> Tuple[PackedTokenDataset, str, bool]:
    """
    Build or load a contiguous-token cache.
    This concatenates tokenized examples into one long stream and then chunks it
    into fixed windows so the model learns next-token prediction over every
    position, which is usually both faster and more token-efficient than
    training on isolated (context,target) pairs.
    Word-level only in this implementation.
    """
    os.makedirs(cache_dir, exist_ok=True)
    vocab_sig = hashlib.sha256(
        json.dumps(sorted(stoi.items()), separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:12]
    idx_sig = hashlib.sha256(str((len(idxs), idxs[0] if idxs else -1, idxs[-1] if idxs else -1)).encode("utf-8")).hexdigest()[:10]
    cache_path = str(Path(cache_dir) / f"packed_{cache_tag}_L{int(seq_len)}_V{len(stoi)}_{idx_sig}_{vocab_sig}.pt")
    if os.path.exists(cache_path):
        try:
            blob = torch.load(cache_path, map_location="cpu")
            if isinstance(blob, dict) and blob.get("kind") == "packed_tokens_v1":
                return PackedTokenDataset(blob["x"], blob["y"]), cache_path, True
        except Exception:
            pass
    eos_id = int(stoi.get(EOS, stoi.get(PAD, 0)))
    unk_id = int(stoi.get(UNK, 1))
    stream: List[int] = []
    for src_i in idxs:
        ctx, tgt = pairs[src_i]
        toks = tok_ctx(ctx) + tok_tgt(tgt)
        if toks:
            stream.extend(int(stoi.get(t, unk_id)) for t in toks)
        stream.append(eos_id)
    if len(stream) < int(seq_len) + 1:
        raise ValueError("Packed cache needs at least seq_len+1 tokens.")
    T = int(seq_len)
    n = (len(stream) - 1) // T
    usable = n * T + 1
    arr = torch.tensor(stream[:usable], dtype=torch.int32)
    x = arr[:-1].view(n, T).contiguous()
    y = arr[1:].view(n, T).contiguous()
    blob = {
        "kind": "packed_tokens_v1",
        "x": x,
        "y": y,
        "meta": {"seq_len": T, "n": int(n), "tokens": int(usable), "cache_tag": str(cache_tag)},
    }
    tmp = cache_path + ".tmp"
    torch.save(blob, tmp)
    os.replace(tmp, cache_path)
    return PackedTokenDataset(x, y), cache_path, False

def diagnose_targets(pairs, topn: int = 80) -> None:
    """
    Print basic dataset statistics. Accepts lists, PairStream, or MultiPairStream.
    """
    tgt_counter: Counter = Counter()
    count = 0
    # Use indexed access for streams (avoids loading all at once for very large datasets)
    n = len(pairs)
    # Sample at most 500k for speed
    stride = max(1, n // 500_000)
    for i in range(0, n, stride):
        _, t = pairs[i]
        tgt_counter[t] += 1
        count += 1
    top = tgt_counter.most_common(20)
    print(f"[data] pairs={n:,}  (sampled {count:,} for target diag)")
    print(f"[data] top targets: {top}")
    foreign_markers = {
        "que", "de", "adj", "prov", "mesmo", "das", "dos", "uma", "um",
        "nao", "não", "para", "por", "com", "se",
    }
    stop = {"the", "and", "to", "of", "a", "in", "i", "was", "he", "she", "it", "that", "you", "her", "his"}
    punct = {".", ",", ";", "-", "(", ")", ":", "!", "?"}
    top80 = [w for w, _ in tgt_counter.most_common(topn)]
    foreign_hits = sum(1 for w in top80 if w.lower() in foreign_markers)
    stop_hits    = sum(1 for w in top80 if w.lower() in stop)
    punct_hits   = sum(1 for w in top80 if w in punct)
    print(f"[diag] top{topn}: stop_hits={stop_hits}, foreign_hits={foreign_hits}, punct_hits={punct_hits}")
    if foreign_hits >= 6:
        print("[warn] dataset looks mixed-language or dictionary-like (lots of de/que/adj/prov).")
# ─────────────────────────────────────────────────────────────────────────────
# 5. Cache
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class CacheCfg:
    dataset_pkl: str
    seq_len: int
    stride_pairs: int
    max_pairs: int
    max_vocab: int
    min_freq: int
    vocab_sample_pairs: int
    vocab_stride: int
def hash_cfg(cfg: Any) -> str:
    d = asdict(cfg) if hasattr(cfg, "__dataclass_fields__") else dict(cfg)
    s = json.dumps(d, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]
def _validate_cache_blob(blob: Any) -> bool:
    """Return True iff blob is a well-formed vocab_only cache."""
    return (
        isinstance(blob, dict)
        and blob.get("kind") == "vocab_only"
        and "stoi" in blob
        and "itos" in blob
        and "idxs" in blob
    )
def build_or_load_cache(cfg: CacheCfg, cache_dir: str = "cache") -> Tuple[dict, str, bool]:
    """
    Build or load a vocab + index cache.
    Cache stores:
      - stoi / itos  (as plain Python dicts/lists — not tensors)
      - idxs:        list[int] after stride and optional cap
    Does NOT store encoded X tensors (those are encoded on-the-fly).
    """
    os.makedirs(cache_dir, exist_ok=True)
    key = hash_cfg(cfg)
    base = (
        f"cache_{Path(cfg.dataset_pkl).stem}"
        f"_L{cfg.seq_len}_S{cfg.stride_pairs}_MP{cfg.max_pairs}"
        f"_V{cfg.max_vocab}_F{cfg.min_freq}_SV{cfg.vocab_sample_pairs}_SS{cfg.vocab_stride}"
        f"_{key}.pt"
    )
    cache_path = str(Path(cache_dir) / base)
    if os.path.exists(cache_path):
        try:
            try:
                blob = torch.load(cache_path, map_location="cpu", weights_only=False)
            except Exception:
                blob = torch.load(cache_path, map_location="cpu")
            # Validate immediately after loading — don't assume format is correct
            if _validate_cache_blob(blob):
                return blob, cache_path, True
            print(f"[cache] WARNING: unexpected cache format at {cache_path}; rebuilding.")
        except Exception as e:
            print(f"[cache] WARNING: cache corrupted: {cache_path}")
            print(f"[cache] rebuilding (reason: {type(e).__name__}: {e})")
        try:
            os.remove(cache_path)
            print("[cache] deleted corrupted/invalid cache.")
        except Exception:
            pass
    pairs = load_pairs(cfg.dataset_pkl)
    n_total = len(pairs)
    if n_total == 0:
        raise ValueError("Dataset has 0 pairs.")
    stride = max(1, int(cfg.stride_pairs))
    idxs = list(range(0, n_total, stride))
    if cfg.max_pairs and cfg.max_pairs > 0 and len(idxs) > int(cfg.max_pairs):
        idxs = idxs[: int(cfg.max_pairs)]
    print(f"[cache] pairs used: {len(idxs):,} (after stride/max_pairs)")
    sample_n = int(cfg.vocab_sample_pairs) if cfg.vocab_sample_pairs and cfg.vocab_sample_pairs > 0 else min(250_000, len(idxs))
    stride2 = max(1, int(cfg.vocab_stride))
    use_idxs = idxs[::stride2]
    if len(use_idxs) > sample_n:
        use_idxs = use_idxs[:sample_n]
    pairs_for_vocab = [pairs[i] for i in use_idxs]
    print("[cache] building vocab…")
    stoi = build_vocab(
        pairs_for_vocab,
        VocabCfg(
            max_vocab=int(cfg.max_vocab),
            min_freq=int(cfg.min_freq),
            vocab_sample_pairs=len(pairs_for_vocab),
            vocab_stride=1,
        ),
    )
    itos = invert_vocab(stoi)
    print(f"[cache] vocab size: {len(itos):,}")
    blob = {
        "kind": "vocab_only",
        "stoi": stoi,
        "itos": itos,
        "idxs": idxs,
        "meta": {
            "dataset_pkl": str(cfg.dataset_pkl),
            "seq_len": int(cfg.seq_len),
            "stride_pairs": int(cfg.stride_pairs),
            "max_pairs": int(cfg.max_pairs) if cfg.max_pairs else 0,
            "max_vocab": int(cfg.max_vocab),
            "min_freq": int(cfg.min_freq),
            "vocab_sample_pairs": int(cfg.vocab_sample_pairs),
            "vocab_stride": int(cfg.vocab_stride),
            "n_pairs_total": int(n_total),
        },
    }
    # Atomic write: write to .tmp then rename so a crash mid-save doesn't corrupt the cache
    tmp_path = cache_path + ".tmp"
    torch.save(blob, tmp_path)
    os.replace(tmp_path, cache_path)
    print(f"[cache] saved -> {cache_path}")
    return blob, cache_path, False
@dataclass
class IdxCacheCfg:
    dataset_pkl: str
    stride_pairs: int
    max_pairs: int
def build_or_load_idx_cache(cfg: IdxCacheCfg, cache_dir: str = "cache") -> Tuple[List[int], str, bool]:
    """
    Lightweight cache for just the sampled pair indices.
    Used on resume so we do NOT rebuild vocab (which would break checkpoint compat).
    """
    os.makedirs(cache_dir, exist_ok=True)
    key = hash_cfg(cfg)
    base = (
        f"idxcache_{Path(cfg.dataset_pkl).stem}"
        f"_S{cfg.stride_pairs}_MP{cfg.max_pairs}"
        f"_{key}.pt"
    )
    cache_path = str(Path(cache_dir) / base)
    if os.path.exists(cache_path):
        try:
            try:
                blob = torch.load(cache_path, map_location="cpu", weights_only=False)
            except Exception:
                blob = torch.load(cache_path, map_location="cpu")
            if isinstance(blob, dict) and blob.get("kind") == "idx_only_v1" and "idxs" in blob:
                return list(blob["idxs"]), cache_path, True
        except Exception:
            pass
    pairs = load_pairs(cfg.dataset_pkl)
    n_total = len(pairs)
    if n_total == 0:
        raise ValueError("Dataset has 0 pairs.")
    stride = max(1, int(cfg.stride_pairs))
    idxs = list(range(0, n_total, stride))
    if cfg.max_pairs and cfg.max_pairs > 0 and len(idxs) > int(cfg.max_pairs):
        idxs = idxs[: int(cfg.max_pairs)]
    blob = {
        "kind": "idx_only_v1",
        "idxs": idxs,
        "meta": {
            "dataset_pkl": str(cfg.dataset_pkl),
            "stride_pairs": int(cfg.stride_pairs),
            "max_pairs": int(cfg.max_pairs) if cfg.max_pairs else 0,
            "n_pairs_total": int(n_total),
        },
    }
    tmp_path = cache_path + ".tmp"
    torch.save(blob, tmp_path)
    os.replace(tmp_path, cache_path)
    return idxs, cache_path, False
# ─────────────────────────────────────────────────────────────────────────────
# 6. Models
# ─────────────────────────────────────────────────────────────────────────────
class TinyTransformer(nn.Module):
    """
    Causal encoder-style transformer.  Good default for next-word prediction.
    Uses pre-norm (norm_first=True), GELU activations, learned positional embeddings.
    """
    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 8,
        d_ff: int = 2048,
        dropout: float = 0.1,
        tie_weights: bool = False,
        head_bias: bool = True,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.d_ff = int(d_ff)
        self.dropout_p = float(dropout)
        self.tok = nn.Embedding(self.vocab_size, self.d_model)
        self.pos = nn.Embedding(self.seq_len, self.d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=self.d_ff,
            dropout=self.dropout_p,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=self.n_layers)
        self.ln = nn.LayerNorm(self.d_model)
        self.head = nn.Linear(self.d_model, self.vocab_size, bias=bool(head_bias))
        if bool(tie_weights):
            self.head.weight = self.tok.weight
        self.register_buffer("_causal", self._build_causal_mask(self.seq_len), persistent=False)
    @staticmethod
    def _build_causal_mask(L: int) -> torch.Tensor:
        return torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        if T != self.seq_len:
            raise ValueError(f"expected seq_len={self.seq_len}, got {T}")
        pos_ids = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        h = self.tok(x) + self.pos(pos_ids)
        h = self.enc(h, mask=self._causal.to(x.device))
        h = self.ln(h)
        last = h[:, -1, :]          # (B, d_model) — predict from final position
        return self.head(last)      # (B, vocab_size)
class TinyMLP(nn.Module):
    """
    Non-attention baseline architecture.  Fast to train, useful for debugging
    pipelines.  Returns (B, vocab_size) by pooling the last position.
    """
    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        tie_weights: bool = False,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model)
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_weights:
            self.head.weight = self.tok_emb.weight
    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        # idx: (B, T) — return (B, vocab_size) prediction from last position
        x = self.tok_emb(idx)           # (B, T, d_model)
        x = self.drop(x)
        x = self.fc2(self.act(self.fc1(x)))
        x = self.ln(x)
        last = x[:, -1, :]              # (B, d_model)
        return self.head(last)          # (B, vocab_size)
# ── GPT-style blocks (DeepSeek-inspired knobs) ───────────────────────────────
class RMSNorm(nn.Module):
    """Root-mean-square layer normalisation (no bias, no mean subtraction)."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return (x / rms) * self.weight
def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)
def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    cos_ = cos[None, None, :, :]
    sin_ = sin[None, None, :, :]
    q = (q * cos_) + (_rotate_half(q) * sin_)
    k = (k * cos_) + (_rotate_half(k) * sin_)
    return q, k
class RoPECache(nn.Module):
    """Pre-computes and caches RoPE sin/cos tensors."""
    def __init__(self, head_dim: int, base: float = 10000.0, max_len: int = 4096):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE head_dim must be even.")
        self.head_dim = head_dim
        self.base = base
        self.max_len = max_len
        self.register_buffer("cos_cache", torch.empty(0), persistent=False)
        self.register_buffer("sin_cache", torch.empty(0), persistent=False)
    def _build(self, device: torch.device, dtype: torch.dtype, seq_len: int) -> None:
        inv_freq = 1.0 / (
            self.base
            ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim)
        )
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.einsum("t,f->tf", t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos_cache = emb.cos().to(dtype=dtype)
        self.sin_cache = emb.sin().to(dtype=dtype)
    def get(self, x: torch.Tensor, seq_len: int):
        device, dtype = x.device, x.dtype
        if (
            self.cos_cache.numel() == 0
            or self.cos_cache.shape[0] < seq_len
            or self.cos_cache.device != device
            or self.cos_cache.dtype != dtype
        ):
            self._build(device, dtype, max(seq_len, self.max_len))
        return self.cos_cache[:seq_len], self.sin_cache[:seq_len]
@dataclass
class KVCache:
    """Incremental key/value cache for autoregressive generation."""
    k: torch.Tensor  # (B, H_kv, T, head_dim)
    v: torch.Tensor  # (B, H_kv, T, head_dim)
    @staticmethod
    def empty(
        device: torch.device, dtype: torch.dtype, bsz: int, n_kv_heads: int, kv_dim: int
    ) -> "KVCache":
        k = torch.empty((bsz, n_kv_heads, 0, kv_dim), device=device, dtype=dtype)
        v = torch.empty((bsz, n_kv_heads, 0, kv_dim), device=device, dtype=dtype)
        return KVCache(k=k, v=v)
    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> "KVCache":
        self.k = torch.cat([self.k, k_new], dim=2)
        self.v = torch.cat([self.v, v_new], dim=2)
        return self
class SwiGLU(nn.Module):
    """SwiGLU feed-forward block (no bias). Common in modern LLMs for efficiency."""
    def __init__(self, dim: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(dim, hidden, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)
        self.drop = nn.Dropout(dropout)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(self.drop(F.silu(self.w1(x)) * self.w2(x)))
class GPTAttention(nn.Module):
    """
    Multi-head (or grouped-query) self-attention with RoPE positional encoding.
    Key parameters:
      n_kv_heads    — number of key/value heads; set < n_heads to enable GQA
      window_size   — if set, only attend to the nearest W tokens (Sliding Window
                      Attention). None means standard full causal attention.
                      SWA reduces attention memory from O(T²) to O(T×W), enabling
                      much longer sequences on constrained GPUs.
    """
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        dropout: float = 0.0,
        rope_base: float = 10000.0,
        rope_max_len: int = 4096,
        latent_kv_dim: Optional[int] = None,
        window_size: Optional[int] = None,
    ):
        super().__init__()
        self.d_model    = d_model
        self.n_heads    = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        self.window_size = window_size   # None → full causal attention
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        self.head_dim = d_model // n_heads
        if latent_kv_dim is not None and latent_kv_dim != self.head_dim:
            raise ValueError(
                f"latent_kv_dim ({latent_kv_dim}) must equal head_dim ({self.head_dim})."
            )
        self.kv_dim = self.head_dim
        self.rope = RoPECache(head_dim=self.kv_dim, base=rope_base, max_len=rope_max_len)
        self.q_proj   = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj   = nn.Linear(d_model, self.n_kv_heads * self.kv_dim, bias=False)
        self.v_proj   = nn.Linear(d_model, self.n_kv_heads * self.kv_dim, bias=False)
        self.out_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
        self.drop     = nn.Dropout(dropout)
    @staticmethod
    def _make_causal_mask(T: int, window_size: Optional[int], device) -> torch.Tensor:
        """
        Build a boolean causal mask of shape (T, T).
        True  = attend,  False = do not attend.
        window_size=None  → standard lower-triangular (full causal)
        window_size=W     → attend only to the nearest W tokens:
                            mask[i, j] = True  iff  i - W < j <= i
        """
        mask = torch.ones(T, T, dtype=torch.bool, device=device).tril()
        if window_size is not None and window_size < T:
            # Mask out tokens more than window_size steps in the past
            too_old = torch.ones(T, T, dtype=torch.bool, device=device).tril(-(window_size + 1))
            mask = mask & ~too_old
        return mask   # (T, T)
    def forward(self, x: torch.Tensor, kv_cache: Optional[KVCache] = None):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads,    self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.kv_dim  ).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.kv_dim  ).transpose(1, 2)
        total_len = (kv_cache.k.shape[2] + T) if kv_cache is not None else T
        cos, sin = self.rope.get(k, seq_len=total_len)
        cos = cos[-T:]
        sin = sin[-T:]
        q, k = apply_rope(q, k, cos, sin)
        if kv_cache is not None:
            kv_cache.append(k, v)
            k_full, v_full = kv_cache.k, kv_cache.v
        else:
            k_full, v_full = k, v
        if self.n_kv_heads != self.n_heads:
            if self.n_heads % self.n_kv_heads != 0:
                raise ValueError("n_heads must be divisible by n_kv_heads for GQA.")
            repeat  = self.n_heads // self.n_kv_heads
            k_full  = k_full.repeat_interleave(repeat, dim=1)
            v_full  = v_full.repeat_interleave(repeat, dim=1)
        S = k_full.shape[2]   # key sequence length (may include cached tokens)
        if self.window_size is None:
            # Fast path: let sdpa handle the causal mask
            y = F.scaled_dot_product_attention(
                q, k_full, v_full,
                attn_mask=None,
                dropout_p=self.drop.p if self.training else 0.0,
                is_causal=(kv_cache is None),   # incremental decode has no future tokens
            )
        else:
            # SWA path: build explicit mask and pass to sdpa
            # For simplicity during training (kv_cache=None), build a (T, S) window mask
            # where S == T. During incremental decode we fall back to standard causal.
            if kv_cache is None:
                # Training: full (T, T) sliding-window causal mask
                mask_2d = self._make_causal_mask(T, self.window_size, device=x.device)
                # Convert bool mask to additive float mask for sdpa
                # True → 0.0, False → -inf
                attn_bias = torch.zeros(T, T, dtype=x.dtype, device=x.device)
                attn_bias = attn_bias.masked_fill(~mask_2d, float("-inf"))
                attn_bias = attn_bias.unsqueeze(0).unsqueeze(0)  # (1, 1, T, T)
                y = F.scaled_dot_product_attention(
                    q, k_full, v_full,
                    attn_mask=attn_bias,
                    dropout_p=self.drop.p if self.training else 0.0,
                    is_causal=False,   # mask already encodes causality + window
                )
            else:
                # Incremental decode: only 1 query token, attend to recent cache
                # Trim KV cache to window_size if it has grown beyond it
                if S > self.window_size:
                    k_full = k_full[:, :, -self.window_size:, :]
                    v_full = v_full[:, :, -self.window_size:, :]
                y = F.scaled_dot_product_attention(
                    q, k_full, v_full,
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=False,
                )
        y = y.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        y = self.out_proj(y)
        y = self.drop(y)
        return y, kv_cache
class GPTBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: Optional[int],
        d_ff: int,
        dropout: float,
        rope_base: float,
        rope_max_len: int,
        latent_kv_dim: Optional[int],
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn  = GPTAttention(
            d_model, n_heads,
            n_kv_heads=n_kv_heads, dropout=dropout,
            rope_base=rope_base, rope_max_len=rope_max_len,
            latent_kv_dim=latent_kv_dim,
        )
        self.norm2 = RMSNorm(d_model)
        self.mlp   = SwiGLU(d_model, d_ff, dropout=dropout)
    def forward(self, x: torch.Tensor, kv_cache: Optional[KVCache] = None):
        a, kv_cache = self.attn(self.norm1(x), kv_cache=kv_cache)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x, kv_cache
class GPTModel(nn.Module):
    """
    GPT-style causal language model with:
      - RoPE positional encoding
      - RMSNorm + SwiGLU (instead of LayerNorm + ReLU/GELU)
      - Optional GQA via n_kv_heads < n_heads
      - KV-cache support for fast autoregressive generation
    """
    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.0,
        tie_weights: bool = True,
        n_kv_heads: Optional[int] = None,
        rope_base: float = 10000.0,
        rope_max_len: int = 4096,
        latent_kv_dim: Optional[int] = None,
    ):
        super().__init__()
        self.vocab_size  = vocab_size
        self.seq_len     = seq_len
        self.d_model     = d_model
        self.n_layers    = n_layers
        self.n_heads     = n_heads
        self.n_kv_heads  = n_kv_heads or n_heads
        self.kv_dim      = d_model // n_heads   # always == head_dim now
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.drop    = nn.Dropout(dropout)
        self.blocks  = nn.ModuleList([
            GPTBlock(d_model, n_heads, n_kv_heads, d_ff, dropout, rope_base, rope_max_len, latent_kv_dim)
            for _ in range(n_layers)
        ])
        self.norm_f  = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight
    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        if T > self.seq_len:
            idx = idx[:, -self.seq_len :]
            T = idx.shape[1]
        x = self.drop(self.tok_emb(idx))
        for blk in self.blocks:
            x, _ = blk(x, kv_cache=None)
        x = self.norm_f(x)
        return self.lm_head(x[:, -1, :])   # (B, vocab_size) — last position only
    @torch.no_grad()
    def init_kv_cache(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> List[KVCache]:
        return [
            KVCache.empty(device, dtype, batch_size, self.n_kv_heads, self.kv_dim)
            for _ in range(self.n_layers)
        ]
    def forward_incremental(
        self, idx_last: torch.Tensor, kv_caches: List[KVCache]
    ) -> Tuple[torch.Tensor, List[KVCache]]:
        """
        Feed a single new token (idx_last: shape (B, 1)) and update the KV caches.
        Returns (logits (B, vocab_size), updated_caches).
        """
        x = self.drop(self.tok_emb(idx_last))
        new_caches: List[KVCache] = []
        for blk, cache in zip(self.blocks, kv_caches):
            x, cache = blk(x, kv_cache=cache)
            new_caches.append(cache)
        x = self.norm_f(x)
        logits = self.lm_head(x[:, -1, :])   # (B, vocab_size)
        return logits, new_caches
# ── Architecture registry ─────────────────────────────────────────────────────
# ── Architecture registry ─────────────────────────────────────────────────────
# Phase-4 new model classes inserted here ↓
# ─────────────────────────────────────────────────────────────────────────────
# 7b. Phase-4 Model Components
#      MLAKVCache, MLAttention, DeepSeekMoEFFN, GPTBlockV2, MTPModule, GPTModelV2
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class MLAKVCache:
    """
    Compressed KV cache for Multi-Head Latent Attention.
    Stores (c_kv, k_r) per token instead of full (K, V):
      c_kv : (B, T, kv_latent_dim) — content latent (reconstructs K and V)
      k_r  : (B, T, rope_head_dim) — decoupled positional key
    Cache footprint vs standard MHA:
      MHA  : 2 × n_heads × head_dim  floats / token
      MLA  : kv_latent_dim + rope_head_dim floats / token
      For d_model=512, n_heads=8, kv_latent_dim=128, rope_head_dim=32 → ~4.6× smaller
    """
    c_kv: torch.Tensor   # (B, T, kv_latent_dim)
    k_r:  torch.Tensor   # (B, T, rope_head_dim)
    @staticmethod
    def empty(device, dtype, bsz: int, kv_latent_dim: int, rope_head_dim: int) -> "MLAKVCache":
        return MLAKVCache(
            c_kv=torch.empty(bsz, 0, kv_latent_dim, device=device, dtype=dtype),
            k_r =torch.empty(bsz, 0, rope_head_dim,  device=device, dtype=dtype),
        )
    def append(self, c_kv_new: torch.Tensor, k_r_new: torch.Tensor) -> "MLAKVCache":
        self.c_kv = torch.cat([self.c_kv, c_kv_new], dim=1)
        self.k_r  = torch.cat([self.k_r,  k_r_new],  dim=1)
        return self
    @property
    def seq_len(self) -> int:
        return self.c_kv.shape[1]
class MLAttention(nn.Module):
    """
    Multi-Head Latent Attention (MLA) — as in DeepSeek-V2/V3.
    Architecture:
      KV path  : h → W_DKV → c_KV  (kv_latent_dim; cached)
                 c_KV → W_UK → K_content  (n_heads × head_dim)
                 c_KV → W_UV → V          (n_heads × head_dim)
                 h   → W_KR → k_r         (rope_head_dim; cached separately)
      Q path   : h → W_DQ → c_Q   (q_latent_dim)
                 c_Q → W_UQ → q_content   (n_heads × head_dim)
                 h   → W_QR → q_r         (n_heads × rope_head_dim)
      Attention: Q_full = cat(q_content, q_r_rotated)     dim = head_dim + rope_head_dim
                 K_full = cat(K_content, k_r_rotated×H)   dim = head_dim + rope_head_dim
                 sdpa(Q_full, K_full, V)  →  (B, n_heads, T, head_dim)
    Decoupled RoPE: only k_r and q_r carry positional information. The content
    latents are position-agnostic, which is what makes the cache compression work.
    """
    def __init__(
        self,
        d_model:       int,
        n_heads:       int,
        kv_latent_dim: int,
        rope_head_dim: int,
        q_latent_dim:  Optional[int] = None,
        dropout:       float = 0.0,
        rope_base:     float = 10000.0,
        rope_max_len:  int   = 4096,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        if rope_head_dim % 2 != 0:
            raise ValueError("rope_head_dim must be even (required by RoPE).")
        self.n_heads       = n_heads
        self.head_dim      = d_model // n_heads
        self.kv_latent_dim = kv_latent_dim
        self.rope_head_dim = rope_head_dim
        self.q_latent_dim  = q_latent_dim or kv_latent_dim
        self.attn_dim      = self.head_dim + rope_head_dim  # Q/K inner dimension
        # ── KV compression ────────────────────────────────────────────────────
        self.W_DKV = nn.Linear(d_model,       kv_latent_dim,             bias=False)
        self.W_UK  = nn.Linear(kv_latent_dim, n_heads * self.head_dim,   bias=False)
        self.W_UV  = nn.Linear(kv_latent_dim, n_heads * self.head_dim,   bias=False)
        self.W_KR  = nn.Linear(d_model,       rope_head_dim,             bias=False)
        # ── Q compression ─────────────────────────────────────────────────────
        self.W_DQ  = nn.Linear(d_model,          self.q_latent_dim,         bias=False)
        self.W_UQ  = nn.Linear(self.q_latent_dim, n_heads * self.head_dim,  bias=False)
        self.W_QR  = nn.Linear(d_model,           n_heads * rope_head_dim,  bias=False)
        # ── Output ────────────────────────────────────────────────────────────
        self.out_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
        self.drop     = nn.Dropout(dropout)
        # RoPE operates on rope_head_dim dimensions
        self.rope = RoPECache(head_dim=rope_head_dim, base=rope_base, max_len=rope_max_len)
    def _apply_rope_4d(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Apply RoPE to x: (B, H, T, D) using cos/sin of shape (T, D)."""
        cos_ = cos[None, None]   # (1, 1, T, rope_head_dim)
        sin_ = sin[None, None]
        return (x * cos_) + (_rotate_half(x) * sin_)
    def forward(self, x: torch.Tensor, kv_cache: Optional[MLAKVCache] = None):
        B, T, _ = x.shape
        # ── KV path ───────────────────────────────────────────────────────────
        c_kv   = self.W_DKV(x)                                         # (B, T, kv_latent_dim)
        k_r    = self.W_KR(x)                                          # (B, T, rope_head_dim)
        # ── Q path ────────────────────────────────────────────────────────────
        c_q    = self.W_DQ(x)                                          # (B, T, q_latent_dim)
        q_cont = self.W_UQ(c_q).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # (B, n_heads, T, head_dim)
        q_r    = self.W_QR(x).view(B, T, self.n_heads, self.rope_head_dim).transpose(1, 2)
        # (B, n_heads, T, rope_head_dim)
        # ── RoPE ──────────────────────────────────────────────────────────────
        total_len = (kv_cache.seq_len + T) if kv_cache is not None else T
        cos_full, sin_full = self.rope.get(k_r, seq_len=total_len)   # (total_len, rope_head_dim)
        cos_t = cos_full[-T:]   # (T, rope_head_dim) — current positions
        sin_t = sin_full[-T:]
        q_r   = self._apply_rope_4d(q_r, cos_t, sin_t)               # rotate Q rope dims
        # ── Build full K, V (from cache + current) ────────────────────────────
        if kv_cache is not None:
            kv_cache.append(c_kv, k_r)
            c_kv_full = kv_cache.c_kv                                  # (B, T_full, kv_latent_dim)
            k_r_full  = kv_cache.k_r                                   # (B, T_full, rope_head_dim)
            T_full    = kv_cache.seq_len
        else:
            c_kv_full = c_kv
            k_r_full  = k_r
            T_full    = T
        k_cont = self.W_UK(c_kv_full).view(B, T_full, self.n_heads, self.head_dim).transpose(1, 2)
        v      = self.W_UV(c_kv_full).view(B, T_full, self.n_heads, self.head_dim).transpose(1, 2)
        # Rotate k_r for all positions in the cache
        cos_all = cos_full[:T_full]
        sin_all = sin_full[:T_full]
        k_r_4d  = k_r_full[:, None, :, :]                             # (B, 1, T_full, rope_head_dim)
        k_r_rot = self._apply_rope_4d(k_r_4d, cos_all, sin_all)       # (B, 1, T_full, rope_head_dim)
        k_r_rot = k_r_rot.expand(-1, self.n_heads, -1, -1)            # (B, n_heads, T_full, rope_head_dim)
        # ── Attention ─────────────────────────────────────────────────────────
        Q = torch.cat([q_cont, q_r],   dim=-1)                        # (B, H, T,     head_dim + rope_head_dim)
        K = torch.cat([k_cont, k_r_rot], dim=-1)                      # (B, H, T_full, head_dim + rope_head_dim)
        # V shape: (B, H, T_full, head_dim)   — sdpa handles Q/K dim ≠ V dim
        y = F.scaled_dot_product_attention(
            Q, K, v,
            attn_mask=None,
            dropout_p=self.drop.p if self.training else 0.0,
            is_causal=True,
        )   # → (B, n_heads, T, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.out_proj(self.drop(y)), kv_cache
# ─────────────────────────────────────────────────────────────────────────────
# DeepSeekMoE Feed-Forward Network
# ─────────────────────────────────────────────────────────────────────────────
class DeepSeekMoEFFN(nn.Module):
    """
    Mixture-of-Experts FFN with DeepSeek's fine-grained design choices:
      n_shared_experts  — always-activated "generalist" experts (handle common patterns)
      n_experts         — pool of routed "specialist" experts
      n_active_experts  — how many specialist experts each token is routed to
    Key innovation — aux-loss-free load balancing:
      Rather than adding an auxiliary entropy loss (which degrades quality),
      the router maintains a per-expert bias term. If an expert is over-subscribed
      the bias is decreased; if under-subscribed it is increased. The bias
      ONLY affects the routing decision — the contribution weights use the
      original unbiased scores, so gradients are never polluted.
    Recommended config for this codebase:
      n_shared=2, n_experts=8, n_active=2, d_expert = d_model * 2
      (total params ≈ same as a dense SwiGLU with d_ff = d_model * (2+2))
    """
    def __init__(
        self,
        d_model:          int,
        n_experts:        int   = 8,
        n_active_experts: int   = 2,
        n_shared_experts: int   = 2,
        d_expert:         Optional[int] = None,
        dropout:          float = 0.0,
        bias_lr:          float = 1e-3,
    ):
        super().__init__()
        if d_expert is None:
            # Scale expert hidden so total params ≈ a dense d_ff = 4*d_model
            d_expert = max(64, (4 * d_model) // max(1, n_experts // 2))
        self.n_experts        = n_experts
        self.n_active         = min(n_active_experts, n_experts)
        self.bias_lr          = bias_lr
        # Shared (always-on) experts
        self.shared = nn.ModuleList([
            SwiGLU(d_model, d_expert, dropout) for _ in range(n_shared_experts)
        ])
        # Routed specialist experts
        self.experts = nn.ModuleList([
            SwiGLU(d_model, d_expert, dropout) for _ in range(n_experts)
        ])
        # Router: maps hidden state → per-expert affinity scores
        self.router = nn.Linear(d_model, n_experts, bias=False)
        # Load-balancing bias (updated without backprop)
        self.register_buffer("router_bias", torch.zeros(n_experts))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        N = B * T
        xf = x.reshape(N, D)                               # (N, D)
        # ── Shared experts (always run) ───────────────────────────────────────
        shared_out = torch.zeros_like(xf)
        for e in self.shared:
            shared_out = shared_out + e(xf)
        # ── Router ────────────────────────────────────────────────────────────
        scores = self.router(xf)                           # (N, n_experts)
        # Routing decision uses scores + bias (bias nudges load balancing)
        routing_scores = scores + self.router_bias.unsqueeze(0)
        _, topk_idx    = routing_scores.topk(self.n_active, dim=-1)   # (N, n_active)
        # Contribution weights use ORIGINAL scores (no bias — keeps gradients clean)
        topk_weights = F.softmax(
            scores.gather(1, topk_idx), dim=-1
        )                                                  # (N, n_active)
        # ── Routed experts ────────────────────────────────────────────────────
        expert_out = torch.zeros_like(xf)
        for k in range(self.n_active):
            ei_per_token = topk_idx[:, k]                  # (N,) — which expert for slot k
            w_k          = topk_weights[:, k]              # (N,) — its weight
            for ei in range(self.n_experts):
                mask = (ei_per_token == ei)
                if mask.any():
                    expert_out[mask] = expert_out[mask] + (
                        w_k[mask].unsqueeze(-1) * self.experts[ei](xf[mask])
                    )
        # ── Aux-loss-free load balancing (no gradient) ───────────────────────
        if self.training:
            with torch.no_grad():
                # Fraction of tokens assigned to each expert across this batch
                one_hot = F.one_hot(topk_idx, self.n_experts).float()  # (N, n_active, E)
                load    = one_hot.sum(dim=1).mean(dim=0)               # (E,)
                target  = float(self.n_active) / self.n_experts
                # Decrease bias if over-loaded, increase if under-loaded
                self.router_bias.data.add_(self.bias_lr * (target - load))
        return (shared_out + expert_out).reshape(B, T, D)
# ─────────────────────────────────────────────────────────────────────────────
# GPTBlockV2 — configurable attention (MLA or standard) + FFN (MoE or SwiGLU)
# ─────────────────────────────────────────────────────────────────────────────
class GPTBlockV2(nn.Module):
    """
    Transformer block that selects attention and FFN implementations at
    construction time based on flags.
    use_mla=True  → MLAttention  (MLA)
    use_mla=False → GPTAttention (standard RoPE GQA, Phase-3 default)
    use_moe=True  → DeepSeekMoEFFN
    use_moe=False → SwiGLU
    """
    def __init__(
        self,
        d_model:          int,
        n_heads:          int,
        d_ff:             int,
        dropout:          float,
        # MLA knobs
        use_mla:          bool          = False,
        kv_latent_dim:    int           = 128,
        rope_head_dim:    int           = 32,
        q_latent_dim:     Optional[int] = None,
        rope_base:        float         = 10000.0,
        rope_max_len:     int           = 4096,
        # GQA / SWA knobs (only used when use_mla=False)
        n_kv_heads:       Optional[int] = None,
        window_size:      Optional[int] = None,   # None → full causal; int → SWA
        # MoE knobs
        use_moe:          bool          = False,
        n_experts:        int           = 8,
        n_active_experts: int           = 2,
        n_shared_experts: int           = 2,
        d_expert:         Optional[int] = None,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        if use_mla:
            self.attn = MLAttention(
                d_model=d_model, n_heads=n_heads,
                kv_latent_dim=kv_latent_dim, rope_head_dim=rope_head_dim,
                q_latent_dim=q_latent_dim, dropout=dropout,
                rope_base=rope_base, rope_max_len=rope_max_len,
            )
        else:
            self.attn = GPTAttention(
                d_model, n_heads, n_kv_heads=n_kv_heads, dropout=dropout,
                rope_base=rope_base, rope_max_len=rope_max_len,
                window_size=window_size,
            )
        self.norm2 = RMSNorm(d_model)
        if use_moe:
            self.mlp = DeepSeekMoEFFN(
                d_model=d_model, n_experts=n_experts,
                n_active_experts=n_active_experts, n_shared_experts=n_shared_experts,
                d_expert=d_expert, dropout=dropout,
            )
        else:
            self.mlp = SwiGLU(d_model, d_ff, dropout=dropout)
    def forward(self, x: torch.Tensor, kv_cache=None):
        a, kv_cache = self.attn(self.norm1(x), kv_cache=kv_cache)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x, kv_cache
# ─────────────────────────────────────────────────────────────────────────────
# MTPModule — Multi-Token Prediction auxiliary head
# ─────────────────────────────────────────────────────────────────────────────
class MTPModule(nn.Module):
    """
    Multi-Token Prediction head (DeepSeek-style).
    Takes the main trunk's hidden states and predicts the token k steps
    ahead (k = 1..n_mtp_heads) from each sequence position.
    In this implementation, MTP is realised as full-sequence causal-LM loss
    with learned per-depth projection heads. Each head is a single linear
    layer on top of a lightweight RMSNorm; the main transformer weights are
    shared (no separate transformer block per head, keeping parameter cost low).
    Training signal:
      depth-0 (main): predict token at position t+1  (standard next-token)
      depth-k (aux) : predict token at position t+1  from a learned linear
                      mixing of the hidden state — forces the model to build
                      representations useful across multiple scales.
    Loss weight for depth k:  w_k = mtp_weight^k
    """
    def __init__(self, d_model: int, vocab_size: int, depth: int):
        super().__init__()
        self.depth = depth
        self.norm  = RMSNorm(d_model)
        # Linear projection: learns a different "view" of the hidden state
        self.proj  = nn.Linear(d_model, d_model, bias=False)
        self.head  = nn.Linear(d_model, vocab_size, bias=False)
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """hidden: (B, T, d_model) → logits (B, T, vocab_size)"""
        return self.head(self.norm(self.proj(hidden)))
# ─────────────────────────────────────────────────────────────────────────────
# GPTModelV2 — Phase-4 flagship model
# ─────────────────────────────────────────────────────────────────────────────
class GPTModelV2(nn.Module):
    """
    GPT-style causal LM with all Phase-4 features:
      MLA attention    (use_mla=True)
        kv_latent_dim  — compressed KV dimension (e.g. d_model // 4)
        rope_head_dim  — decoupled RoPE key/query dimension (e.g. 32)
      MoE FFN          (use_moe=True)
        n_experts      — total specialist experts
        n_active_experts — activated per token (top-k routing)
        n_shared_experts — always-on generalist experts
      Multi-Token Prediction  (n_mtp_heads > 0)
        Adds n_mtp_heads lightweight auxiliary prediction heads.
        When n_mtp_heads > 0 forward() returns (B, T, vocab_size) logits
        for the main head AND a list of (B, T, vocab_size) tensors for the
        auxiliary heads.  Training loop computes the weighted sum of losses.
    Backward compatible: all new features default to off, in which case the
    model behaves like Phase-3 GPTModel.
    """
    def __init__(
        self,
        vocab_size:       int,
        seq_len:          int,
        d_model:          int,
        n_layers:         int,
        n_heads:          int,
        d_ff:             int,
        dropout:          float         = 0.0,
        tie_weights:      bool          = True,
        # Shared attention config
        rope_base:        float         = 10000.0,
        rope_max_len:     int           = 4096,
        # GQA (only when use_mla=False)
        n_kv_heads:       Optional[int] = None,
        # MLA
        use_mla:          bool          = False,
        kv_latent_dim:    int           = 128,
        rope_head_dim:    int           = 32,
        q_latent_dim:     Optional[int] = None,
        # MoE
        use_moe:          bool          = False,
        n_experts:        int           = 8,
        n_active_experts: int           = 2,
        n_shared_experts: int           = 2,
        d_expert:         Optional[int] = None,
        # Multi-token prediction
        n_mtp_heads:      int           = 0,
        mtp_weight:       float         = 0.3,
        # Memory efficiency
        grad_checkpoint:  bool          = False,
    ):
        super().__init__()
        self.vocab_size      = vocab_size
        self.seq_len         = seq_len
        self.d_model         = d_model
        self.n_layers        = n_layers
        self.use_mla         = use_mla
        self.n_mtp_heads     = n_mtp_heads
        self.mtp_weight      = mtp_weight
        self.grad_checkpoint = grad_checkpoint
        self.return_full_logits = False
        # For KV cache sizing
        if use_mla:
            self.kv_latent_dim = kv_latent_dim
            self.rope_head_dim = rope_head_dim
        else:
            self.n_kv_heads = n_kv_heads or n_heads
            self.kv_dim     = d_model // n_heads
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.drop    = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            GPTBlockV2(
                d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout,
                use_mla=use_mla, kv_latent_dim=kv_latent_dim,
                rope_head_dim=rope_head_dim, q_latent_dim=q_latent_dim,
                rope_base=rope_base, rope_max_len=rope_max_len,
                n_kv_heads=n_kv_heads,
                use_moe=use_moe, n_experts=n_experts,
                n_active_experts=n_active_experts,
                n_shared_experts=n_shared_experts, d_expert=d_expert,
            )
            for _ in range(n_layers)
        ])
        self.norm_f  = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        # MTP auxiliary heads (lightweight — no extra transformer layers)
        self.mtp_modules = nn.ModuleList([
            MTPModule(d_model, vocab_size, depth=k + 1)
            for k in range(n_mtp_heads)
        ]) if n_mtp_heads > 0 else nn.ModuleList()
    # ── Forward ───────────────────────────────────────────────────────────────
    def _run_blocks(self, idx: torch.Tensor, kv_caches=None):
        """
        Shared forward pass through embedding + blocks + norm.
        grad_checkpoint=True: recomputes activations during backward instead
        of storing them, reducing peak VRAM by ~sqrt(n_layers) at the cost
        of ~30% slower backward pass. Recommended for 6 GB GPUs with deep
        models. Automatically disabled during inference (no_grad context).
        """
        from torch.utils.checkpoint import checkpoint as _ckpt
        B, T = idx.shape
        if T > self.seq_len:
            idx = idx[:, -self.seq_len:]
            T   = idx.shape[1]
        x = self.drop(self.tok_emb(idx))
        new_caches = []
        use_ckpt = self.grad_checkpoint and torch.is_grad_enabled()
        for i, blk in enumerate(self.blocks):
            cache_i = kv_caches[i] if kv_caches is not None else None
            if use_ckpt and cache_i is None:
                # checkpoint requires a plain function; wrap the block call
                def _blk_fn(x_, blk_=blk):
                    out, _ = blk_(x_, kv_cache=None)
                    return out
                x = _ckpt(_blk_fn, x, use_reentrant=False)
                new_caches.append(None)
            else:
                x, cache_i = blk(x, kv_cache=cache_i)
                new_caches.append(cache_i)
        x = self.norm_f(x)
        return x, new_caches
    def forward(self, idx: torch.Tensor):
        """
        Returns:
          n_mtp_heads == 0 : (B, vocab_size)         — last-position logits
          n_mtp_heads >  0 : (main_logits, [aux_logits_1, …, aux_logits_k])
                             where main_logits shape (B, T, vocab_size)
                             and each aux_logits shape (B, T, vocab_size)
        """
        hidden, _ = self._run_blocks(idx)
        if self.n_mtp_heads == 0 and not getattr(self, "return_full_logits", False):
            return self.lm_head(hidden[:, -1, :])   # (B, V) — standard mode
        main_logits = self.lm_head(hidden)           # (B, T, V) — full sequence
        aux_logits  = [mtp(hidden) for mtp in self.mtp_modules]
        return main_logits, aux_logits
    # ── KV cache helpers ──────────────────────────────────────────────────────
    @torch.no_grad()
    def init_kv_cache(self, batch_size: int, device, dtype) -> list:
        if self.use_mla:
            return [
                MLAKVCache.empty(device, dtype, batch_size,
                                 self.kv_latent_dim, self.rope_head_dim)
                for _ in range(self.n_layers)
            ]
        return [
            KVCache.empty(device, dtype, batch_size, self.n_kv_heads, self.kv_dim)
            for _ in range(self.n_layers)
        ]
    def forward_incremental(self, idx_last: torch.Tensor, kv_caches: list):
        """Single-token incremental decode.  Returns (logits (B,V), new_caches)."""
        hidden, new_caches = self._run_blocks(idx_last, kv_caches=kv_caches)
        logits = self.lm_head(hidden[:, -1, :])
        return logits, new_caches
# ─────────────────────────────────────────────────────────────────────────────
# Phase-6: LayerSpec system — per-layer architecture customization
#   LayerSpec          — dataclass describing one transformer layer
#   parse_layer_spec   — accepts list-of-dicts, pattern string, or LayerSpec list
#   validate_layer_spec — checks for common mistakes before training starts
#   build_block_from_spec — constructs one GPTBlockV2 from a LayerSpec
#   HeterogeneousGPT   — full model built from a list of LayerSpecs
#   PRESET_SPECS       — named preset architecture patterns
#   estimate_vram_spec — per-spec VRAM estimator (accounts for SWA savings)
# ─────────────────────────────────────────────────────────────────────────────
# ── Valid values ──────────────────────────────────────────────────────────────
_VALID_ATTN = {"full", "gqa", "mla", "swa"}
_VALID_FFN  = {"swiglu", "moe", "none"}
@dataclass
class LayerSpec:
    """
    Describes a single transformer block in a heterogeneous model.
    attn_type:
      "full"   — standard causal multi-head attention (or GQA via n_kv_heads)
      "gqa"    — grouped-query attention (alias for full with n_kv_heads set)
      "mla"    — Multi-Head Latent Attention (compressed KV cache)
      "swa"    — Sliding Window Attention (local context, O(T×W) memory)
    ffn_type:
      "swiglu" — standard SwiGLU dense FFN (default)
      "moe"    — Mixture-of-Experts FFN
      "none"   — no FFN (attention-only layer, unusual but valid)
    All other fields default to None, which means "use the model-level default".
    """
    attn_type:    str            = "full"
    ffn_type:     str            = "swiglu"
    # SWA-specific
    window_size:  Optional[int]  = None    # required when attn_type="swa"
    # GQA-specific (overrides model-level n_kv_heads for this layer)
    n_kv_heads:   Optional[int]  = None
    # MLA-specific
    kv_latent_dim: Optional[int] = None
    rope_head_dim: Optional[int] = None
    # MoE-specific
    n_experts:    Optional[int]  = None
    n_active:     Optional[int]  = None
    n_shared:     Optional[int]  = None
    d_expert:     Optional[int]  = None
    # Per-layer overrides
    dropout:      Optional[float] = None   # None = use model default
    grad_ckpt:    bool            = False  # checkpoint this layer specifically
def parse_layer_spec(spec_input, n_layers: Optional[int] = None) -> List["LayerSpec"]:
    """
    Parse a layer specification from multiple possible input formats:
    1. List[LayerSpec]   — already parsed, returned as-is
    2. List[dict]        — each dict is converted to a LayerSpec
    3. str (pattern)     — compact pattern string, e.g.:
                           "full-swa*6-full-swa_moe*3-full"
                           Tokens:
                             "full"      → LayerSpec(attn_type="full")
                             "swa"       → LayerSpec(attn_type="swa", window_size=128)
                             "swa128"    → LayerSpec(attn_type="swa", window_size=128)
                             "mla"       → LayerSpec(attn_type="mla")
                             "moe"       → LayerSpec(attn_type="full", ffn_type="moe")
                             "swa_moe"   → LayerSpec(attn_type="swa",  ffn_type="moe")
                             "mla_moe"   → LayerSpec(attn_type="mla",  ffn_type="moe")
                             "token*N"   → repeat token N times
    4. None/empty        — returns n_layers copies of default LayerSpec("full")
    If n_layers is provided and len(result) != n_layers, raises ValueError.
    """
    if spec_input is None or spec_input == []:
        if n_layers is None:
            raise ValueError("parse_layer_spec: spec_input is None and n_layers not given.")
        return [LayerSpec() for _ in range(n_layers)]
    # Already a list of LayerSpec
    if isinstance(spec_input, list) and spec_input and isinstance(spec_input[0], LayerSpec):
        specs = spec_input
    # List of dicts
    elif isinstance(spec_input, list) and (not spec_input or isinstance(spec_input[0], dict)):
        specs = [_dict_to_layerspec(d) for d in spec_input]
    # Pattern string
    elif isinstance(spec_input, str):
        specs = _parse_pattern_string(spec_input)
    else:
        raise TypeError(f"parse_layer_spec: unsupported input type {type(spec_input)}")
    if n_layers is not None and len(specs) != n_layers:
        raise ValueError(
            f"parse_layer_spec: spec has {len(specs)} layers but n_layers={n_layers}. "
            "Either remove n_layers from config or adjust the spec."
        )
    return specs
def _dict_to_layerspec(d: dict) -> "LayerSpec":
    """Convert a plain dict (from JSON) to a LayerSpec."""
    valid_fields = {f.name for f in LayerSpec.__dataclass_fields__.values()}
    filtered = {k: v for k, v in d.items() if k in valid_fields}
    return LayerSpec(**filtered)
def _parse_pattern_string(pattern: str) -> List["LayerSpec"]:
    """
    Parse a compact pattern string like "full-swa*6-full-mla_moe-swa128*4-full".
    Returns a flat list of LayerSpec objects.
    """
    result: List[LayerSpec] = []
    tokens = pattern.strip().split("-")
    for token in tokens:
        token = token.strip()
        if not token:
            continue
        # Check for repeat suffix: "swa*6"
        repeat = 1
        if "*" in token:
            parts  = token.split("*", 1)
            token  = parts[0].strip()
            repeat = int(parts[1].strip())
        spec = _token_to_layerspec(token)
        result.extend([spec] * repeat)
    return result
def _token_to_layerspec(token: str) -> "LayerSpec":
    """
    Convert a single token like "swa128_moe" to a LayerSpec.
    Format: [attn_token][window_digits][_ffn_token]
    Examples:
      "full"        → attn=full, ffn=swiglu
      "swa"         → attn=swa,  ffn=swiglu, window=128
      "swa64"       → attn=swa,  ffn=swiglu, window=64
      "mla"         → attn=mla,  ffn=swiglu
      "moe"         → attn=full, ffn=moe
      "swa_moe"     → attn=swa,  ffn=moe,    window=128
      "swa128_moe"  → attn=swa,  ffn=moe,    window=128
      "mla_moe"     → attn=mla,  ffn=moe
    """
    token = token.lower().strip()
    # Split on underscore between attn and ffn parts
    parts     = token.split("_", 1)
    attn_part = parts[0]
    ffn_part  = parts[1] if len(parts) > 1 else "swiglu"
    # Parse window size from attn part (e.g. "swa128")
    window_size = None
    m = re.match(r"^(swa)(\d+)?$", attn_part)
    if m:
        attn_type   = "swa"
        window_size = int(m.group(2)) if m.group(2) else 128
    elif attn_part in ("full", "global"):
        attn_type = "full"
    elif attn_part in ("gqa",):
        attn_type = "gqa"
    elif attn_part in ("mla",):
        attn_type = "mla"
    elif attn_part in ("moe", "dense"):
        # Treat "moe" token without attn prefix as full+moe
        attn_type = "full"
        ffn_part  = "moe"
    else:
        raise ValueError(f"Unknown attention token in pattern: '{attn_part}'")
    if ffn_part in ("moe",):
        ffn_type = "moe"
    elif ffn_part in ("none", "skip"):
        ffn_type = "none"
    else:
        ffn_type = "swiglu"
    return LayerSpec(attn_type=attn_type, ffn_type=ffn_type, window_size=window_size)
def validate_layer_spec(
    specs: List["LayerSpec"],
    model_n_experts: int = 8,
    model_n_active: int = 2,
) -> List[str]:
    """
    Validate a list of LayerSpecs before building a model.
    Returns a list of warning/error strings. Empty list = clean.
    Does NOT raise — the caller decides whether to abort or just warn.
    """
    issues: List[str] = []
    if not specs:
        issues.append("ERROR: layer_specs is empty.")
        return issues
    has_global = any(s.attn_type in ("full", "gqa", "mla") for s in specs)
    if not has_global:
        issues.append(
            "WARNING: all layers use SWA. Models without at least one global "
            "attention layer struggle to develop long-range dependencies and "
            "in-context learning. Add at least 1 'full' layer (first or last)."
        )
    for i, s in enumerate(specs):
        if s.attn_type not in _VALID_ATTN:
            issues.append(f"ERROR layer {i}: attn_type='{s.attn_type}' not in {_VALID_ATTN}")
        if s.ffn_type not in _VALID_FFN:
            issues.append(f"ERROR layer {i}: ffn_type='{s.ffn_type}' not in {_VALID_FFN}")
        if s.attn_type == "swa" and s.window_size is None:
            issues.append(
                f"ERROR layer {i}: attn_type='swa' but window_size is None. "
                "Set window_size (e.g. 128)."
            )
        if s.attn_type == "swa" and s.window_size is not None and s.window_size < 4:
            issues.append(f"WARNING layer {i}: window_size={s.window_size} is very small.")
        if s.ffn_type == "moe":
            n_exp = s.n_experts or model_n_experts
            n_act = s.n_active  or model_n_active
            if n_act > n_exp:
                issues.append(
                    f"ERROR layer {i}: n_active={n_act} > n_experts={n_exp}. "
                    "Active experts cannot exceed total experts."
                )
    return issues
def build_block_from_spec(
    spec: "LayerSpec",
    d_model: int,
    n_heads: int,
    d_ff: int,
    rope_base: float,
    rope_max_len: int,
    # Model-level defaults (spec can override)
    default_dropout: float = 0.1,
    default_n_kv_heads: Optional[int] = None,
    default_kv_latent_dim: int = 128,
    default_rope_head_dim: int = 32,
    default_n_experts: int = 8,
    default_n_active: int = 2,
    default_n_shared: int = 2,
) -> "GPTBlockV2":
    """
    Construct one GPTBlockV2 from a LayerSpec, falling back to model-level
    defaults for any field the spec leaves as None.
    """
    dropout     = spec.dropout if spec.dropout is not None else default_dropout
    n_kv_heads  = spec.n_kv_heads or default_n_kv_heads
    kv_latent   = spec.kv_latent_dim or default_kv_latent_dim
    rope_hdim   = spec.rope_head_dim or default_rope_head_dim
    n_experts   = spec.n_experts or default_n_experts
    n_active    = spec.n_active  or default_n_active
    n_shared    = spec.n_shared  or default_n_shared
    use_mla = (spec.attn_type == "mla")
    use_moe = (spec.ffn_type  == "moe")
    window  = spec.window_size if spec.attn_type == "swa" else None
    return GPTBlockV2(
        d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout,
        use_mla=use_mla,
        kv_latent_dim=kv_latent, rope_head_dim=rope_hdim, q_latent_dim=None,
        rope_base=rope_base, rope_max_len=rope_max_len,
        n_kv_heads=n_kv_heads,
        window_size=window,
        use_moe=use_moe,
        n_experts=n_experts, n_active_experts=n_active, n_shared_experts=n_shared,
        d_expert=spec.d_expert,
    )
class HeterogeneousGPT(nn.Module):
    """
    Transformer LM where every layer can have a different attention and FFN type.
    Built from a list of LayerSpec objects — one per transformer block.
    This is the Phase-6 flagship architecture. Its forward pass is identical to
    GPTModelV2, but the blocks list is heterogeneous: each block was constructed
    from its own LayerSpec rather than sharing global flags.
    Supports:
      • Mixed attention types per layer (full / GQA / MLA / SWA)
      • Mixed FFN types per layer (SwiGLU / MoE)
      • Per-layer dropout override
      • Gradient checkpointing (global or per-layer via spec.grad_ckpt)
      • Multi-Token Prediction auxiliary heads (same as GPTModelV2)
      • KV-cache incremental generation
    """
    def __init__(
        self,
        vocab_size:      int,
        seq_len:         int,
        d_model:         int,
        n_heads:         int,
        d_ff:            int,
        layer_specs:     List["LayerSpec"],
        dropout:         float          = 0.1,
        tie_weights:     bool           = True,
        rope_base:       float          = 10000.0,
        rope_max_len:    int            = 4096,
        # Model-level defaults (each spec can override)
        n_kv_heads:      Optional[int]  = None,
        kv_latent_dim:   int            = 128,
        rope_head_dim:   int            = 32,
        n_experts:       int            = 8,
        n_active_experts: int           = 2,
        n_shared_experts: int           = 2,
        # MTP
        n_mtp_heads:     int            = 0,
        mtp_weight:      float          = 0.3,
        # Memory
        grad_checkpoint: bool           = False,
    ):
        super().__init__()
        self.vocab_size      = vocab_size
        self.seq_len         = seq_len
        self.d_model         = d_model
        self.n_mtp_heads     = n_mtp_heads
        self.mtp_weight      = mtp_weight
        self.grad_checkpoint = grad_checkpoint
        self.return_full_logits = False
        self.layer_specs     = layer_specs
        self.n_layers        = len(layer_specs)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.drop    = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            build_block_from_spec(
                spec, d_model=d_model, n_heads=n_heads, d_ff=d_ff,
                rope_base=rope_base, rope_max_len=rope_max_len,
                default_dropout=dropout,
                default_n_kv_heads=n_kv_heads,
                default_kv_latent_dim=kv_latent_dim,
                default_rope_head_dim=rope_head_dim,
                default_n_experts=n_experts,
                default_n_active=n_active_experts,
                default_n_shared=n_shared_experts,
            )
            for spec in layer_specs
        ])
        self.norm_f  = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        self.mtp_modules = nn.ModuleList([
            MTPModule(d_model, vocab_size, depth=k + 1)
            for k in range(n_mtp_heads)
        ]) if n_mtp_heads > 0 else nn.ModuleList()
    # ── Forward ───────────────────────────────────────────────────────────────
    def _run_blocks(self, idx: torch.Tensor, kv_caches=None):
        """Forward through embedding + heterogeneous block stack + norm."""
        from torch.utils.checkpoint import checkpoint as _ckpt
        B, T = idx.shape
        if T > self.seq_len:
            idx = idx[:, -self.seq_len:]
            T   = idx.shape[1]
        x = self.drop(self.tok_emb(idx))
        new_caches = []
        use_global_ckpt = self.grad_checkpoint and torch.is_grad_enabled()
        for i, blk in enumerate(self.blocks):
            cache_i   = kv_caches[i] if kv_caches is not None else None
            spec_i    = self.layer_specs[i]
            use_ckpt  = (use_global_ckpt or spec_i.grad_ckpt) and cache_i is None
            if use_ckpt:
                def _fn(x_, b=blk):
                    out, _ = b(x_, kv_cache=None)
                    return out
                x = _ckpt(_fn, x, use_reentrant=False)
                new_caches.append(None)
            else:
                x, cache_i = blk(x, kv_cache=cache_i)
                new_caches.append(cache_i)
        x = self.norm_f(x)
        return x, new_caches
    def forward(self, idx: torch.Tensor):
        hidden, _ = self._run_blocks(idx)
        if self.n_mtp_heads == 0 and not getattr(self, "return_full_logits", False):
            return self.lm_head(hidden[:, -1, :])
        main_logits = self.lm_head(hidden)
        aux_logits  = [mtp(hidden) for mtp in self.mtp_modules]
        return main_logits, aux_logits
    @torch.no_grad()
    def init_kv_cache(self, batch_size: int, device, dtype) -> list:
        """Initialise per-layer KV caches (None for SWA or MLA layers)."""
        caches = []
        for spec in self.layer_specs:
            if spec.attn_type in ("swa",):
                # SWA doesn't benefit from a persistent prefill cache in this impl
                caches.append(None)
            elif spec.attn_type == "mla":
                i = len(caches)
                caches.append(MLAKVCache(
                    c_kv=torch.zeros(batch_size, 0, self.blocks[i].attn.kv_latent_dim,
                                     device=device, dtype=dtype),
                    k_r=torch.zeros(batch_size, 0, self.blocks[i].attn.rope_head_dim,
                                    device=device, dtype=dtype),
                ))
            else:
                i = len(caches)
                n_kv = getattr(self.blocks[i].attn, "n_kv_heads",
                               self.blocks[i].attn.n_heads
                               if hasattr(self.blocks[i].attn, "n_heads") else 1)
                head_dim = getattr(self.blocks[i].attn, "head_dim",
                                   self.d_model // max(1, n_kv))
                caches.append(KVCache.empty(device, dtype, batch_size, n_kv, head_dim))
        return caches
    @torch.no_grad()
    def forward_incremental(self, idx_last: torch.Tensor, kv_caches: list):
        """Single-token decode step using KV caches."""
        hidden, new_caches = self._run_blocks(idx_last, kv_caches=kv_caches)
        logits = self.lm_head(hidden[:, -1, :])
        return logits, new_caches
    def arch_summary(self) -> str:
        """Return a compact ASCII summary of the layer-spec stack."""
        lines = ["Layer  Attention   FFN      Window"]
        lines.append("─────  ─────────  ───────  ──────")
        for i, s in enumerate(self.layer_specs):
            win = str(s.window_size) if s.attn_type == "swa" else "─"
            lines.append(f"  {i:3d}  {s.attn_type:<9s}  {s.ffn_type:<7s}  {win}")
        return "\n".join(lines)
# ── Preset architecture patterns ──────────────────────────────────────────────
def _repeat_pattern(unit: List["LayerSpec"], n_layers: int) -> List["LayerSpec"]:
    """Fill n_layers by cycling through unit."""
    result = []
    while len(result) < n_layers:
        result.extend(unit)
    return result[:n_layers]
def _make_preset_baseline(n: int) -> List["LayerSpec"]:
    """All full attention, all dense FFN. Identical to gpt2ish_v2 baseline."""
    return [LayerSpec(attn_type="full", ffn_type="swiglu")] * n
def _make_preset_swa_heavy(n: int, window: int = 128) -> List["LayerSpec"]:
    """
    First and last layers use global attention for quality anchoring.
    All middle layers use SWA. Best for 6 GB VRAM with longer sequences.
    """
    if n <= 2:
        return _make_preset_baseline(n)
    middle = [LayerSpec(attn_type="swa", ffn_type="swiglu", window_size=window)] * (n - 2)
    return [LayerSpec(attn_type="full")] + middle + [LayerSpec(attn_type="full")]
def _make_preset_jamba(n: int, window: int = 128) -> List["LayerSpec"]:
    """
    Jamba-style: 1 global for every 7 SWA, MoE every other block.
    Excellent loss-per-FLOP ratio. Inspired by Jamba (AI21 Labs, 2024).
    """
    unit = (
        [LayerSpec(attn_type="full",  ffn_type="moe")] +
        [LayerSpec(attn_type="swa",   ffn_type="swiglu", window_size=window)] * 3 +
        [LayerSpec(attn_type="swa",   ffn_type="moe",    window_size=window)] +
        [LayerSpec(attn_type="swa",   ffn_type="swiglu", window_size=window)] * 3
    )
    return _repeat_pattern(unit, n)
def _make_preset_mimo(n: int, window: int = 128) -> List["LayerSpec"]:
    """
    MiMo-style: first layer always global, then cycles of 4 SWA + 1 global.
    Inspired by MiMo-V2-Flash (Xiaomi, 2025).
    """
    specs: List[LayerSpec] = [LayerSpec(attn_type="full", ffn_type="swiglu")]
    unit = (
        [LayerSpec(attn_type="swa",  ffn_type="swiglu", window_size=window)] * 4 +
        [LayerSpec(attn_type="full", ffn_type="swiglu")]
    )
    specs.extend(_repeat_pattern(unit, n - 1))
    return specs[:n]
def _make_preset_mla_swa(n: int, window: int = 128) -> List["LayerSpec"]:
    """
    MLA + SWA on inner layers, full attention first and last.
    Best inference throughput: compressed KV + local window.
    """
    if n <= 2:
        return [LayerSpec(attn_type="mla")] * n
    inner = [LayerSpec(attn_type="mla",  ffn_type="swiglu",
                       window_size=window)] * (n - 2)  # type: ignore[call-arg]
    # Note: MLA + SWA combination: MLA handles KV compression; SWA the window.
    # In build_block_from_spec, use_mla=True takes priority over window_size.
    # So inner layers here use MLA without SWA mask (pure MLA).
    # Use attn_type="swa" + ffn_type="swiglu" for the window layers instead:
    inner = [LayerSpec(attn_type="swa", ffn_type="swiglu", window_size=window)] * (n - 2)
    return [LayerSpec(attn_type="mla")] + inner + [LayerSpec(attn_type="mla")]
def _make_preset_capacity(n: int) -> List["LayerSpec"]:
    """
    Maximum model capacity: global attention everywhere, MoE every 3 layers.
    Requires gradient checkpointing on 6 GB VRAM.
    """
    specs = []
    for i in range(n):
        ffn = "moe" if (i % 3 == 2) else "swiglu"
        specs.append(LayerSpec(attn_type="full", ffn_type=ffn))
    return specs
# Registry: name → factory function (takes n_layers, returns List[LayerSpec])
PRESET_SPECS: Dict[str, Any] = {
    "baseline":  _make_preset_baseline,
    "swa_heavy": _make_preset_swa_heavy,
    "jamba":     _make_preset_jamba,
    "mimo":      _make_preset_mimo,
    "mla_swa":   _make_preset_mla_swa,
    "capacity":  _make_preset_capacity,
}
_PRESET_DESCRIPTIONS = {
    "baseline":  "All full attention + SwiGLU. Same as gpt2ish. Reference point.",
    "swa_heavy": "Global first+last, SWA middle. Best VRAM efficiency for 3060.",
    "jamba":     "1 global : 7 SWA, MoE every 8th block. Best loss/FLOP ratio.",
    "mimo":      "Global first, then 4 SWA + 1 global repeating. MiMo-V2-inspired.",
    "mla_swa":   "MLA outer layers + SWA inner. Best inference throughput.",
    "capacity":  "Full attention everywhere, MoE every 3rd layer. Max quality.",
}
def estimate_vram_spec(
    layer_specs: List["LayerSpec"],
    n_params: int,
    batch_size: int,
    seq_len: int,
    d_model: int,
    precision: str = "bf16",
    use_grad_ckpt: bool = False,
    optimizer: str = "adamw",
) -> dict:
    """
    VRAM estimate that accounts for per-layer attention type.
    SWA layers cost O(T × W) rather than O(T²) for their attention activations.
    Returns a dict with:
      total_gb       — total estimated VRAM
      params_gb      — model parameters
      opt_gb         — optimizer states
      act_gb         — activations (accounting for SWA savings)
      attn_savings   — fraction saved vs all-full-attention model
    """
    bytes_pp = 2 if precision in ("bf16", "fp16") else 4
    opt_b    = 8 if optimizer == "adamw" else 4
    params_gb = (n_params * bytes_pp) / 1024 ** 3
    grad_gb   = params_gb
    opt_gb    = (n_params * opt_b)   / 1024 ** 3
    # Per-layer activation cost
    # Full attention: batch × T² × bytes  (roughly)
    # SWA: batch × T × W × bytes
    full_attn_bytes = batch_size * seq_len * seq_len * bytes_pp
    act_gb = 0.0
    n_full_equiv = 0
    for s in layer_specs:
        if use_grad_ckpt:
            layer_bytes = batch_size * seq_len * d_model * bytes_pp
        else:
            if s.attn_type == "swa" and s.window_size:
                layer_bytes = batch_size * seq_len * s.window_size * bytes_pp
            else:
                layer_bytes = full_attn_bytes
            layer_bytes += batch_size * seq_len * d_model * bytes_pp  # residual
        act_gb += layer_bytes / 1024 ** 3
        n_full_equiv += 1
    total_gb = (params_gb + grad_gb + opt_gb + act_gb) * 1.15  # 15% fragmentation overhead
    # Compute savings vs all-full-attention
    full_act_gb = sum(
        (full_attn_bytes + batch_size * seq_len * d_model * bytes_pp) / 1024 ** 3
        for _ in layer_specs
    ) * 1.15
    full_total = (params_gb + grad_gb + opt_gb + full_act_gb)
    savings = max(0.0, 1.0 - total_gb / max(full_total, 1e-6))
    return {
        "total_gb":     round(total_gb, 2),
        "params_gb":    round(params_gb, 2),
        "opt_gb":       round(opt_gb, 2),
        "act_gb":       round(act_gb, 2),
        "attn_savings": round(savings * 100, 1),
    }
def spec_to_dict_list(specs: List["LayerSpec"]) -> List[dict]:
    """Serialise a list of LayerSpecs to a JSON-safe list of dicts."""
    out = []
    for s in specs:
        d = {
            "attn_type": s.attn_type,
            "ffn_type":  s.ffn_type,
        }
        if s.window_size  is not None: d["window_size"]   = s.window_size
        if s.n_kv_heads   is not None: d["n_kv_heads"]    = s.n_kv_heads
        if s.kv_latent_dim is not None: d["kv_latent_dim"] = s.kv_latent_dim
        if s.rope_head_dim is not None: d["rope_head_dim"] = s.rope_head_dim
        if s.n_experts    is not None: d["n_experts"]     = s.n_experts
        if s.n_active     is not None: d["n_active"]      = s.n_active
        if s.n_shared     is not None: d["n_shared"]      = s.n_shared
        if s.d_expert     is not None: d["d_expert"]      = s.d_expert
        if s.dropout      is not None: d["dropout"]       = s.dropout
        if s.grad_ckpt:                d["grad_ckpt"]     = s.grad_ckpt
        out.append(d)
    return out
# ─────────────────────────────────────────────────────────────────────────────
def create_model(cfg: dict) -> nn.Module:
    """
    Instantiate a model from a config dict.
    Architectures (all accessible via aliases in _ARCH_ALIASES):
      tiny_transformer  — causal transformer, learned pos emb
      tiny_mlp          — MLP baseline
      gpt2ish           — Phase-3 GPT (RoPE, GQA, SwiGLU, KV-cache)
      gpt2ish_v2        — Phase-4/5 GPT (above + optional MLA, MoE, MTP)
      custom            — Phase-6 per-layer spec model (HeterogeneousGPT)
                          Requires 'layer_specs' key in cfg (list-of-dicts or
                          pattern string). n_layers is inferred from spec length
                          if not explicitly provided.
    Required keys: arch, vocab_size, seq_len, d_model, d_ff, n_heads
    Optional: n_layers (inferred from layer_specs for 'custom' arch)
    """
    raw_arch = cfg.get("arch", "tiny_transformer")
    arch = _ARCH_ALIASES.get(raw_arch, raw_arch)
    vocab_size  = int(cfg["vocab_size"])
    seq_len     = int(cfg["seq_len"])
    d_model     = int(cfg["d_model"])
    d_ff        = int(cfg["d_ff"])
    n_heads     = int(cfg["n_heads"])
    dropout     = float(cfg.get("dropout", 0.1))
    tie_weights = bool(cfg.get("tie_weights", False))
    rope_base   = float(cfg.get("rope_base", 10000.0))
    rope_max    = int(cfg.get("rope_max_len", max(4096, seq_len)))
    if arch == "tiny_transformer":
        n_layers = int(cfg["n_layers"])
        return TinyTransformer(
            vocab_size=vocab_size, seq_len=seq_len, d_model=d_model,
            d_ff=d_ff, n_heads=n_heads, n_layers=n_layers,
            dropout=dropout, tie_weights=tie_weights,
            head_bias=bool(cfg.get("head_bias", True)),
        )
    if arch == "tiny_mlp":
        return TinyMLP(
            vocab_size=vocab_size, seq_len=seq_len, d_model=d_model,
            d_ff=d_ff, dropout=dropout, tie_weights=tie_weights,
        )
    if arch == "gpt2ish":
        n_layers = int(cfg["n_layers"])
        return GPTModel(
            vocab_size=vocab_size, seq_len=seq_len, d_model=d_model,
            n_layers=n_layers, n_heads=n_heads, d_ff=d_ff,
            dropout=dropout, tie_weights=tie_weights,
            n_kv_heads=cfg.get("n_kv_heads", None),
            rope_base=rope_base, rope_max_len=rope_max,
            latent_kv_dim=cfg.get("latent_kv_dim", None),
        )
    if arch == "gpt2ish_v2":
        n_layers = int(cfg["n_layers"])
        return GPTModelV2(
            vocab_size=vocab_size, seq_len=seq_len, d_model=d_model,
            n_layers=n_layers, n_heads=n_heads, d_ff=d_ff,
            dropout=dropout, tie_weights=tie_weights,
            rope_base=rope_base, rope_max_len=rope_max,
            n_kv_heads=cfg.get("n_kv_heads", None),
            use_mla=bool(cfg.get("use_mla", False)),
            kv_latent_dim=int(cfg.get("kv_latent_dim", max(32, d_model // 4))),
            rope_head_dim=int(cfg.get("rope_head_dim", 32)),
            q_latent_dim=cfg.get("q_latent_dim", None),
            use_moe=bool(cfg.get("use_moe", False)),
            n_experts=int(cfg.get("n_experts", 8)),
            n_active_experts=int(cfg.get("n_active_experts", 2)),
            n_shared_experts=int(cfg.get("n_shared_experts", 2)),
            d_expert=cfg.get("d_expert", None),
            n_mtp_heads=int(cfg.get("n_mtp_heads", 0)),
            mtp_weight=float(cfg.get("mtp_weight", 0.3)),
            grad_checkpoint=bool(cfg.get("grad_checkpoint", False)),
        )
    if arch == "custom":
        # Parse the layer spec
        raw_spec = cfg.get("layer_specs") or cfg.get("layer_pattern")
        if raw_spec is None:
            raise ValueError(
                "arch='custom' requires 'layer_specs' (list-of-dicts) or "
                "'layer_pattern' (pattern string) in the config."
            )
        n_layers_hint = cfg.get("n_layers")   # optional hint; validated inside parse
        specs = parse_layer_spec(raw_spec, n_layers=n_layers_hint)
        # Validate before building
        issues = validate_layer_spec(
            specs,
            model_n_experts=int(cfg.get("n_experts", 8)),
            model_n_active=int(cfg.get("n_active_experts", 2)),
        )
        for issue in issues:
            print(f"[arch] {issue}")
        if any(i.startswith("ERROR") for i in issues):
            raise ValueError("Layer spec has errors — see above.")
        return HeterogeneousGPT(
            vocab_size=vocab_size, seq_len=seq_len,
            d_model=d_model, n_heads=n_heads, d_ff=d_ff,
            layer_specs=specs,
            dropout=dropout, tie_weights=tie_weights,
            rope_base=rope_base, rope_max_len=rope_max,
            n_kv_heads=cfg.get("n_kv_heads", None),
            kv_latent_dim=int(cfg.get("kv_latent_dim", max(32, d_model // 4))),
            rope_head_dim=int(cfg.get("rope_head_dim", 32)),
            n_experts=int(cfg.get("n_experts", 8)),
            n_active_experts=int(cfg.get("n_active_experts", 2)),
            n_shared_experts=int(cfg.get("n_shared_experts", 2)),
            n_mtp_heads=int(cfg.get("n_mtp_heads", 0)),
            mtp_weight=float(cfg.get("mtp_weight", 0.3)),
            grad_checkpoint=bool(cfg.get("grad_checkpoint", False)),
        )
    raise ValueError(
        f"Unknown arch: '{arch}'. "
        f"Valid choices: tiny_transformer, tiny_mlp, gpt2ish, gpt2ish_v2, custom "
        f"(aliases: transformer, mlp, gpt, gptv2, deepseek, mla, moe, hetero, spec)."
    )
# ─────────────────────────────────────────────────────────────────────────────
# 7. Checkpoint IO
# ─────────────────────────────────────────────────────────────────────────────
def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    *,
    cfg: dict,
    stoi: Dict[str, int],
    itos: List[str],
    step: int,
    epoch: int,
    extra: Optional[dict] = None,
    model_state: Optional[Dict[str, torch.Tensor]] = None,
) -> None:
    """
    Atomically save a training checkpoint.
    Writes to a .tmp file first, then renames — so a crash mid-write
    never corrupts the previous checkpoint.
    """
    obj: Dict[str, Any] = {
        "model_state": model_state if model_state is not None else model.state_dict(),
        "optim_state": optimizer.state_dict() if optimizer is not None else None,
        "cfg":         cfg,
        "stoi":        stoi,
        "itos":        itos,
        "step":        step,
        "epoch":       epoch,
    }
    if extra:
        obj.update(extra)
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    try:
        os.replace(tmp, path)
    except Exception:
        # best-effort fallback (e.g. cross-device rename on some OSes)
        try:
            if os.path.exists(path):
                os.remove(path)
            os.rename(tmp, path)
        except Exception:
            pass
def load_checkpoint(path: str, map_location: str = "cpu") -> dict:
    """
    Load a checkpoint from disk.  Raises RuntimeError with a clear message on failure.
    Uses weights_only=False deliberately (checkpoints contain optimizer state, dicts, etc.)
    — only load checkpoints from trusted sources.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except Exception as e:
        raise RuntimeError(f"Failed to load checkpoint '{path}': {type(e).__name__}: {e}") from e
def infer_head_bias(cfg: dict, state: dict) -> bool:
    """Detect whether the saved model has a head bias tensor."""
    return any(k.endswith("head.bias") for k in state.keys())
def infer_tie_weights(cfg: dict) -> bool:
    return bool(cfg.get("tie_weights", False))
def build_model_from_ckpt(
    ckpt: dict, device: str
) -> Tuple[nn.Module, Dict[str, int], List[str], dict]:
    """
    Reconstruct a model from a checkpoint dict, move it to device, and return
    (model, stoi, itos, cfg).
    """
    cfg   = dict(ckpt.get("cfg", {}))
    stoi  = ckpt["stoi"]
    itos  = ckpt["itos"]
    state = ckpt.get("model_state", {})
    # Ensure vocab_size is in cfg
    cfg["vocab_size"] = int(cfg.get("vocab_size") or len(itos))
    model = create_model(cfg).to(device)
    # Try strict load; fall back only for head.bias mismatch (legacy checkpoint compat)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as e:
        msg = str(e)
        if "head.bias" in msg:
            print("[warn] checkpoint head.bias mismatch; loading strict=False for compatibility.")
            model.load_state_dict(state, strict=False)
        else:
            raise
    return model, stoi, itos, cfg
# ─────────────────────────────────────────────────────────────────────────────
# 8. DataLoaders
# ─────────────────────────────────────────────────────────────────────────────
def _loader_cfg_from_train_cfg(cfg: dict, device: str) -> dict:
    """Choose DataLoader settings with throughput-oriented defaults."""
    speed_mode = bool(cfg.get("speed_mode", False))
    if device != "cuda":
        nw_default = 0
    elif _IS_WINDOWS:
        # This script is guarded by __main__, so a small worker count is safe.
        nw_default = 2 if speed_mode else 1
    else:
        nw_default = min(6 if speed_mode else 4, os.cpu_count() or 1)
    nw = int(cfg.get("num_workers", nw_default))
    nw = max(0, nw)
    pin = bool(cfg.get("pin_memory", device == "cuda")) and device == "cuda"
    prefetch = int(cfg.get("prefetch_factor", 4 if speed_mode else 2))
    persistent = bool(cfg.get("persistent_workers", nw > 0)) and nw > 0
    return {
        "num_workers": nw,
        "pin_memory": pin,
        "prefetch_factor": prefetch,
        "persistent_workers": persistent,
    }

def _make_train_pbar(total: int):
    """Windows-friendly progress bar that avoids line-wrapping spam."""
    return tqdm(
        total=total,
        dynamic_ncols=False,
        ncols=100,
        ascii=_IS_WINDOWS,
        leave=True,
        mininterval=0.5,
        smoothing=0.05,
    )

def make_loader(
    ds: torch.utils.data.Dataset,
    batch_size: int,
    device: str,
    shuffle: bool,
    num_workers: Optional[int] = None,
    pin_memory: Optional[bool] = None,
    prefetch_factor: Optional[int] = None,
    persistent_workers: Optional[bool] = None,
    drop_last: bool = False,
) -> torch.utils.data.DataLoader:
    """
    Build a DataLoader with throughput-oriented defaults.
    Windows is supported because this script is protected by __main__.
    """
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    if num_workers is None:
        if device != "cuda":
            nw = 0
        elif _IS_WINDOWS:
            nw = 1
        else:
            nw = min(4, os.cpu_count() or 1)
    else:
        nw = max(0, int(num_workers))
    pin = (device == "cuda") if pin_memory is None else bool(pin_memory and device == "cuda")
    pf = None if nw <= 0 else int(prefetch_factor or 2)
    persistent = bool(persistent_workers) if persistent_workers is not None else (nw > 0)
    return torch.utils.data.DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=nw,
        pin_memory=pin,
        prefetch_factor=pf,
        persistent_workers=(persistent and nw > 0),
        drop_last=bool(drop_last),
    )
# ─────────────────────────────────────────────────────────────────────────────
# 10. Optimizers  (Muon + HybridOptimizer + make_optimizer)
# ─────────────────────────────────────────────────────────────────────────────
def _newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """
    Approximate orthogonalisation via 5-step Newton-Schulz iteration.
    Operates in fp32 for numerical stability.
    Maps G → a matrix with approximately orthonormal rows/cols,
    implementing an approximate spectral-norm steepest descent step.
    """
    assert G.ndim >= 2, "Newton-Schulz requires at least a 2-D matrix."
    orig_dtype = G.dtype
    X = G.float()
    norm = X.norm() + eps
    X = X / norm
    # Ensure rows < cols for the iteration (transpose if needed)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    # Quintic coefficients from Kosson et al. (2024 NanoGPT speedrun)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    if transposed:
        X = X.T
    return (X * norm).to(orig_dtype)
class Muon(torch.optim.Optimizer):
    """
    Muon — Momentum + Newton-Schulz orthogonalisation.
    As described in the 2024 NanoGPT speedrun (Keller Jordan et al.).
    Achieves ~2× better loss-per-step than AdamW on transformer weight
    matrices by computing an approximately steepest-descent update in the
    spectral norm (Frobenius ≈ spectral for tall/wide matrices).
    Usage rules (same as the reference implementation):
      • Use ONLY for 2-D weight matrices (linear layers, attention projections).
      • Use AdamW for embeddings, LM head, biases, RMSNorm/LayerNorm gains,
        and any 1-D tensors.
      • Do NOT use for MoE router weights (routing stability requires AdamW).
    Args:
        params     : iterable of 2-D parameter tensors
        lr         : outer learning rate (default 0.02 — much higher than AdamW)
        momentum   : SGD momentum coefficient (default 0.95)
        ns_steps   : Newton-Schulz iteration count (5 is sufficient in practice)
        nesterov   : use Nesterov momentum (True by default — slightly better)
    """
    def __init__(
        self,
        params,
        lr:        float = 0.02,
        momentum:  float = 0.95,
        ns_steps:  int   = 5,
        nesterov:  bool  = True,
    ):
        defaults = dict(lr=lr, momentum=momentum, ns_steps=ns_steps, nesterov=nesterov)
        super().__init__(params, defaults)
    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr       = group["lr"]
            mu       = group["momentum"]
            steps    = group["ns_steps"]
            nesterov = group["nesterov"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim < 2:
                    # Fallback: plain SGD with momentum for 1-D tensors
                    state = self.state[p]
                    if "buf" not in state:
                        state["buf"] = g.clone()
                    else:
                        state["buf"].mul_(mu).add_(g)
                    p.data.add_(state["buf"], alpha=-lr)
                    continue
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = g.clone()
                else:
                    state["buf"].mul_(mu).add_(g)
                buf = state["buf"]
                update = buf if not nesterov else g + mu * buf
                update = _newton_schulz5(update, steps=steps)
                # Scale so ‖update‖_F = ‖g‖_F (preserve gradient scale)
                scale = g.norm() / (update.norm() + 1e-8)
                p.data.add_(update * scale, alpha=-lr)
        return loss
def _split_param_groups(model: nn.Module, base_lr: float, weight_decay: float = 0.01):
    """
    Partition model parameters into groups for the hybrid optimiser.
    Returns (muon_params, adamw_params_wd, adamw_params_no_wd)
    Muon group  : 2-D weight matrices in attention/MLP layers (not embeddings,
                  not MoE routers, not LM head).
    AdamW + WD  : all other 2-D weights that are excluded from Muon.
    AdamW no-WD : embeddings, LM head, biases, norms, 1-D scalars.
    """
    muon_params     = []
    adamw_wd_params = []
    adamw_nd_params = []
    emb_and_head_ids = set()
    for name, p in model.named_parameters():
        emb_and_head_ids.add(id(p)) if any(
            k in name for k in ("tok_emb", "lm_head", "tok.", "head.")
        ) else None
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_2d = p.ndim == 2
        is_router = "router" in name
        is_special = id(p) in emb_and_head_ids
        is_norm    = any(k in name for k in ("norm", "ln", "layernorm"))
        is_bias    = name.endswith(".bias")
        is_embed   = any(k in name for k in ("tok_emb", "pos_emb", "pos.", "tok."))
        if is_norm or is_bias or is_embed or p.ndim == 1:
            adamw_nd_params.append(p)
        elif is_2d and not is_router and not is_special:
            muon_params.append(p)
        else:
            adamw_wd_params.append(p)
    return muon_params, adamw_wd_params, adamw_nd_params
def make_optimizer(
    model:        nn.Module,
    optimizer_type: str   = "adamw",
    lr:           float   = 3e-4,
    weight_decay: float   = 0.01,
    muon_lr:      float   = 0.02,
    muon_momentum:float   = 0.95,
) -> torch.optim.Optimizer:
    """
    Build the right optimizer for the model.
    optimizer_type:
      "adamw"  — standard AdamW (safe, works everywhere)
      "muon"   — hybrid: Muon for weight matrices, AdamW for the rest.
                 Achieves ~2× better loss-per-step on transformer models.
      "fused"  — AdamW with fused=True (PyTorch 2.x CUDA only, ~10% faster)
    """
    otype = (optimizer_type or "adamw").lower()
    if otype == "muon":
        muon_p, wd_p, nd_p = _split_param_groups(model, lr, weight_decay)
        opts = []
        if muon_p:
            opts.append(Muon(muon_p, lr=muon_lr, momentum=muon_momentum))
        if wd_p:
            opts.append(torch.optim.AdamW(wd_p, lr=lr, weight_decay=weight_decay))
        if nd_p:
            opts.append(torch.optim.AdamW(nd_p, lr=lr, weight_decay=0.0))
        if not opts:
            # Fallback: nothing was split, use plain AdamW
            return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        if len(opts) == 1:
            return opts[0]
        # Wrap multiple optimizers into a single step-able object
        return MultiOptimizer(opts)
    if otype == "fused":
        try:
            return torch.optim.AdamW(
                model.parameters(), lr=lr, weight_decay=weight_decay,
                fused=True,
            )
        except (TypeError, RuntimeError):
            print("[warn] fused AdamW not available; falling back to standard AdamW.")
    # Default: AdamW
    return torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay,
    )
class MultiOptimizer:
    """
    Thin wrapper that treats multiple optimizers as one, with a unified
    step/zero_grad/state_dict/load_state_dict interface — so the training
    loop doesn't need to know about the split.
    """
    def __init__(self, optimizers: list):
        self._opts = optimizers
    def zero_grad(self, set_to_none: bool = True) -> None:
        for o in self._opts:
            o.zero_grad(set_to_none=set_to_none)
    def step(self, closure=None):
        loss = None
        for o in self._opts:
            loss = o.step(closure)
        return loss
    @property
    def param_groups(self):
        return self._opts[0].param_groups
    def state_dict(self) -> dict:
        return {"multi_opts": [o.state_dict() for o in self._opts]}
    def load_state_dict(self, state: dict) -> None:
        for o, sd in zip(self._opts, state.get("multi_opts", [])):
            try:
                o.load_state_dict(sd)
            except Exception as e:
                print(f"[warn] couldn't restore optimizer state: {e}")
# ─────────────────────────────────────────────────────────────────────────────
# 11. Training helpers
# ─────────────────────────────────────────────────────────────────────────────
def enable_tf32_if_cuda(device: str) -> None:
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

def maybe_compile_model(model: nn.Module, device: str, enabled: bool = False) -> Tuple[nn.Module, bool]:
    """Best-effort torch.compile wrapper with safe eager fallback."""
    if not enabled:
        return model, False
    if device != "cuda":
        print("[compile] skipped: torch.compile is only enabled for CUDA in this script.")
        return model, False
    if not hasattr(torch, "compile"):
        print("[compile] skipped: this PyTorch build does not provide torch.compile.")
        return model, False
    try:
        compiled = torch.compile(model)
        print("[compile] enabled")
        return compiled, True
    except Exception as e:
        print(f"[compile] unavailable; falling back to eager mode ({type(e).__name__}: {e})")
        return model, False

class ModelEMA:
    """CPU-stored exponential moving average of model weights."""
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        raw = model._orig_mod if hasattr(model, "_orig_mod") else model
        self.shadow = {k: v.detach().cpu().clone() for k, v in raw.state_dict().items()}

    def update(self, model: nn.Module) -> None:
        raw = model._orig_mod if hasattr(model, "_orig_mod") else model
        with torch.no_grad():
            for k, v in raw.state_dict().items():
                if k not in self.shadow:
                    self.shadow[k] = v.detach().cpu().clone()
                else:
                    self.shadow[k].mul_(self.decay).add_(v.detach().cpu(), alpha=(1.0 - self.decay))

    def state_dict(self) -> dict:
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, state: dict) -> None:
        self.decay = float(state.get("decay", self.decay))
        sh = state.get("shadow", {})
        if isinstance(sh, dict) and sh:
            self.shadow = sh


def _set_optimizer_lr(optimizer, lr: float) -> None:
    """Force LR onto all underlying optimizer param groups."""
    lr = float(lr)
    if isinstance(optimizer, MultiOptimizer):
        opts = optimizer._opts
    else:
        opts = [optimizer]
    for opt in opts:
        for pg in opt.param_groups:
            pg["lr"] = lr
            pg["initial_lr"] = lr

def _derive_autosave_path(path: str) -> str:
    path = str(path)
    if path.endswith('.autosave.pt'):
        return path
    if path.endswith('.pt'):
        return path[:-3] + '.autosave.pt'
    return path + '.autosave.pt'

def _state_dict_is_finite(state: Dict[str, Any]) -> bool:
    for v in state.values():
        if isinstance(v, torch.Tensor):
            if not torch.isfinite(v).all():
                return False
        elif isinstance(v, dict):
            if not _state_dict_is_finite(v):
                return False
        elif isinstance(v, (list, tuple)):
            for item in v:
                if isinstance(item, torch.Tensor) and not torch.isfinite(item).all():
                    return False
                if isinstance(item, dict) and not _state_dict_is_finite(item):
                    return False
    return True

def _model_state_is_finite(model: nn.Module) -> bool:
    raw = model._orig_mod if hasattr(model, '_orig_mod') else model
    return _state_dict_is_finite(raw.state_dict())

def _optimizer_state_is_finite(optimizer) -> bool:
    try:
        return _state_dict_is_finite(optimizer.state_dict())
    except Exception:
        return True


def _raw_model(model: nn.Module) -> nn.Module:
    return model._orig_mod if hasattr(model, "_orig_mod") else model


def _ema_model_state_on_cpu(ema: Optional[ModelEMA]) -> Optional[Dict[str, torch.Tensor]]:
    if ema is None:
        return None
    return {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}


@contextmanager
def use_ema_weights(model: nn.Module, ema: Optional[ModelEMA]):
    raw = _raw_model(model)
    if ema is None:
        yield raw
        return
    backup = {k: v.detach().cpu().clone() for k, v in raw.state_dict().items()}
    raw.load_state_dict(ema.shadow, strict=False)
    try:
        yield raw
    finally:
        raw.load_state_dict(backup, strict=False)

def _compute_loss(
    model:          nn.Module,
    xb:             torch.Tensor,
    yb:             torch.Tensor,
    teacher_model:  Optional[nn.Module] = None,
    distil_temp:    float               = 4.0,
    distil_alpha:   float               = 0.5,
    mtp_weight:     float               = 0.3,
    full_seq:       bool                = False,
) -> torch.Tensor:
    """
    Compute training loss with optional MTP and/or distillation.
    full_seq=True  → yb is (B, T); compute cross-entropy over the full sequence.
    full_seq=False → yb is (B,);   standard next-token CE on the last position.
    MTP: if model returns (main_logits, [aux_logits…]), sum the auxiliary
         losses weighted by mtp_weight^depth.
    Distillation: if teacher_model is not None, blend hard CE loss with KL
         divergence against the teacher's soft distribution (temperature-scaled).
    """
    out = model(xb)
    # ── Unpack MTP output ─────────────────────────────────────────────────────
    aux_logits_list = []
    if isinstance(out, (tuple, list)):
        main_logits, aux_logits_list = out[0], list(out[1])
    else:
        main_logits = out
    # ── Main loss ─────────────────────────────────────────────────────────────
    if full_seq and main_logits.dim() == 3:
        # (B, T, V) → (B*T, V)  and  (B, T) → (B*T,)
        B, T, V = main_logits.shape
        hard_loss = F.cross_entropy(main_logits.reshape(B * T, V), yb.reshape(B * T))
    else:
        if main_logits.dim() == 3:
            main_logits = main_logits[:, -1, :]   # last position
        hard_loss = F.cross_entropy(main_logits, yb)
    # ── Distillation loss ─────────────────────────────────────────────────────
    if teacher_model is not None:
        with torch.no_grad():
            teacher_out = teacher_model(xb)
            if isinstance(teacher_out, (tuple, list)):
                teacher_logits = teacher_out[0]
            else:
                teacher_logits = teacher_out
            if teacher_logits.dim() == 3:
                teacher_logits = teacher_logits[:, -1, :]
        t = max(1e-3, float(distil_temp))
        student_lp  = F.log_softmax(main_logits / t, dim=-1)
        teacher_p   = F.softmax(teacher_logits / t, dim=-1)
        kl_loss     = F.kl_div(student_lp, teacher_p, reduction="batchmean") * (t ** 2)
        main_loss   = (1.0 - distil_alpha) * hard_loss + distil_alpha * kl_loss
    else:
        main_loss = hard_loss
    # ── MTP auxiliary losses ──────────────────────────────────────────────────
    total_loss = main_loss
    if aux_logits_list and full_seq and yb.dim() == 2:
        B, T = yb.shape
        for depth, aux_logits in enumerate(aux_logits_list, start=1):
            # Predict yb shifted by `depth` — truncate both ends so shapes match
            if T > depth:
                pred  = aux_logits[:, :T - depth, :].reshape(-1, aux_logits.shape[-1])
                tgt_d = yb[:, depth:].reshape(-1)
                w     = mtp_weight ** depth
                total_loss = total_loss + w * F.cross_entropy(pred, tgt_d)
    return total_loss
def train_one_epoch(
    model:           nn.Module,
    dl:              torch.utils.data.DataLoader,
    optimizer,
    scaler,
    device:          str,
    log_every:       int,
    global_step:     int,
    autosave_every:  int                  = 0,
    autosave_fn                           = None,
    max_grad_norm:   float                = 1.0,
    scheduler                             = None,
    # Phase-4 additions
    accum_steps:     int                  = 1,
    teacher_model:   Optional[nn.Module]  = None,
    distil_temp:     float                = 4.0,
    distil_alpha:    float                = 0.5,
    mtp_weight:      float                = 0.3,
    full_seq:        bool                 = False,
    precision:       str                  = "fp16",
    nonfinite_patience: int               = 1,
    ema=None,
) -> Tuple[float, float, int, bool]:
    """
    Run one training epoch.
    Phase-4 additions vs Phase-3:
      accum_steps   — gradient accumulation (effective_batch = batch × accum_steps)
      teacher_model — knowledge distillation from a larger/better model
      distil_temp   — distillation temperature (soft-label sharpness)
      distil_alpha  — blend weight:  loss = (1-α)*CE + α*KL
      mtp_weight    — MTP auxiliary head loss weight (0.3 recommended)
      full_seq      — whether DataLoader returns full-sequence y (for MTP)
      precision     — "bf16" | "fp16" | "fp32"  (bf16 skips the scaler)
    """
    model.train()
    if teacher_model is not None:
        teacher_model.eval()
    use_bf16  = (precision == "bf16" and device == "cuda")
    use_fp16  = (precision == "fp16" and device == "cuda")
    use_scaler = use_fp16   # bf16 is stable; no scaler needed
    accum     = max(1, int(accum_steps))
    t0       = now()
    running  = 0.0
    seen     = 0
    n_skipped = 0
    nonfinite_count = 0
    stopped_early = False
    steps    = len(dl)
    pbar = _make_train_pbar(steps)
    optimizer.zero_grad(set_to_none=True)
    for step_i, (xb, yb) in enumerate(dl, start=1):
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        # ── OOM recovery: catch CUDA OOM, clear cache, skip this step ─────────
        try:
            # Scale loss by 1/accum so gradients accumulate correctly
            with autocast_ctx(device, precision):
                loss = _compute_loss(
                    model, xb, yb,
                    teacher_model=teacher_model,
                    distil_temp=distil_temp,
                    distil_alpha=distil_alpha,
                    mtp_weight=mtp_weight,
                    full_seq=full_seq,
                ) / accum
            loss_detached = loss.detach()
            if not torch.isfinite(loss_detached):
                nonfinite_count += 1
                optimizer.zero_grad(set_to_none=True)
                print(f"\n[nonfinite] step {step_i}: non-finite loss detected ({float(loss_detached):.4g}).")
                if nonfinite_count >= max(1, int(nonfinite_patience)):
                    print("[nonfinite] stopping this epoch before optimizer corruption.")
                    stopped_early = True
                    break
                pbar.update(1)
                continue
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            optimizer.zero_grad(set_to_none=True)
            print(f"\n[OOM] step {step_i}: CUDA out of memory — step skipped. "
                  f"Consider: smaller batch, accum_steps↑, grad_checkpoint=True.")
            pbar.update(1)
            continue
        # Optimizer step only every `accum` micro-batches
        if step_i % accum == 0 or step_i == steps:
            global_step += 1
            if max_grad_norm > 0:
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            bad_grad = False
            for p in model.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    bad_grad = True
                    break
            if bad_grad:
                optimizer.zero_grad(set_to_none=True)
                print(f"\n[nonfinite] step {step_i}: non-finite gradient detected.")
                stopped_early = True
                break
            if use_scaler:
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < scale_before:
                    n_skipped += 1
                    if n_skipped % 10 == 0 or n_skipped == 1:
                        print(f"\n[amp] {n_skipped} steps skipped (overflow). "
                              f"Scale={scaler.get_scale():.0f}")
                        pbar.refresh()
            else:
                optimizer.step()
            if ema is not None:
                ema.update(model)
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()
            if autosave_every and autosave_fn and (global_step % int(autosave_every) == 0):
                try:
                    autosave_fn(global_step)
                    pbar.refresh()
                except Exception as e:
                    print(f"\n[autosave failed] {e}")
                    pbar.refresh()
        running += float(loss.detach().item()) * accum * xb.size(0)
        seen    += xb.size(0)
        if (step_i % max(1, log_every)) == 0 or step_i == steps:
            avg    = running / max(1, seen)
            lr_now = optimizer.param_groups[0]["lr"]
            elapsed = max(1e-9, now() - t0)
            steps_sec = step_i / elapsed
            samples_sec = seen / elapsed
            postfix = f"loss={avg:.4f} lr={lr_now:.1e} gs={global_step} it/s={steps_sec:.2f} samp/s={samples_sec:.1f}"
            if precision != "fp16":
                postfix += f" {precision}"
            pbar.set_postfix_str(postfix)
        pbar.update(1)
    pbar.close()
    return running / max(1, seen), now() - t0, global_step, stopped_early
# ─────────────────────────────────────────────────────────────────────────────
# 12. train_fresh / train_resume
# ─────────────────────────────────────────────────────────────────────────────
def _wsd_schedule(step: int, warmup: int, stable_end: int, total: int) -> float:
    """
    Warmup-Stable-Decay (WSD) learning-rate schedule.
    Phase 1 — Warmup  : steps [0, warmup)          — LR rises 0 → 1
    Phase 2 — Stable  : steps [warmup, stable_end) — LR = 1 (constant)
    Phase 3 — Decay   : steps [stable_end, total]  — cosine decay to 0.1
    Benefit over pure cosine: training runs can be EXTENDED by lengthening the
    stable phase without any schedule changes (no need to retrain from scratch).
    """
    if step < warmup:
        return step / max(1, warmup)
    if step < stable_end:
        return 1.0
    progress = (step - stable_end) / max(1, total - stable_end)
    return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))
def _curriculum_sort(pairs, idxs: List[int], stoi: Dict[str, int], n_warmup_epochs: int, epoch: int) -> List[int]:
    """
    Curriculum learning: during warmup epochs, sort examples by difficulty
    (fraction of UNK tokens in context — lower = easier).
    After warmup epochs, return idxs in original order (random shuffle takes over).
    """
    if epoch > n_warmup_epochs:
        return idxs
    unk_id = stoi.get(UNK, 1)
    def difficulty(i: int) -> float:
        ctx, _ = pairs[i]
        toks = tok_ctx(ctx)
        if not toks:
            return 0.0
        return sum(1 for t in toks if stoi.get(t, unk_id) == unk_id) / len(toks)
    return sorted(idxs, key=difficulty)
def train_fresh(cfg: dict) -> None:
    """
    Train a brand-new model from scratch.
    Phase-4 additions vs Phase-3:
      • BPE tokenizer support  (tokenizer_type="bpe")
      • Muon / fused optimizer  (optimizer_type="muon"|"fused"|"adamw")
      • WSD learning-rate schedule  (replaces pure cosine)
      • Curriculum learning during first N warmup epochs
      • Gradient accumulation  (accum_steps > 1)
      • bf16 / fp16 auto-detection  (precision auto-selected)
      • torch.compile  (use_compile=True, PyTorch ≥ 2.0)
      • Knowledge distillation  (teacher_ckpt path in cfg)
      • Multi-Token Prediction loss  (via n_mtp_heads in arch config)
    """
    device = cfg["device"]
    seed_everything(cfg.get("seed", 1337))
    enable_tf32_if_cuda(device)
    # ── Precision ─────────────────────────────────────────────────────────────
    precision = pick_precision(device, force=cfg.get("precision"))
    use_scaler = (precision == "fp16")
    scaler = amp_grad_scaler(use_scaler, init_scale=1024.0)
    print(f"[info] precision={precision}  scaler={use_scaler}")
    # ── Tokenizer ─────────────────────────────────────────────────────────────
    pairs = load_pairs(cfg["dataset_pkl"])
    bpe, bpe_stoi, bpe_itos = build_tokenizer(cfg, pairs, cache_dir="cache")
    if bpe is not None:
        stoi, itos = bpe_stoi, bpe_itos
        idxs = list(range(0, len(pairs), max(1, cfg["stride_pairs"])))
        if cfg["max_pairs"] and len(idxs) > cfg["max_pairs"]:
            idxs = idxs[:cfg["max_pairs"]]
    else:
        cache_cfg = CacheCfg(
            dataset_pkl=cfg["dataset_pkl"], seq_len=cfg["seq_len"],
            stride_pairs=cfg["stride_pairs"], max_pairs=cfg["max_pairs"],
            max_vocab=cfg["max_vocab"], min_freq=cfg["min_freq"],
            vocab_sample_pairs=cfg["vocab_sample_pairs"], vocab_stride=cfg["vocab_stride"],
        )
        blob, cache_path, loaded = build_or_load_cache(cache_cfg, cache_dir="cache")
        stoi, itos, idxs = blob["stoi"], blob["itos"], blob["idxs"]
        print(f"[info] cache={'hit' if loaded else 'miss'} -> {cache_path}")
    print(f"[info] vocab={len(itos):,}  pairs={len(idxs):,}  d_model={cfg['d_model']}")
    # ── Train / val split ─────────────────────────────────────────────────────
    split      = int(len(idxs) * 0.95)
    train_idxs = idxs[:split]
    val_idxs   = idxs[split:]
    print(f"[info] train={len(train_idxs):,}  val={len(val_idxs):,}")
    use_mtp    = int(cfg.get("n_mtp_heads", 0)) > 0
    use_packed_training = bool(cfg.get("use_packed_training", False)) and (bpe is None)
    full_seq   = use_mtp or use_packed_training
    use_pretok_cache = bool(cfg.get("use_pretok_cache", True)) and (bpe is None) and not use_packed_training
    pretok_train_ds = None
    packed_train_ds = None
    if use_packed_training:
        packed_tag = Path(cache_path).stem if 'cache_path' in locals() else f"{Path(cfg['dataset_pkl']).stem}_fresh"
        packed_train_ds, packed_path, packed_loaded = build_or_load_packed_cache(
            pairs, train_idxs, seq_len=cfg["seq_len"], stoi=stoi,
            cache_tag=packed_tag + "_packed_train", cache_dir="cache",
        )
        print(f"[info] packed_cache={'hit' if packed_loaded else 'miss'} -> {packed_path}")
    elif use_pretok_cache and int(cfg.get("curriculum_warmup_epochs", 0)) <= 0:
        pretok_tag = Path(cache_path).stem if 'cache_path' in locals() else f"{Path(cfg['dataset_pkl']).stem}_fresh"
        pretok_train_ds, pretok_path, pretok_loaded = build_or_load_pretok_cache(
            pairs, train_idxs, seq_len=cfg["seq_len"], stoi=stoi,
            cache_tag=pretok_tag + "_train", full_seq_labels=full_seq, cache_dir="cache",
        )
        print(f"[info] pretok_cache={'hit' if pretok_loaded else 'miss'} -> {pretok_path}")
    elif use_pretok_cache:
        print("[info] pretok_cache disabled during curriculum warmup epochs.")
    # ── Model ─────────────────────────────────────────────────────────────────
    cfg["vocab_size"] = len(itos)
    model = create_model(cfg).to(device)
    # torch.compile (PyTorch ≥ 2.0, GPU only, big throughput win)
    model, _compiled = maybe_compile_model(
        model, device=device, enabled=bool(cfg.get("use_compile", False))
    )
    raw_train_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    if hasattr(raw_train_model, "return_full_logits"):
        raw_train_model.return_full_logits = bool(full_seq)
    use_ema = bool(cfg.get("use_ema", True))
    ema_decay = float(cfg.get("ema_decay", 0.999))
    ema = ModelEMA(_raw_model(model), decay=ema_decay) if use_ema else None
    use_ema_for_eval = bool(cfg.get("use_ema_for_eval", ema is not None)) and (ema is not None)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[info] model params: {n_params:,}")
    # ── VRAM plan + auto batch sizing ─────────────────────────────────────────
    # Auto-detect batch size if requested (uses forward+backward probe)
    if cfg.get("auto_batch_size", False) and device == "cuda":
        found_bs = auto_batch_size(
            model, seq_len=cfg["seq_len"], device=device,
            target_free_gb=float(cfg.get("auto_batch_headroom_gb", 0.5)),
            min_batch=1,
            max_batch=int(cfg.get("auto_batch_max", cfg.get("batch_size", 512))),
            precision=precision,
            nonfinite_patience=int(cfg.get("nonfinite_patience", 1)),
            ema=ema,
        )
        cfg["batch_size"] = found_bs
        print(f"[auto_batch] using batch_size={found_bs}")
    print_training_plan(
        cfg, n_params=n_params,
        n_train=int(len(idxs) * 0.95),
        precision=precision,
    )
    if cfg.get("speed_mode"):
        cfg["log_every"] = max(int(cfg.get("log_every", 200)), 500)
    loader_cfg = _loader_cfg_from_train_cfg(cfg, device)
    print(f"[info] loader: workers={loader_cfg['num_workers']} pin={loader_cfg['pin_memory']} prefetch={loader_cfg['prefetch_factor']} persistent={loader_cfg['persistent_workers']}")
    # ── Optional teacher model for distillation ───────────────────────────────
    teacher_model = None
    teacher_ckpt_path = cfg.get("teacher_ckpt")
    if teacher_ckpt_path and os.path.exists(str(teacher_ckpt_path)):
        print(f"[distil] loading teacher <- {teacher_ckpt_path}")
        t_ckpt = load_checkpoint(str(teacher_ckpt_path), map_location=device)
        teacher_model, _, _, _ = build_model_from_ckpt(t_ckpt, device=device)
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)
        print(f"[distil] teacher params: {sum(p.numel() for p in teacher_model.parameters()):,}")
    # ── Optimizer ─────────────────────────────────────────────────────────────
    opt_type = cfg.get("optimizer_type", "adamw")
    optimizer = make_optimizer(
        model, optimizer_type=opt_type,
        lr=cfg["lr"], weight_decay=0.01,
        muon_lr=float(cfg.get("muon_lr", 0.02)),
        muon_momentum=float(cfg.get("muon_momentum", 0.95)),
    )
    print(f"[info] optimizer={opt_type}")
    # ── WSD Schedule ──────────────────────────────────────────────────────────
    accum       = max(1, int(cfg.get("accum_steps", 1)))
    steps_per_epoch = math.ceil(len(train_idxs) / (cfg["batch_size"] * accum))
    total_steps = steps_per_epoch * cfg["epochs"]
    warmup_s    = min(500, total_steps // 20)
    # stable phase = first 85% of training; decay = last 15%
    stable_end  = int(total_steps * 0.85)
    def _lr_lambda(step: int, _w=warmup_s, _se=stable_end, _tot=total_steps) -> float:
        return _wsd_schedule(step, _w, _se, _tot)
    # Only wrap schedulable optimizers (Muon handles its own LR internally via param_groups)
    base_opt = optimizer._opts[0] if isinstance(optimizer, MultiOptimizer) else optimizer
    scheduler = torch.optim.lr_scheduler.LambdaLR(base_opt, _lr_lambda)
    _set_optimizer_lr(optimizer, float(cfg["lr"]))
    if hasattr(scheduler, "base_lrs"):
        scheduler.base_lrs = [float(cfg["lr"]) for _ in scheduler.base_lrs]
    print(f"[info] WSD schedule: warmup={warmup_s}  stable_end={stable_end}  total={total_steps}")
    print(f"[info] optimizer_lr={optimizer.param_groups[0]['lr']:.1e}")
    print(f"[info] grad_accum={accum}  effective_batch={cfg['batch_size']*accum}")
    global_step   = 0
    best_val_loss = float("inf")
    best_ckpt     = str(cfg["ckpt_path"]).replace(".pt", "_best.pt")
    ema_export_ckpt = str(cfg["ckpt_path"]).replace(".pt", "_ema.pt")
    autosave_every = int(cfg.get("autosave_every", 5000 if device == "cuda" else 0) or 0)
    autosave_path  = _derive_autosave_path(str(cfg["ckpt_path"]))
    n_curriculum  = int(cfg.get("curriculum_warmup_epochs", 0))
    for epoch in range(1, cfg["epochs"] + 1):
        # Curriculum: sort by difficulty for first N epochs
        e_idxs = _curriculum_sort(pairs, train_idxs, stoi, n_curriculum, epoch)
        if packed_train_ds is not None and e_idxs is train_idxs:
            tr_ds = packed_train_ds
        elif pretok_train_ds is not None and e_idxs is train_idxs:
            tr_ds = pretok_train_ds
        else:
            tr_ds = PairIdxDataset(
                pairs, e_idxs, seq_len=cfg["seq_len"], stoi=stoi,
                full_seq_labels=full_seq, bpe_tokenizer=bpe,
            )
        dl = make_loader(
            tr_ds,
            batch_size=cfg["batch_size"],
            device=device,
            shuffle=(epoch > n_curriculum),
            **loader_cfg,
        )
        if epoch == 1:
            print(f"[info] steps/epoch ≈ {len(dl):,}  (batch={cfg['batch_size']}, pairs={len(e_idxs):,})")
        save_keys = (
            "arch", "dataset_pkl", "seq_len", "stride_pairs", "max_pairs",
            "d_model", "d_ff", "n_heads", "n_layers", "dropout", "lr",
            "batch_size", "epochs", "max_vocab", "min_freq", "vocab_sample_pairs",
            "vocab_stride", "log_every", "seed", "vocab_size",
            "use_mla", "kv_latent_dim", "rope_head_dim", "q_latent_dim",
            "use_moe", "n_experts", "n_active_experts", "n_shared_experts", "d_expert",
            "n_mtp_heads", "mtp_weight", "n_kv_heads",
            "tokenizer_type", "tokenizer_path", "optimizer_type", "accum_steps",
            "precision", "use_compile", "autosave_every", "speed_mode", "use_pretok_cache", "use_packed_training",
            "use_ema", "ema_decay", "use_ema_for_eval",
            "num_workers", "pin_memory", "prefetch_factor", "persistent_workers",
        )
        cfg_save = {k: cfg[k] for k in save_keys if k in cfg}
        cfg_save.update(loader_cfg)
        cfg_save["speed_mode"] = bool(cfg.get("speed_mode", False))
        cfg_save["use_pretok_cache"] = bool(use_pretok_cache)
        cfg_save["use_packed_training"] = bool(use_packed_training)
        cfg_save["tie_weights"] = bool(cfg.get("tie_weights", False))
        cfg_save["head_bias"]   = bool(cfg.get("head_bias", True))

        def _autosave_fn(step_now: int, _epoch=epoch):
            raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
            save_checkpoint(
                autosave_path, raw_model, optimizer,
                cfg=cfg_save, stoi=stoi, itos=itos,
                step=step_now, epoch=_epoch,
                extra={"scaler_state": scaler.state_dict() if scaler else None, "ema_state": ema.state_dict() if ema is not None else None},
            )
            print(f"\n[autosave] -> {autosave_path} (step={step_now})")

        avg_loss, tsec, global_step, stopped_early = train_one_epoch(
            model, dl, optimizer=optimizer, scaler=scaler,
            device=device, log_every=cfg["log_every"],
            global_step=global_step,
            autosave_every=autosave_every,
            autosave_fn=_autosave_fn,
            max_grad_norm=float(cfg.get("max_grad_norm", 1.0)),
            scheduler=scheduler,
            accum_steps=accum,
            teacher_model=teacher_model,
            distil_temp=float(cfg.get("distil_temp", 4.0)),
            distil_alpha=float(cfg.get("distil_alpha", 0.5)),
            mtp_weight=float(cfg.get("mtp_weight", 0.3)),
            full_seq=full_seq,
            precision=precision,
        )
        print(f"[epoch {epoch}] train_loss={avg_loss:.4f}  time={fmt_time(tsec)}"
              + ("  [curriculum]" if epoch <= n_curriculum else ""))
        # ── Post-epoch housekeeping ───────────────────────────────────────────
        if device == "cuda":
            torch.cuda.empty_cache()          # release any fragmented allocations
        log_gpu_stats(prefix=f"[epoch {epoch}] ")
        # Thermal throttle warning (laptop-specific)
        if not thermal_ok(max_temp_c=float(cfg.get("max_gpu_temp_c", 88.0))):
            print(f"[warn] GPU temperature above threshold — consider pausing training "
                  f"or reducing batch size to lower sustained load.")
        # ── Validation ────────────────────────────────────────────────────────
        val_loss = avg_loss
        raw_model = _raw_model(model)
        eval_model = model
        eval_label = "raw"
        if use_ema_for_eval:
            eval_model = raw_model
            eval_label = "EMA"
        if val_idxs:
            if hasattr(raw_model, "return_full_logits"):
                raw_model.return_full_logits = False
            with use_ema_weights(eval_model, ema if use_ema_for_eval else None):
                val_loss = eval_loss(
                    eval_model, pairs, val_idxs, stoi=stoi,
                    seq_len=cfg["seq_len"], device=device,
                    n_samples=min(2000, len(val_idxs)),
                    stride=1, batch_size=cfg["batch_size"],
                )
            print(f"[epoch {epoch}] val_loss={val_loss:.4f}  val_ppl≈{math.exp(min(20.,val_loss)):.2f}  [{eval_label}]")
            if hasattr(raw_model, "return_full_logits"):
                raw_model.return_full_logits = bool(full_seq)
        # ── Checkpoint save ───────────────────────────────────────────────────
        state_ok = _model_state_is_finite(raw_model) and _optimizer_state_is_finite(optimizer)
        if stopped_early or not state_ok:
            nanstop_path = str(cfg["ckpt_path"]).replace(".pt", "_nanstop.pt")
            save_checkpoint(
                nanstop_path, raw_model, optimizer,
                cfg=cfg_save, stoi=stoi, itos=itos,
                step=global_step, epoch=epoch,
                extra={"scaler_state": scaler.state_dict() if scaler else None, "ema_state": ema.state_dict() if ema is not None else None},
            )
            print(f"[save] non-finite recovery -> {nanstop_path}")
            print("[train] stopped early due to non-finite loss. Main checkpoint was left untouched.")
            break
        save_checkpoint(
            cfg["ckpt_path"], raw_model, optimizer,
            cfg=cfg_save, stoi=stoi, itos=itos,
            step=global_step, epoch=epoch,
            extra={"scaler_state": scaler.state_dict() if scaler else None, "ema_state": ema.state_dict() if ema is not None else None},
        )
        print(f"[save] -> {cfg['ckpt_path']}")
        if ema is not None:
            ema_state_for_save = _ema_model_state_on_cpu(ema)
            save_checkpoint(
                ema_export_ckpt, raw_model, optimizer,
                cfg=cfg_save, stoi=stoi, itos=itos,
                step=global_step, epoch=epoch,
                extra={"scaler_state": scaler.state_dict() if scaler else None, "ema_state": ema.state_dict() if ema is not None else None, "ema_eval_used": bool(use_ema_for_eval)},
                model_state=ema_state_for_save,
            )
            print(f"[save] EMA export -> {ema_export_ckpt}")
        if math.isfinite(val_loss) and val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = _ema_model_state_on_cpu(ema) if use_ema_for_eval else None
            save_checkpoint(
                best_ckpt, raw_model, optimizer,
                cfg=cfg_save, stoi=stoi, itos=itos,
                step=global_step, epoch=epoch,
                extra={"scaler_state": scaler.state_dict() if scaler else None, "ema_state": ema.state_dict() if ema is not None else None, "ema_eval_used": bool(use_ema_for_eval)},
                model_state=best_model_state,
            )
            tag = "EMA" if use_ema_for_eval else "raw"
            print(f"[save] best -> {best_ckpt}  (val_loss={best_val_loss:.4f}, weights={tag})")
    print("Training complete. Press Enter to return to menu...")
    input("")

def choose_resume_shuffle(n_train: int, batch_size: int, requested: bool = True) -> bool:
    """
    Decide whether to shuffle on resume.
    Default: honor the caller's request.
    """
    _ = n_train
    _ = batch_size
    return bool(requested)

def train_resume() -> None:
    """Resume training from an existing checkpoint."""
    ckpt_path = ask("Checkpoint path (.pt)")
    if not ckpt_path:
        print("No checkpoint given.")
        return
    device = pick_device(ask("Device [cpu/cuda]", "cuda"))
    ckpt   = load_checkpoint(ckpt_path, map_location="cpu")
    cfg0   = dict(ckpt.get("cfg", {}))
    default_ds = str(cfg0.get("dataset_pkl") or "Dataset12")
    ds_line    = ask("Dataset path(s) (.pkl / manifest), comma-separated", default_ds)
    ds_list    = [s.strip() for s in ds_line.split(",") if s.strip()]
    if not ds_list:
        ds_list = [default_ds]
    seq_len       = int(cfg0.get("seq_len", 256))
    stride_pairs0 = int(cfg0.get("stride_pairs", 8))
    max_pairs0    = int(cfg0.get("max_pairs", 0))
    stride_in   = ask(f"Override stride_pairs (blank=keep {stride_pairs0})", "")
    maxpairs_in = ask(f"Override max_pairs   (blank=keep {max_pairs0})", "")
    stride_pairs = stride_pairs0 if not stride_in.strip() else max(1, int(stride_in.strip()))
    max_pairs    = max_pairs0 if not maxpairs_in.strip() else max(0, int(maxpairs_in.strip()))
    stoi, itos = ckpt["stoi"], ckpt["itos"]

    epochs_more = ask_int("How many additional epochs?", 1, 1, 200)
    batch_size  = ask_int("Batch size", int(cfg0.get("batch_size", 16)), 1, 4096)
    accum_steps = ask_int("Gradient accumulation steps (1=disabled)", int(cfg0.get("accum_steps", 1)), 1, 1024)
    log_every   = ask_int("Log every N steps", int(cfg0.get("log_every", 200)), 1, 10000)
    lr          = ask_float("Learning rate", float(cfg0.get("lr", 0.0003)), 1e-6, 1.0)

    auto_bs = False
    if device == "cuda":
        auto_bs = ask_yesno(
            "Auto-detect max batch size that fits in VRAM? (caps at your entered batch size)",
            default=False,
        )
    speed_mode = ask_yesno(
        "Enable speed mode? (faster loader defaults, quieter logging)",
        default=bool(cfg0.get("speed_mode", device == "cuda")),
    )
    use_compile = False
    if device == "cuda":
        use_compile = ask_yesno(
            "torch.compile? (best-effort; falls back automatically if Triton is unavailable)",
            default=bool(cfg0.get("use_compile", False)),
        )

    model, _, _, _ = build_model_from_ckpt(ckpt, device=device)
    model, _compiled = maybe_compile_model(model, device=device, enabled=use_compile)
    model.train()
    enable_tf32_if_cuda(device)

    precision  = pick_precision(device, force=cfg0.get("precision"))
    use_scaler = (precision == "fp16")
    scaler = amp_grad_scaler(use_scaler, init_scale=1024.0)
    if ckpt.get("scaler_state") is not None:
        try:
            scaler.load_state_dict(ckpt["scaler_state"])
        except Exception:
            pass

    if auto_bs and device == "cuda":
        found_bs = auto_batch_size(
            model, seq_len=seq_len, device=device,
            target_free_gb=float(cfg0.get("auto_batch_headroom_gb", 0.5)),
            min_batch=1,
            max_batch=int(batch_size),
            precision=precision,
        )
        batch_size = found_bs
        print(f"[auto_batch] using batch_size={found_bs}")

    opt_type = str(cfg0.get("optimizer_type", "adamw"))
    optimizer = make_optimizer(
        model,
        optimizer_type=opt_type,
        lr=lr,
        weight_decay=0.01,
        muon_lr=float(cfg0.get("muon_lr", 0.02)),
        muon_momentum=float(cfg0.get("muon_momentum", 0.95)),
    )
    if ckpt.get("optim_state") is not None:
        try:
            optimizer.load_state_dict(ckpt["optim_state"])
        except Exception as e:
            print(f"[warn] couldn't load optimizer state: {type(e).__name__}: {e}")
    _set_optimizer_lr(optimizer, lr)

    ema = ModelEMA(model, decay=float(cfg0.get("ema_decay", 0.999))) if bool(cfg0.get("use_ema", False)) else None
    if ema is not None:
        ema_state = ckpt.get("ema_state")
        if ema_state is None:
            extra = ckpt.get("extra") or {}
            ema_state = extra.get("ema_state")
        if ema_state is not None:
            try:
                ema.load_state_dict(ema_state)
            except Exception as e:
                print(f"[warn] couldn't load EMA state: {type(e).__name__}: {e}")

    use_ema_for_eval = bool(cfg0.get("use_ema_for_eval", ema is not None)) and (ema is not None)

    start_epoch   = int(ckpt.get("epoch", int(cfg0.get("epochs", 0))))
    global_step   = int(ckpt.get("step", int(cfg0.get("ckpt_step", 0))))
    best_val_loss = float("inf")
    best_ckpt_path = str(ckpt_path).replace(".pt", "_best.pt")
    n_ds = len(ds_list)

    print(
        f"[info] resuming from epoch={start_epoch} step={global_step} | "
        f"datasets={n_ds} | stride_pairs={stride_pairs} | max_pairs={max_pairs}"
    )
    print(f"[info] precision={precision}  scaler={use_scaler}")
    print(f"[info] optimizer={opt_type}")
    print(f"[info] grad_accum={accum_steps}  effective_batch={batch_size * accum_steps}")
    if speed_mode:
        log_every = max(log_every, 500)
    loader_cfg = _loader_cfg_from_train_cfg({
        "speed_mode": speed_mode,
        "num_workers": cfg0.get("num_workers", 2 if speed_mode and device == "cuda" else (1 if device == "cuda" else 0)),
        "pin_memory": cfg0.get("pin_memory", device == "cuda"),
        "prefetch_factor": cfg0.get("prefetch_factor", 4 if speed_mode else 2),
        "persistent_workers": cfg0.get("persistent_workers", device == "cuda"),
    }, device)
    print(f"[info] loader: workers={loader_cfg['num_workers']} pin={loader_cfg['pin_memory']} prefetch={loader_cfg['prefetch_factor']} persistent={loader_cfg['persistent_workers']}")

    for e in range(1, epochs_more + 1):
        epoch_num = start_epoch + e
        ds_path   = ds_list[(epoch_num - 1) % n_ds]
        idxs, idx_cache_path, loaded = build_or_load_idx_cache(
            IdxCacheCfg(dataset_pkl=ds_path, stride_pairs=stride_pairs, max_pairs=max_pairs),
            cache_dir="cache",
        )
        print(f"[info] idx_cache={'hit' if loaded else 'miss'} -> {idx_cache_path}")

        pairs = load_pairs(ds_path)
        if not pairs or len(pairs) == 0:
            print(f"[warn] dataset has 0 pairs: {ds_path}")
            return

        split      = int(len(idxs) * 0.95)
        train_idxs = idxs[:split]
        val_idxs   = idxs[split:]

        use_mtp = int(cfg0.get("n_mtp_heads", 0) or 0) > 0
        use_packed_training = bool(cfg0.get("use_packed_training", False)) and str(cfg0.get("tokenizer_type", "word")).lower() != "bpe"
        full_seq = use_mtp or use_packed_training
        use_pretok_cache = bool(cfg0.get("use_pretok_cache", True)) and str(cfg0.get("tokenizer_type", "word")).lower() != "bpe" and not use_packed_training
        pretok_train_ds = None
        packed_train_ds = None
        if use_packed_training:
            packed_train_ds, packed_path, packed_loaded = build_or_load_packed_cache(
                pairs, train_idxs, seq_len=seq_len, stoi=stoi,
                cache_tag=Path(ckpt_path).stem + "_resume_packed_train", cache_dir="cache",
            )
            print(f"[info] packed_cache={'hit' if packed_loaded else 'miss'} -> {packed_path}")
        elif use_pretok_cache:
            try:
                pretok_train_ds, pretok_path, pretok_loaded = build_or_load_pretok_cache(
                    pairs, train_idxs, seq_len=seq_len, stoi=stoi,
                    cache_tag=Path(idx_cache_path).stem + "_train",
                    full_seq_labels=False,
                    cache_dir="cache",
                )
                print(f"[info] pretok_cache={'hit' if pretok_loaded else 'miss'} -> {pretok_path}")
            except Exception as e:
                pretok_train_ds = None
                print(f"[warn] pretok_cache disabled for this run: {type(e).__name__}: {e}")
        cfg_plan = dict(cfg0)
        cfg_plan.update({
            "dataset_pkl": ds_path,
            "seq_len": seq_len,
            "stride_pairs": stride_pairs,
            "max_pairs": max_pairs,
            "batch_size": batch_size,
            "accum_steps": accum_steps,
            "optimizer_type": opt_type,
            "use_compile": use_compile,
        })
        n_params = sum(p.numel() for p in model.parameters())
        print_training_plan(
            cfg_plan,
            n_params=n_params,
            n_train=len(train_idxs),
            precision=precision,
        )

        tr_ds = packed_train_ds if packed_train_ds is not None else (pretok_train_ds if pretok_train_ds is not None else PairIdxDataset(pairs, train_idxs, seq_len=seq_len, stoi=stoi, full_seq_labels=full_seq))
        shuffle_train = choose_resume_shuffle(len(train_idxs), batch_size, requested=True)
        dl = make_loader(tr_ds, batch_size=batch_size, device=device, shuffle=shuffle_train, **loader_cfg)
        steps_per_epoch = math.ceil(len(train_idxs) / max(1, batch_size * accum_steps))
        print(
            f"[info] epoch {epoch_num} | ds={Path(ds_path).name} | "
            f"steps/epoch≈{steps_per_epoch:,} "
            f"(batch_size={batch_size}, train_pairs={len(train_idxs):,}, val_pairs={len(val_idxs):,}, "
            f"shuffle={'on' if shuffle_train else 'off'})"
        )

        total_steps = max(1, steps_per_epoch * epochs_more)
        warmup_s    = min(500, total_steps // 20)
        stable_end  = int(total_steps * 0.85)
        def _lr_lambda(step: int, _w=warmup_s, _se=stable_end, _tot=total_steps) -> float:
            return _wsd_schedule(step, _w, _se, _tot)

        base_opt = optimizer._opts[0] if isinstance(optimizer, MultiOptimizer) else optimizer
        scheduler = torch.optim.lr_scheduler.LambdaLR(base_opt, _lr_lambda)
        _set_optimizer_lr(optimizer, lr)
        if hasattr(scheduler, "base_lrs"):
            scheduler.base_lrs = [float(lr) for _ in scheduler.base_lrs]
        print(f"[info] WSD schedule: warmup={warmup_s}  stable_end={stable_end}  total={total_steps}")
        print(f"[info] optimizer_lr={optimizer.param_groups[0]['lr']:.1e}")

        cfg_save = dict(cfg0)
        cfg_save.update({
            "dataset_pkl": ds_path,
            "datasets_cycle": ds_list,
            "seq_len": seq_len,
            "stride_pairs": stride_pairs,
            "max_pairs": max_pairs,
            "batch_size": batch_size,
            "accum_steps": accum_steps,
            "lr": lr,
            "epochs": epoch_num,
            "log_every": log_every,
            "optimizer_type": opt_type,
            "use_compile": use_compile,
            "auto_batch_size": auto_bs,
            "speed_mode": speed_mode,
            "use_packed_training": False,
            "use_pretok_cache": bool(use_pretok_cache),
            "use_packed_training": bool(use_packed_training),
            "num_workers": loader_cfg["num_workers"],
            "pin_memory": loader_cfg["pin_memory"],
            "prefetch_factor": loader_cfg["prefetch_factor"],
            "persistent_workers": loader_cfg["persistent_workers"],
            "auto_batch_max": batch_size,
            "max_grad_norm": float(cfg0.get("max_grad_norm", 1.0)),
            "nonfinite_patience": int(cfg0.get("nonfinite_patience", 1)),
            "autosave_every": int(cfg0.get("autosave_every", 10000 if device == "cuda" else 0) or 0),
            "use_ema_for_eval": bool(use_ema_for_eval),
        })

        autosave_every = int(cfg0.get("autosave_every", 10000 if device == "cuda" else 0) or 0)
        autosave_path  = _derive_autosave_path(str(ckpt_path))
        ema_export_ckpt = str(ckpt_path).replace('.pt', '_ema.pt')

        def _autosave_fn(step_now: int, _epoch=epoch_num):
            tmp = autosave_path + ".tmp"
            raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
            save_checkpoint(
                tmp, raw_model, optimizer,
                cfg=cfg_save, stoi=stoi, itos=itos,
                step=step_now, epoch=_epoch,
                extra={"scaler_state": scaler.state_dict() if scaler else None, "ema_state": ema.state_dict() if ema is not None else None},
            )
            try:
                os.replace(tmp, autosave_path)
            except Exception:
                try:
                    if os.path.exists(autosave_path):
                        os.remove(autosave_path)
                    os.rename(tmp, autosave_path)
                except Exception:
                    pass
            print(f"\n[autosave] -> {autosave_path} (step={step_now})")

        avg_loss, tsec, global_step, stopped_early = train_one_epoch(
            model, dl,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            log_every=log_every,
            global_step=global_step,
            autosave_every=autosave_every,
            autosave_fn=_autosave_fn,
            max_grad_norm=float(cfg0.get("max_grad_norm", 1.0)),
            scheduler=scheduler,
            accum_steps=accum_steps,
            precision=precision,
            nonfinite_patience=int(cfg0.get("nonfinite_patience", 1)),
            ema=ema,
        )
        print(f"[epoch {epoch_num}] train_loss={avg_loss:.4f}  time={fmt_time(tsec)}")

        if device == "cuda":
            torch.cuda.empty_cache()
        log_gpu_stats(prefix=f"[epoch {epoch_num}] ")
        if not thermal_ok(max_temp_c=float(cfg0.get("max_gpu_temp_c", 88.0))):
            print("[warn] GPU temperature above threshold — consider pausing training or lowering batch size.")

        raw_model = _raw_model(model)
        if val_idxs:
            if hasattr(raw_model, "return_full_logits"):
                raw_model.return_full_logits = False
            eval_model = raw_model if use_ema_for_eval else model
            with use_ema_weights(eval_model, ema if use_ema_for_eval else None):
                val_loss = eval_loss(
                    eval_model, pairs, val_idxs, stoi=stoi,
                    seq_len=seq_len, device=device,
                    n_samples=min(2000, len(val_idxs)), stride=1, batch_size=batch_size,
                )
            use_ema_for_eval = bool(cfg0.get("use_ema_for_eval", ema is not None)) and (ema is not None)
            val_ppl = math.exp(min(20.0, val_loss))
            tag = "EMA" if use_ema_for_eval else "raw"
            print(f"[epoch {epoch_num}] val_loss={val_loss:.4f}  val_ppl≈{val_ppl:.2f}  [{tag}]")
            if hasattr(raw_model, "return_full_logits"):
                raw_model.return_full_logits = bool(cfg0.get("use_packed_training", False))
        else:
            val_loss = avg_loss

        state_ok = _model_state_is_finite(raw_model) and _optimizer_state_is_finite(optimizer)
        if stopped_early or not state_ok:
            nanstop_path = str(ckpt_path).replace('.pt', '_nanstop.pt')
            save_checkpoint(
                nanstop_path, raw_model, optimizer,
                cfg=cfg_save, stoi=stoi, itos=itos,
                step=global_step, epoch=epoch_num,
                extra={"scaler_state": scaler.state_dict() if scaler else None, "ema_state": ema.state_dict() if ema is not None else None},
            )
            print(f"[save] non-finite recovery -> {nanstop_path}")
            print("[train] stopped early due to non-finite loss. Main checkpoint was left untouched.")
            break
        save_checkpoint(
            ckpt_path, raw_model, optimizer,
            cfg=cfg_save, stoi=stoi, itos=itos,
            step=global_step, epoch=epoch_num,
            extra={"scaler_state": scaler.state_dict() if scaler else None, "ema_state": ema.state_dict() if ema is not None else None},
        )
        print(f"[save] checkpoint -> {ckpt_path}")
        if ema is not None:
            ema_state_for_save = _ema_model_state_on_cpu(ema)
            save_checkpoint(
                ema_export_ckpt, raw_model, optimizer,
                cfg=cfg_save, stoi=stoi, itos=itos,
                step=global_step, epoch=epoch_num,
                extra={"scaler_state": scaler.state_dict() if scaler else None, "ema_state": ema.state_dict() if ema is not None else None, "ema_eval_used": bool(use_ema_for_eval)},
                model_state=ema_state_for_save,
            )
            print(f"[save] EMA export -> {ema_export_ckpt}")

        if math.isfinite(val_loss) and val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = _ema_model_state_on_cpu(ema) if use_ema_for_eval else None
            save_checkpoint(
                best_ckpt_path, raw_model, optimizer,
                cfg=cfg_save, stoi=stoi, itos=itos,
                step=global_step, epoch=epoch_num,
                extra={"scaler_state": scaler.state_dict() if scaler else None, "ema_state": ema.state_dict() if ema is not None else None, "ema_eval_used": bool(use_ema_for_eval)},
                model_state=best_model_state,
            )
            tag = "EMA" if use_ema_for_eval else "raw"
            print(f"[save] best checkpoint -> {best_ckpt_path}  (val_loss={best_val_loss:.4f}, weights={tag})")
# ─────────────────────────────────────────────────────────────────────────────
# 11. Generation
# ─────────────────────────────────────────────────────────────────────────────
def top_p_filter(logits: torch.Tensor, p: float = 0.9) -> torch.Tensor:
    """
    Nucleus (top-p) filtering: zero out logits outside the top-p probability mass.
    Operates on a 1-D logits tensor.
    """
    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
    cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
    # Remove tokens with cumulative probability above threshold
    # (shift right so the first token above threshold is kept)
    remove = cum_probs - torch.softmax(sorted_logits, dim=-1) > p
    sorted_logits[remove] = -float("Inf")
    logits = torch.zeros_like(logits).scatter_(0, sorted_idx, sorted_logits)
    return logits
def generate_text(
    model: nn.Module,
    stoi: Dict[str, int],
    itos: List[str],
    prompt: str,
    device: str,
    max_new_tokens: int = 60,
    top_k: int = 40,
    top_p: float = 0.0,          # 0.0 = disabled; set e.g. 0.9 for nucleus sampling
    temperature: float = 0.9,
    suppress_unk: bool = False,
    repetition_penalty: float = 1.15,
    no_repeat_ngram_size: int = 3,
    recent_token_window: int = 24,
) -> str:
    """
    Generate text with top-k and/or nucleus (top-p) sampling.
    For GPTModel instances, uses the KV cache for O(n) incremental generation
    instead of re-running the full context every step.
    """
    model.eval()
    seq_len = int(getattr(model, "seq_len", 256))
    seed_words = (prompt or "").strip().lower().split()
    if not seed_words:
        seed_words = ["hello"]
    ctx_ids = [stoi.get(w, stoi.get(UNK, 0)) for w in seed_words]
    ctx_ids = ctx_ids[-seq_len:]
    if len(ctx_ids) < seq_len:
        ctx_ids = [stoi.get(PAD, 0)] * (seq_len - len(ctx_ids)) + ctx_ids
    ctx = torch.tensor(ctx_ids, dtype=torch.long, device=device).unsqueeze(0)  # (1, T)
    out_words = seed_words[:]
    bad_ids = {stoi.get(sp) for sp in SPECIAL if sp in stoi}
    if suppress_unk and UNK in stoi:
        bad_ids.add(stoi[UNK])
    bad_ids.discard(None)
    # Determine whether we can use the fast incremental path
    use_incremental = hasattr(model, 'forward_incremental') and hasattr(model, 'init_kv_cache')
    kv_caches = None
    with torch.no_grad():
        if use_incremental:
            # Prime the KV cache with the full prompt context
            dtype = next(model.parameters()).dtype
            kv_caches = model.init_kv_cache(1, device=device, dtype=dtype)
            # Run forward_incremental token-by-token to fill cache
            for t_pos in range(ctx.shape[1]):
                tok_t = ctx[:, t_pos : t_pos + 1]
                logits, kv_caches = model.forward_incremental(tok_t, kv_caches)
            # logits is now for the last prompt position
        for _ in range(int(max_new_tokens)):
            if use_incremental and kv_caches is not None:
                # logits already computed from the last forward_incremental call
                pass
            else:
                raw = model(ctx)
                # Normalise output shape to (V,)
                if isinstance(raw, (tuple, list)):
                    raw = raw[0]
                if raw.dim() == 3:
                    logits = raw[0, -1, :]
                elif raw.dim() == 2:
                    logits = raw[0, :]
                else:
                    logits = raw
            # raw logits → (V,)
            logits_1d = logits.squeeze().clone()
            for bid in bad_ids:
                logits_1d[int(bid)] = -1e9
            if repetition_penalty and repetition_penalty > 1.0:
                recent_ids = ctx[0, -min(int(recent_token_window), ctx.shape[1]):].tolist()
                for rid in recent_ids:
                    rid = int(rid)
                    if 0 <= rid < logits_1d.numel():
                        if logits_1d[rid] >= 0:
                            logits_1d[rid] = logits_1d[rid] / float(repetition_penalty)
                        else:
                            logits_1d[rid] = logits_1d[rid] * float(repetition_penalty)
            if no_repeat_ngram_size and int(no_repeat_ngram_size) >= 2:
                n = int(no_repeat_ngram_size)
                seq = ctx[0].tolist()
                if len(seq) >= n - 1:
                    prefix = tuple(seq[-(n - 1):])
                    blocked = set()
                    for i in range(0, len(seq) - n + 1):
                        if tuple(seq[i:i + n - 1]) == prefix:
                            blocked.add(int(seq[i + n - 1]))
                    for bid in blocked:
                        if 0 <= bid < logits_1d.numel():
                            logits_1d[bid] = -1e9
            temp = max(1e-6, float(temperature))
            logits_1d = logits_1d / temp
            # Top-k
            if top_k and 0 < int(top_k) < logits_1d.numel():
                topk_v, topk_i = torch.topk(logits_1d, int(top_k))
                logits_1d_filtered = torch.full_like(logits_1d, -float("Inf"))
                logits_1d_filtered.scatter_(0, topk_i, topk_v)
                logits_1d = logits_1d_filtered
            # Nucleus (top-p)
            if top_p and 0.0 < float(top_p) < 1.0:
                logits_1d = top_p_filter(logits_1d, p=float(top_p))
            probs = torch.softmax(logits_1d, dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
            probs = torch.clamp(probs, min=0.0)
            total = probs.sum()
            if (not torch.isfinite(total)) or total.item() <= 0:
                next_id = int(torch.argmax(logits_1d).item())
            else:
                probs = probs / total
                next_id = int(torch.multinomial(probs, 1).item())
            next_word = itos[next_id] if 0 <= next_id < len(itos) else UNK
            out_words.append(next_word)
            if use_incremental and kv_caches is not None:
                new_tok = torch.tensor([[next_id]], dtype=torch.long, device=device)
                logits, kv_caches = model.forward_incremental(new_tok, kv_caches)
            else:
                # Efficient in-place context roll (avoids allocating a new tensor every step)
                ctx = ctx.roll(-1, dims=1)
                ctx[0, -1] = next_id
    return " ".join(out_words)
def predict_loop() -> None:
    ckpt_path = ask("Checkpoint path (.pt)")
    if not ckpt_path:
        print("No checkpoint given.")
        return
    device       = pick_device(ask("Device [cpu/cuda]", "cuda"))
    max_new      = ask_int("Max generated tokens", 60, 1, 1000)
    top_k        = ask_int("Top-k sampling (0=disable)", 40, 0, 2000)
    top_p        = ask_float("Top-p / nucleus sampling (0.0=disable)", 0.0, 0.0, 1.0)
    temp         = ask_float("Temperature", 0.9, 0.05, 5.0)
    suppress_unk = ask_yesno("Suppress <UNK> tokens during generation?", default=False)
    ckpt  = load_checkpoint(ckpt_path, map_location="cpu")
    model, stoi, itos, _ = build_model_from_ckpt(ckpt, device=device)
    print("\nType a prompt. Empty line to return to menu.\n")
    while True:
        prompt = input("Prompt> ").rstrip("\n")
        if prompt.strip() == "":
            break
        out = generate_text(
            model, stoi, itos,
            prompt=prompt,
            max_new_tokens=max_new,
            temperature=temp,
            top_k=top_k,
            top_p=top_p,
            device=device,
            suppress_unk=suppress_unk,
        )
        print("\n---")
        print(out)
        print("---\n")
# ─────────────────────────────────────────────────────────────────────────────
# 12. Eval / diagnostics
# ─────────────────────────────────────────────────────────────────────────────
def iter_dataset_pairs(pairs, idxs: List[int]):
    """Yield (ctx, tgt) pairs at the given indices."""
    for i in idxs:
        yield pairs[i]
def eval_loss(
    model: nn.Module,
    pairs,
    idxs: List[int],
    stoi: Dict[str, int],
    seq_len: int,
    device: str,
    n_samples: int = 5000,
    stride: int = 8,
    batch_size: int = 64,
) -> float:
    """
    Average next-token cross-entropy over a sampled slice of the dataset.
    Uses inference_mode for maximum efficiency.
    """
    model.eval()
    stride    = max(1, int(stride))
    n_samples = max(1, int(n_samples))
    bs        = max(1, int(batch_size))
    use = idxs[::stride]
    if len(use) > n_samples:
        use = use[:n_samples]
    ds = PairIdxDataset(pairs, use, seq_len=seq_len, stoi=stoi)
    dl = make_loader(ds, batch_size=bs, device=device, shuffle=False)
    total   = 0.0
    count   = 0
    use_amp = (device == "cuda")
    with torch.inference_mode():
        for xb, yb in dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            with amp_autocast(use_amp):
                raw    = model(xb)
                logits = raw[0] if isinstance(raw, (tuple, list)) else raw
                # logits may be (B, T, V) for MTP models; take last position for next-token loss
                if logits.dim() == 3:
                    logits = logits[:, -1, :]
                loss   = F.cross_entropy(logits, yb)
            total += float(loss.item()) * xb.size(0)
            count += xb.size(0)
            del xb, yb, logits, loss
    return total / max(1, count)
def eval_loss_perplexity(
    model: nn.Module,
    pairs,
    idxs: List[int],
    stoi: Dict[str, int],
    seq_len: int,
    device: str,
    n_samples: int = 5000,
    stride: int = 8,
    batch_size: int = 64,
) -> Tuple[float, float]:
    """Convenience wrapper that returns (avg_loss, perplexity)."""
    avg = eval_loss(
        model, pairs, idxs, stoi=stoi, seq_len=seq_len, device=device,
        n_samples=n_samples, stride=stride, batch_size=batch_size,
    )
    ppl = math.exp(min(20.0, avg))
    return avg, ppl
def eval_unk_rate(
    model: nn.Module,
    pairs,
    idxs: List[int],
    *,
    stoi: Dict[str, int],
    seq_len: int,
    device: str,
    n_samples: int = 5000,
    stride: int = 8,
    batch_size: int = 16,
) -> Optional[dict]:
    """Report UNK token rate in sampled contexts and targets."""
    if "<UNK>" not in stoi:
        return None
    unk_id    = int(stoi["<UNK>"])
    stride    = max(1, int(stride))
    n_samples = max(1, int(n_samples))
    use = idxs[::stride]
    if len(use) > n_samples:
        use = use[:n_samples]
    ds = PairIdxDataset(pairs, use, seq_len=seq_len, stoi=stoi)
    dl = make_loader(ds, batch_size=max(1, int(batch_size)), device=device, shuffle=False)
    ctx_unk = ctx_tot = tgt_unk = tgt_tot = 0
    with torch.inference_mode():
        for xb, yb in dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            ctx_unk += int((xb == unk_id).sum().item())
            ctx_tot += int(xb.numel())
            tgt_unk += int((yb == unk_id).sum().item())
            tgt_tot += int(yb.numel())
            del xb, yb
    return {
        "ctx_unk":      ctx_unk,
        "ctx_tot":      ctx_tot,
        "ctx_unk_rate": ctx_unk / max(1, ctx_tot),
        "tgt_unk":      tgt_unk,
        "tgt_tot":      tgt_tot,
        "tgt_unk_rate": tgt_unk / max(1, tgt_tot),
    }
def top1_histogram(
    model: nn.Module,
    pairs,
    idxs: List[int],
    *,
    stoi: Dict[str, int],
    itos: List[str],
    seq_len: int,
    device: str,
    n_samples: int = 2000,
    stride: int = 8,
    batch_size: int = 8,
) -> Counter:
    """Count the top-1 predicted token over sampled contexts."""
    stride    = max(1, int(stride))
    n_samples = max(1, int(n_samples))
    use = idxs[::stride]
    if len(use) > n_samples:
        use = use[:n_samples]
    ds = PairIdxDataset(pairs, use, seq_len=seq_len, stoi=stoi)
    dl = make_loader(ds, batch_size=max(1, int(batch_size)), device=device, shuffle=False)
    out     = Counter()
    use_amp = (device == "cuda")
    with torch.inference_mode():
        for xb, _yb in dl:
            xb = xb.to(device, non_blocking=True)
            with amp_autocast(use_amp):
                raw    = model(xb)
                logits = raw[0] if isinstance(raw, (tuple, list)) else raw
            if logits.dim() == 3:
                logits = logits[:, -1, :]
            pred = torch.argmax(logits, dim=-1).detach().cpu().tolist()
            for tid in pred:
                out[itos[tid] if 0 <= tid < len(itos) else f"<ID:{tid}>"] += 1
            del xb, logits
    return out
# ─────────────────────────────────────────────────────────────────────────────
# 13. Test / Bench
# ─────────────────────────────────────────────────────────────────────────────
def _fmt_int(n: int) -> str:
    try:
        return f"{int(n):,}"
    except Exception:
        return str(n)
def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
def _count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
def _cuda_mem_line() -> str:
    if not torch.cuda.is_available():
        return "cuda: unavailable"
    try:
        props  = torch.cuda.get_device_properties(0)
        alloc  = torch.cuda.memory_allocated(0)  / (1024 ** 2)
        reserved = torch.cuda.memory_reserved(0) / (1024 ** 2)
        return f"cuda: {props.name} | alloc={alloc:.1f}MB reserved={reserved:.1f}MB"
    except Exception:
        return "cuda: available (mem stats unavailable)"
def print_full_report_header(
    *,
    ckpt_path: str,
    dataset_pkl: str,
    device: str,
    ckpt: dict,
    cfg: dict,
    model: nn.Module,
    stoi: Dict[str, int],
    itos: List[str],
    cache_path: str,
    cache_loaded: bool,
    blob: dict,
) -> None:
    print("")
    print("=" * 72)
    print("[REPORT] LM Test/Bench Summary")
    print("=" * 72)
    print(f"Checkpoint: {ckpt_path}")
    print(f"Dataset:    {dataset_pkl}")
    print(f"Device:     {device}")
    print("")
    print("[checkpoint cfg]")
    for k in [
        "arch", "seq_len", "stride_pairs", "max_pairs",
        "d_model", "d_ff", "n_heads", "n_layers",
        "dropout", "lr", "batch_size", "epochs",
        "max_vocab", "min_freq", "vocab_sample_pairs", "vocab_stride",
    ]:
        if k in cfg:
            print(f"  {k}: {cfg.get(k)}")
    print("")
    print("[model/vocab]")
    print(f"  vocab_size: {_fmt_int(len(itos))}")
    present = [t for t in ["<PAD>", "<UNK>", "<BOS>", "<EOS>"] if t in stoi]
    print(f"  special tokens present: {present}")
    if "step" in ckpt or "epoch" in ckpt:
        print(f"  ckpt_step: {ckpt.get('step', '?')}  ckpt_epoch: {ckpt.get('epoch', '?')}")
    print(f"  params_total: {_fmt_int(_count_params(model))}  trainable: {_fmt_int(_count_trainable_params(model))}")
    if device == "cuda":
        print(f"  {_cuda_mem_line()}")
    print("")
    print("[cache]")
    print(f"  path: {cache_path}")
    print(f"  loaded: {'hit' if cache_loaded else 'miss'}")
    meta = blob.get("meta", {})
    for k in [
        "n_pairs_total", "seq_len", "stride_pairs", "max_pairs",
        "max_vocab", "min_freq", "vocab_sample_pairs", "vocab_stride",
    ]:
        if k in meta:
            print(f"  meta.{k}: {meta.get(k)}")
    vocab_match = (blob.get("stoi") == stoi) and (len(blob.get("itos", [])) == len(itos))
    print(f"  vocab match: {'OK' if vocab_match else 'MISMATCH'}")
    print("=" * 72)
    print("")
def test_bench() -> None:
    ckpt_path = ask("Checkpoint path (.pt)")
    if not ckpt_path:
        print("No checkpoint given.")
        return
    dataset_pkl = ask("Dataset path (.pkl)", "Dataset12")
    device      = pick_device(ask("Device [cpu/cuda]", "cuda"))
    print("\nSelect Test/Bench sections:")
    do_stats  = ask_yesno("Statistics (dataset + target diagnostics)?",      default=True)
    do_eval   = ask_yesno("Eval loss / perplexity?",                          default=True)
    do_bench  = ask_yesno("Bench (quick generation sanity prompts)?",         default=False)
    do_suite  = ask_yesno("Preset Predictions suite (long)?",                 default=False)
    do_report = ask_yesno("Print FULL report header?",                        default=True)
    do_unk    = ask_yesno("Report: UNK rate on eval sample?",                 default=True)
    do_hist   = ask_yesno("Report: Top-1 prediction histogram?",              default=False)
    # Load pairs only when actually needed
    need_pairs = do_stats or do_eval or do_unk or do_hist or do_bench or do_suite
    pairs = load_pairs(dataset_pkl) if need_pairs else []
    if do_stats and need_pairs:
        diagnose_targets(pairs)
    ckpt  = load_checkpoint(ckpt_path, map_location="cpu")
    model, stoi, itos, cfg = build_model_from_ckpt(ckpt, device=device)
    seq_len           = int(cfg.get("seq_len",           256))
    stride_pairs      = int(cfg.get("stride_pairs",      8))
    max_pairs         = int(cfg.get("max_pairs",         0))
    max_vocab         = int(cfg.get("max_vocab",         len(itos)))
    min_freq          = int(cfg.get("min_freq",          2))
    vocab_sample_pairs = int(cfg.get("vocab_sample_pairs", 250000))
    vocab_stride      = int(cfg.get("vocab_stride",      25))
    cache_cfg = CacheCfg(
        dataset_pkl=dataset_pkl,
        seq_len=seq_len,
        stride_pairs=stride_pairs,
        max_pairs=max_pairs,
        max_vocab=max_vocab,
        min_freq=min_freq,
        vocab_sample_pairs=vocab_sample_pairs,
        vocab_stride=vocab_stride,
    )
    blob, cache_path, loaded = build_or_load_cache(cache_cfg, cache_dir="cache")
    print(f"[info] cache={'hit' if loaded else 'miss'} -> {cache_path}")
    if blob.get("stoi") != stoi or len(blob.get("itos", [])) != len(itos):
        print("[warn] Cache vocab != checkpoint vocab; evaluation may be meaningless.")
        print(f"       cache_vocab={len(blob.get('itos', []))} ckpt_vocab={len(itos)}")
    idxs = blob["idxs"]
    if do_report:
        print_full_report_header(
            ckpt_path=ckpt_path, dataset_pkl=dataset_pkl,
            device=device, ckpt=ckpt, cfg=cfg,
            model=model, stoi=stoi, itos=itos,
            cache_path=str(cache_path), cache_loaded=loaded, blob=blob,
        )
    if do_unk and need_pairs:
        ur = eval_unk_rate(
            model, pairs, idxs,
            stoi=stoi, seq_len=seq_len, device=device,
            n_samples=5000, stride=8, batch_size=16,
        )
        if ur is None:
            print("[report] UNK token not in vocab; skipping UNK rate.")
        else:
            print(f"[report] UNK rate (contexts): {ur['ctx_unk_rate']*100:.2f}%  ({ur['ctx_unk']}/{ur['ctx_tot']})")
            print(f"[report] UNK rate (targets):  {ur['tgt_unk_rate']*100:.2f}%  ({ur['tgt_unk']}/{ur['tgt_tot']})")
        print("")
    if do_hist and need_pairs:
        h    = top1_histogram(
            model, pairs, idxs,
            stoi=stoi, itos=itos, seq_len=seq_len, device=device,
            n_samples=2000, stride=8, batch_size=8,
        )
        topn = 20
        print(f"[report] Top-{topn} TOP-1 predicted tokens (n={sum(h.values()):,}):")
        for tok, cnt in h.most_common(topn):
            print(f"  {tok!r}: {cnt}")
        print("")
    if do_eval and need_pairs:
        n_samples    = ask_int("Eval samples",   5000, 100, 500_000)
        eval_stride  = ask_int("Eval stride",    8,    1,   5000)
        bs           = ask_int("Eval batch size", 16,  1,   4096)
        if device == "cuda":
            try:
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            except Exception:
                pass
        while True:
            try:
                avg, ppl = eval_loss_perplexity(
                    model, pairs, idxs, stoi=stoi, seq_len=seq_len, device=device,
                    n_samples=n_samples, stride=eval_stride, batch_size=bs,
                )
                break
            except torch.cuda.OutOfMemoryError:
                if device != "cuda":
                    raise
                print(f"[oom] CUDA OOM at batch_size={bs}. Retrying with smaller batch...")
                bs = max(1, bs // 2)
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                except Exception:
                    pass
                if bs == 1:
                    print("[oom] Still OOM at batch_size=1. Switching eval to CPU.")
                    avg, ppl = eval_loss_perplexity(
                        model, pairs, idxs, stoi=stoi, seq_len=seq_len, device="cpu",
                        n_samples=n_samples, stride=eval_stride, batch_size=1,
                    )
                    break
        n_eff = min(n_samples, len(idxs[::max(1, int(eval_stride))]))
        print(f"[eval] avg_loss={avg:.4f}  ppl≈{ppl:.2f}  (n={n_eff:,})")
    _gen_params = None  # shared across bench + suite
    def _get_gen_params(prefix: str):
        max_new     = ask_int(f"{prefix} max generated tokens", 80, 1, 2000)
        top_k       = ask_int(f"{prefix} top-k (0=disable)",    50, 0, 200_000)
        top_p       = ask_float(f"{prefix} top-p (0.0=disable)", 0.0, 0.0, 1.0)
        temp        = ask_float(f"{prefix} temperature",         0.9, 0.05, 5.0)
        supp_unk    = ask_yesno(f"{prefix}: suppress <UNK> tokens?", default=False)
        return max_new, top_k, top_p, temp, supp_unk
    if do_bench:
        print("\n[bench] quick sanity prompts")
        prompts = [
            "hello", "my name is", "she looked at him and",
            "he said", "the night was", "i love you",
        ]
        max_new, top_k, top_p, temp, supp_unk = _get_gen_params("Bench")
        for p in prompts:
            print(f"\nPROMPT: {p}")
            print(generate_text(
                model=model, stoi=stoi, itos=itos, prompt=p, device=device,
                max_new_tokens=max_new, top_k=top_k, top_p=top_p,
                temperature=temp, suppress_unk=supp_unk,
            ))
    if do_suite:
        max_new, top_k, top_p, temp, supp_unk = _get_gen_params("Suite")
        print("\n[bench] preset prompt suite\n")
        suite = [
            "hello", "my name is", "she looked at him and",
            "he said", "the night was", "i love you",
            "in the garden", "they walked together", "what is your name",
        ]
        for prompt in suite:
            print(f"PROMPT: {prompt}")
            print(generate_text(
                model=model, stoi=stoi, itos=itos, prompt=prompt, device=device,
                max_new_tokens=max_new, top_k=top_k, top_p=top_p,
                temperature=temp, suppress_unk=supp_unk,
            ))
            print("")
    input("Done. Press Enter to return to menu...")
# ─────────────────────────────────────────────────────────────────────────────
# 14. create_new_model
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# Phase-6: Interactive Architecture Designer
# ─────────────────────────────────────────────────────────────────────────────
def _print_spec_table(specs: List["LayerSpec"], title: str = "Current spec") -> None:
    """Pretty-print a layer spec as an ASCII table."""
    attn_counts: Dict[str, int] = {}
    ffn_counts:  Dict[str, int] = {}
    for s in specs:
        attn_counts[s.attn_type] = attn_counts.get(s.attn_type, 0) + 1
        ffn_counts[s.ffn_type]   = ffn_counts.get(s.ffn_type, 0) + 1
    print(f"\n  ── {title} ({len(specs)} layers) ──────────────────────────")
    print(f"  {'Idx':>4}  {'Attention':<10}  {'FFN':<8}  {'Window':>6}  {'MoE?':>5}  {'SWA?':>4}")
    print(f"  {'─'*4}  {'─'*10}  {'─'*8}  {'─'*6}  {'─'*5}  {'─'*4}")
    for i, s in enumerate(specs):
        win  = str(s.window_size) if s.attn_type == "swa" else "─"
        moe  = "✓" if s.ffn_type == "moe" else ""
        swa  = "✓" if s.attn_type == "swa" else ""
        print(f"  {i:>4}  {s.attn_type:<10}  {s.ffn_type:<8}  {win:>6}  {moe:>5}  {swa:>4}")
    print(f"  {'─'*48}")
    att_str = "  ".join(f"{k}:{v}" for k, v in sorted(attn_counts.items()))
    ffn_str = "  ".join(f"{k}:{v}" for k, v in sorted(ffn_counts.items()))
    print(f"  Attn → {att_str}")
    print(f"  FFN  → {ffn_str}")
    print()
def _run_arch_designer(n_layers: int, d_model: int) -> List["LayerSpec"]:
    """
    Interactive architecture designer for the Phase-6 custom arch.
    Allows the user to:
      1. Choose a named preset  (baseline / swa_heavy / jamba / mimo / mla_swa / capacity)
      2. Enter a pattern string (e.g. "full-swa*6-full")
      3. Import from a JSON file
      4. Design layer-by-layer manually
      5. Then optionally edit individual layers
    Returns a validated list of LayerSpec objects ready for HeterogeneousGPT.
    """
    print("\n═══ Phase-6 Architecture Designer ═══")
    print(f"    Building a {n_layers}-layer heterogeneous model.\n")
    # ── Step 1: Starting point ─────────────────────────────────────────────────
    print("How would you like to define the architecture?")
    print("  1) Named preset          — tested patterns from the literature")
    print("  2) Pattern string        — compact text like 'full-swa*6-full'")
    print("  3) JSON file             — load spec from a saved .json file")
    print("  4) Layer-by-layer wizard — configure each layer individually")
    mode = input("Select [1-4] (default 1): ").strip() or "1"
    specs: List[LayerSpec] = []
    # ── Preset ────────────────────────────────────────────────────────────────
    if mode == "1":
        print("\nAvailable presets:")
        preset_names = list(PRESET_SPECS.keys())
        for idx, name in enumerate(preset_names, 1):
            print(f"  {idx}) {name:<12} — {_PRESET_DESCRIPTIONS[name]}")
        sel = input(f"Select [1-{len(preset_names)}] (default 2 = swa_heavy): ").strip()
        try:
            preset_name = preset_names[int(sel) - 1] if sel else "swa_heavy"
        except (ValueError, IndexError):
            preset_name = "swa_heavy"
        print(f"  → selected: {preset_name}")
        # Ask window size for SWA-based presets
        default_window = 128
        if preset_name in ("swa_heavy", "jamba", "mimo", "mla_swa"):
            default_window = ask_int(
                "SWA window size (tokens each layer attends to)", 128, 16, 2048)
        factory = PRESET_SPECS[preset_name]
        import inspect
        sig = inspect.signature(factory)
        if "window" in sig.parameters:
            specs = factory(n_layers, window=default_window)
        else:
            specs = factory(n_layers)
    # ── Pattern string ─────────────────────────────────────────────────────────
    elif mode == "2":
        print("\nPattern syntax:")
        print("  Tokens:  full  swa  swa128  mla  moe  swa_moe  mla_moe")
        print("  Repeat:  token*N  (e.g. swa*6 = 6 SWA layers)")
        print("  Example: full-swa*6-full-swa_moe*3-full")
        pattern = ask("Pattern string", "full-swa*6-full")
        try:
            specs = parse_layer_spec(pattern)
            # Pad or truncate to n_layers
            if len(specs) < n_layers:
                print(f"  [note] pattern has {len(specs)} layers; repeating last to fill {n_layers}")
                while len(specs) < n_layers:
                    specs.append(specs[-1])
            elif len(specs) > n_layers:
                print(f"  [note] pattern has {len(specs)} layers; truncating to {n_layers}")
                specs = specs[:n_layers]
        except Exception as e:
            print(f"  [error] Could not parse pattern: {e}. Falling back to swa_heavy.")
            specs = _make_preset_swa_heavy(n_layers)
    # ── JSON file ──────────────────────────────────────────────────────────────
    elif mode == "3":
        import json
        json_path = ask("JSON file path", "arch_spec.json")
        try:
            with open(json_path) as f:
                raw = json.load(f)
            if isinstance(raw, dict) and "layer_specs" in raw:
                raw = raw["layer_specs"]
            specs = parse_layer_spec(raw)
            if len(specs) != n_layers:
                print(f"  [warn] JSON has {len(specs)} layers but n_layers={n_layers}.")
                if ask_yesno(f"  Use {len(specs)} layers instead of {n_layers}?", default=True):
                    n_layers = len(specs)
                else:
                    specs = (_make_preset_swa_heavy(n_layers))
            print(f"  → loaded {len(specs)} layers from {json_path}")
        except Exception as e:
            print(f"  [error] {e}. Falling back to swa_heavy.")
            specs = _make_preset_swa_heavy(n_layers)
    # ── Layer-by-layer ─────────────────────────────────────────────────────────
    elif mode == "4":
        print(f"\nDefining {n_layers} layers one by one.")
        print("For each layer: choose attention type, then FFN type.\n")
        for i in range(n_layers):
            print(f"  Layer {i}:")
            print("    Attention:  1=full  2=swa  3=mla  (default 1)")
            a_sel = input("    > ").strip() or "1"
            if a_sel == "2":
                win = ask_int(f"    Window size for layer {i}", 128, 16, 2048)
                attn_t, win_v = "swa", win
            elif a_sel == "3":
                attn_t, win_v = "mla", None
            else:
                attn_t, win_v = "full", None
            print("    FFN:  1=swiglu  2=moe  (default 1)")
            f_sel = input("    > ").strip() or "1"
            ffn_t = "moe" if f_sel == "2" else "swiglu"
            specs.append(LayerSpec(attn_type=attn_t, ffn_type=ffn_t, window_size=win_v))
    else:
        print("  Invalid selection, using swa_heavy preset.")
        specs = _make_preset_swa_heavy(n_layers)
    # ── Display and optionally edit ────────────────────────────────────────────
    _print_spec_table(specs, title="Your architecture")
    # Validate
    issues = validate_layer_spec(specs)
    for iss in issues:
        print(f"  [spec] {iss}")
    # Optional per-layer editing
    if ask_yesno("Edit individual layers?", default=False):
        specs = _edit_spec_layers(specs)
        _print_spec_table(specs, title="Updated architecture")
    # Optional export to JSON
    if ask_yesno("Export spec to JSON file?", default=False):
        import json
        out_path = ask("Export path", "arch_spec.json")
        with open(out_path, "w") as f:
            json.dump({"n_layers": len(specs),
                       "layer_specs": spec_to_dict_list(specs)}, f, indent=2)
        print(f"  → saved to {out_path}")
    # Final validation — print VRAM savings summary
    n_swa = sum(1 for s in specs if s.attn_type == "swa")
    n_full = sum(1 for s in specs if s.attn_type in ("full", "gqa"))
    n_mla  = sum(1 for s in specs if s.attn_type == "mla")
    n_moe  = sum(1 for s in specs if s.ffn_type == "moe")
    print(f"\n  Spec summary: {len(specs)} layers total")
    print(f"    Full attn : {n_full}  |  SWA : {n_swa}  |  MLA : {n_mla}")
    print(f"    MoE FFN   : {n_moe}  |  Dense : {len(specs) - n_moe}")
    if n_swa > 0 and n_full == 0:
        print("  ⚠  No global attention layer — consider adding at least 1 'full' layer.")
    if n_swa > 0:
        frac = n_swa / len(specs)
        print(f"  ✓  {frac*100:.0f}% SWA layers → ~{frac*85:.0f}% reduction in attention memory vs all-full.")
    return specs
def _edit_spec_layers(specs: List["LayerSpec"]) -> List["LayerSpec"]:
    """Interactive per-layer editing of a spec list."""
    specs = list(specs)   # copy
    while True:
        idx_s = input(f"  Layer index to edit (0-{len(specs)-1}), or 'done': ").strip()
        if idx_s.lower() in ("done", "d", ""):
            break
        try:
            idx = int(idx_s)
            if not (0 <= idx < len(specs)):
                print(f"  Out of range. Valid: 0–{len(specs)-1}")
                continue
        except ValueError:
            print("  Enter a number or 'done'.")
            continue
        s = specs[idx]
        print(f"  Layer {idx}: attn={s.attn_type}  ffn={s.ffn_type}"
              f"  window={s.window_size}")
        print("  Attention:  1=full  2=swa  3=mla  (Enter=keep)")
        a = input("  > ").strip()
        if a == "1":   s = LayerSpec(attn_type="full",  ffn_type=s.ffn_type)
        elif a == "2":
            w = ask_int(f"  Window size for layer {idx}", s.window_size or 128, 16, 4096)
            s = LayerSpec(attn_type="swa", ffn_type=s.ffn_type, window_size=w)
        elif a == "3": s = LayerSpec(attn_type="mla",  ffn_type=s.ffn_type)
        print("  FFN:  1=swiglu  2=moe  (Enter=keep)")
        f = input("  > ").strip()
        if f == "1": s = LayerSpec(attn_type=s.attn_type, ffn_type="swiglu",
                                    window_size=s.window_size)
        elif f == "2": s = LayerSpec(attn_type=s.attn_type, ffn_type="moe",
                                      window_size=s.window_size)
        specs[idx] = s
        print(f"  Layer {idx} updated: attn={s.attn_type}  ffn={s.ffn_type}"
              f"  window={s.window_size}")
    return specs
def create_new_model() -> None:
    print("\n═══ New Model Configuration ═══\n")
    dataset_pkl  = ask("Path to dataset (.pkl)", "Dataset18")
    ckpt_path    = ask("Checkpoint path (.pt)",  "Titan20.pt")
    seq_len      = ask_int("Sequence length",                    96, 32, 2048)
    stride_pairs = ask_int("Stride (sample every N pairs)",      16,  1, 1024)
    d_model  = ask_int("D_model",                          192, 64, 4096)
    d_ff_in  = ask_int("D_ff (0 = auto 4×d_model)",        768,  0, 32768)
    d_ff     = d_ff_in if d_ff_in > 0 else 4 * d_model
    if d_ff_in == 0:
        print(f"  → d_ff = {d_ff}")
    n_heads  = ask_int("N_heads",  6, 1, 64)
    n_layers = ask_int("N_layers", 3, 1, 96)
    dropout  = ask_float("Dropout", 0.1, 0.0, 0.9)
    # ── Architecture ──────────────────────────────────────────────────────────
    print("\nArchitecture:")
    print("  1) tiny_transformer  — causal encoder, learned pos emb")
    print("  2) gpt2ish           — GPT: RoPE, RMSNorm, SwiGLU, KV-cache")
    print("  3) gpt2ish_v2        — Phase-4/5 GPT: + MLA, MoE, MTP  [recommended]")
    print("  4) custom            — Phase-6: per-layer spec (SWA, mixed MoE, presets)  [new]")
    print("  5) tiny_mlp          — MLP baseline (debug / ablation)")
    arch_map  = {"1": "tiny_transformer", "2": "gpt2ish", "3": "gpt2ish_v2",
                 "4": "custom", "5": "tiny_mlp"}
    arch      = arch_map.get(input("Select [1-5] (default 3): ").strip(), "gpt2ish_v2")
    tie_weights = ask_yesno("Tie embedding/output weights?", default=True)
    # ── Phase-4 arch features (gpt2ish_v2) ────────────────────────────────────
    use_mla = use_moe = False
    kv_latent_dim = rope_head_dim = 0
    n_experts = n_active = n_shared = 0
    n_mtp_heads = 0
    layer_specs_cfg = None   # Phase-6 only
    if arch == "gpt2ish_v2":
        print("\n── Attention: Multi-Head Latent Attention (MLA) ──")
        print("  MLA compresses the KV cache by ~4-64×, improving throughput.")
        use_mla = ask_yesno("Enable MLA?", default=False)
        if use_mla:
            kv_latent_dim = ask_int("KV latent dim (e.g. d_model//4)", max(32, d_model // 4), 16, d_model)
            rope_head_dim = ask_int("RoPE head dim (decoupled positional)", 32, 16, 128)
        print("\n── FFN: Mixture of Experts (MoE) ──")
        print("  MoE gives more parameters for the same compute budget.")
        use_moe = ask_yesno("Enable MoE?", default=False)
        if use_moe:
            n_experts = ask_int("Total specialist experts",   8, 2, 256)
            n_active  = ask_int("Activated per token (top-k)", 2, 1, n_experts)
            n_shared  = ask_int("Always-on shared experts",   2, 0, 8)
        print("\n── Multi-Token Prediction (MTP) ──")
        print("  Adds lightweight auxiliary heads predicting tokens 2, 3... steps ahead.")
        print("  Free quality boost — no change to the main trunk.")
        n_mtp_heads = ask_int("MTP auxiliary heads (0=disabled, 1-3 recommended)", 0, 0, 4)
    # ── Phase-6: Custom Architecture Designer ─────────────────────────────────
    if arch == "custom":
        layer_specs_cfg = _run_arch_designer(n_layers, d_model)
    # ── Tokenizer ─────────────────────────────────────────────────────────────
    print("\n── Tokenizer ──")
    print("  BPE eliminates <UNK> tokens and reduces OOV rate to near zero.")
    if _HAS_TOKENIZERS:
        use_bpe = ask_yesno("Use BPE tokenizer? (requires `tokenizers` library)", default=True)
    else:
        print("  [note] `tokenizers` not installed — using word-level vocab.")
        use_bpe = False
    tokenizer_type = "bpe" if use_bpe else "word"
    use_packed_training = (tokenizer_type == "word")
    if tokenizer_type == "word":
        use_packed_training = ask_yesno("Use packed training? (recommended for word tokenizer)", default=False)
    else:
        print("  [info] Packed training disabled for BPE tokenizer.")
    # ── Training ──────────────────────────────────────────────────────────────
    print("\n── Training ──")
    epochs     = ask_int("Epochs",     1,   1, 500)
    batch_size = ask_int("Batch size", 32,  1, 4096)
    accum      = ask_int("Gradient accumulation steps (1=disabled)", 1, 1, 64)
    lr         = ask_float("Learning rate", 2e-4, 1e-6, 0.1)
    print("\nOptimizer:")
    print("  1) adamw   — safe, universal default")
    print("  2) muon    — faster experimental optimizer for transformer weights")
    print("  3) fused   — AdamW with CUDA fusion (~10% faster, GPU only)")
    opt_map   = {"1": "adamw", "2": "muon", "3": "fused"}
    opt_type  = opt_map.get(input("Select [1-3] (default 1): ").strip(), "adamw")
    use_ema   = ask_yesno("Enable EMA checkpoint averaging?", default=True)
    ema_decay = ask_float("EMA decay", 0.999, 0.9, 0.99999) if use_ema else 0.0
    use_ema_for_eval = ask_yesno("Use EMA weights for validation + best export?", default=use_ema) if use_ema else False
    # ── Curriculum ────────────────────────────────────────────────────────────
    print("\n── Curriculum Learning ──")
    curriculum_n = ask_int("Curriculum warmup epochs (0=disabled)", 0, 0, 10)
    # ── Vocab ─────────────────────────────────────────────────────────────────
    print("\n── Vocabulary ──")
    max_vocab          = ask_int("Max vocab size",                   24000, 2000,   200_000)
    min_freq           = ask_int("Min token frequency",               2,    1,      100)
    max_pairs          = ask_int("Max training pairs (0=no cap)",     0,    0,      1_000_000_000)
    vocab_sample_pairs = ask_int("Pairs sampled for vocab building",  300000, 10000, 5_000_000)
    vocab_stride       = ask_int("Vocab sampling stride",             25,   1,      1000)
    device = pick_device(ask("Device [cpu/cuda/auto]", "auto"))
    # ── Memory / hardware ─────────────────────────────────────────────────────
    info = gpu_info()
    vram_gb = info.get("vram_total_gb", 99.0)
    print(f"\n── Memory & Hardware  (detected: {info.get('name', 'CPU')}  {vram_gb} GB VRAM) ──")
    suggest_gc = (device == "cuda" and vram_gb <= 8.0)
    grad_ckpt  = ask_yesno(
        "Enable gradient checkpointing? (saves ~30-50% VRAM, ~30% slower backward)",
        default=suggest_gc,
    )
    auto_bs = ask_yesno(
        "Auto-detect max batch size that fits in VRAM? (runs a quick probe)",
        default=(device == "cuda"),
    )
    speed_mode = ask_yesno(
        "Enable speed mode? (faster loader defaults, quieter logging)",
        default=(device == "cuda"),
    )
    use_compile = False
    if torch.cuda.is_available():
        use_compile = ask_yesno("torch.compile? (best-effort; falls back automatically if Triton is unavailable)", default=True)
    teacher_ckpt = ""
    if ask_yesno("Use knowledge distillation from a teacher model?", default=False):
        teacher_ckpt = ask("Teacher checkpoint path (.pt)", "")
    max_grad_norm = ask_float("Max grad norm / clip (0=disable)", 1.0, 0.0, 1000.0)
    cfg = {
        "arch":               arch,
        "dataset_pkl":        dataset_pkl,
        "ckpt_path":          ckpt_path,
        "seq_len":            seq_len,
        "stride_pairs":       stride_pairs,
        "max_pairs":          max_pairs,
        "d_model":            d_model,
        "d_ff":               d_ff,
        "n_heads":            n_heads,
        "n_layers":           n_layers,
        "dropout":            dropout,
        "tie_weights":        tie_weights,
        "head_bias":          True,
        "epochs":             epochs,
        "batch_size":         batch_size,
        "accum_steps":        accum,
        "lr":                 lr,
        "optimizer_type":     opt_type,
        "use_ema":            use_ema,
        "ema_decay":          ema_decay,
        "use_ema_for_eval":   use_ema_for_eval,
        "max_grad_norm":      max_grad_norm,
        "max_vocab":          max_vocab,
        "min_freq":           min_freq,
        "vocab_sample_pairs": vocab_sample_pairs,
        "vocab_stride":       vocab_stride,
        "tokenizer_type":     tokenizer_type,
        "device":             device,
        "seed":               1337,
        "log_every":          200,
        "curriculum_warmup_epochs": curriculum_n,
        "use_compile":        use_compile,
        "grad_checkpoint":    grad_ckpt,
        "auto_batch_size":    auto_bs,
        "speed_mode":        speed_mode,
        "use_packed_training": use_packed_training,
        "num_workers":       2 if (device == "cuda" and speed_mode) else (1 if device == "cuda" else 0),
        "pin_memory":        (device == "cuda"),
        "prefetch_factor":   4 if speed_mode else 2,
        "persistent_workers": bool(device == "cuda"),
        # Phase-4 MLA
        "use_mla":            use_mla,
        "kv_latent_dim":      kv_latent_dim or max(32, d_model // 4),
        "rope_head_dim":      rope_head_dim or 32,
        # Phase-4 MoE
        "use_moe":            use_moe,
        "n_experts":          n_experts or 8,
        "n_active_experts":   n_active  or 2,
        "n_shared_experts":   n_shared  or 2,
        # Phase-4 MTP
        "n_mtp_heads":        n_mtp_heads,
        "mtp_weight":         0.3,
        # Phase-6 custom arch layer spec (None for non-custom arches)
        "layer_specs":        spec_to_dict_list(layer_specs_cfg) if layer_specs_cfg else None,
        # Distillation
        "teacher_ckpt":       teacher_ckpt,
        "distil_temp":        4.0,
        "distil_alpha":       0.5,
    }
    if cfg.get("speed_mode"):
        cfg["log_every"] = max(int(cfg.get("log_every", 200)), 500)
    train_fresh(cfg)
# ─────────────────────────────────────────────────────────────────────────────
# 15. CLI / argparse support
# ─────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="LM Phase 6 — language model trainer / predictor",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--mode",
        choices=["menu", "train", "resume", "predict", "bench"],
        default="menu",
        help="Run mode. 'menu' opens the interactive menu.",
    )
    p.add_argument("--config",  default=None, help="Path to a JSON config file (for --mode train).")
    p.add_argument("--ckpt",    default=None, help="Checkpoint path.")
    p.add_argument("--dataset", default=None, help="Dataset path (.pkl).")
    p.add_argument("--device",  default=None, help="Device override: cpu or cuda.")
    p.add_argument("--epochs",  type=int, default=None, help="Number of epochs (resume mode).")
    p.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip startup integrity checks (faster startup for trusted environments).",
    )
    p.add_argument(
        "--verify-only",
        action="store_true",
        help="Run startup integrity checks and exit.",
    )
    return p.parse_args()
def run_from_args(args: argparse.Namespace) -> None:
    """Non-interactive entry point for scripted usage."""
    if args.mode == "menu":
        menu()
        return
    if args.mode == "train":
        if not args.config:
            print("[error] --mode train requires --config <path.json>")
            sys.exit(1)
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        if args.device:
            cfg["device"] = pick_device(args.device)
        if args.ckpt:
            cfg["ckpt_path"] = args.ckpt
        if args.dataset:
            cfg["dataset_pkl"] = args.dataset
        train_fresh(cfg)
        return
    if args.mode == "resume":
        if not args.ckpt:
            print("[error] --mode resume requires --ckpt <path.pt>")
            sys.exit(1)
        # Non-interactive resume with sensible defaults from checkpoint
        device = pick_device(args.device or "cuda")
        ckpt   = load_checkpoint(args.ckpt, map_location="cpu")
        cfg0   = dict(ckpt.get("cfg", {}))
        ds_path   = args.dataset or str(cfg0.get("dataset_pkl", ""))
        epochs_more = args.epochs or 1
        model, stoi, itos, _ = build_model_from_ckpt(ckpt, device=device)
        model.train()
        enable_tf32_if_cuda(device)
        idxs, _, _ = build_or_load_idx_cache(
            IdxCacheCfg(
                dataset_pkl=ds_path,
                stride_pairs=int(cfg0.get("stride_pairs", 8)),
                max_pairs=int(cfg0.get("max_pairs", 0)),
            ),
            cache_dir="cache",
        )
        pairs      = load_pairs(ds_path)
        split      = int(len(idxs) * 0.95)
        train_idxs = idxs[:split]
        seq_len    = int(cfg0.get("seq_len", 256))
        batch_size = int(cfg0.get("batch_size", 16))
        lr         = float(cfg0.get("lr", 3e-4))
        log_every  = int(cfg0.get("log_every", 200))
        tr_ds   = PairIdxDataset(pairs, train_idxs, seq_len=seq_len, stoi=stoi)
        dl      = make_loader(tr_ds, batch_size=batch_size, device=device, shuffle=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        scaler  = amp_grad_scaler(device == "cuda", init_scale=1024.0)
        global_step = int(ckpt.get("step", 0))
        start_epoch = int(ckpt.get("epoch", 0))
        for e in range(1, epochs_more + 1):
            epoch_num = start_epoch + e
            avg_loss, tsec, global_step, stopped_early = train_one_epoch(
                model, dl, optimizer=optimizer, scaler=scaler,
                device=device, log_every=log_every,
                global_step=global_step, max_grad_norm=1.0,
            )
            print(f"[epoch {epoch_num}] train_loss={avg_loss:.4f}  time={fmt_time(tsec)}")
            save_checkpoint(
                args.ckpt, model, optimizer,
                cfg=cfg0, stoi=stoi, itos=itos,
                step=global_step, epoch=epoch_num,
            )
            print(f"[save] {args.ckpt}")
        return
    if args.mode == "predict":
        if not args.ckpt:
            print("[error] --mode predict requires --ckpt <path.pt>")
            sys.exit(1)
        device = pick_device(args.device or "cuda")
        ckpt   = load_checkpoint(args.ckpt, map_location="cpu")
        model, stoi, itos, _ = build_model_from_ckpt(ckpt, device=device)
        print("\nType a prompt. Empty line to exit.\n")
        while True:
            prompt = input("Prompt> ").rstrip("\n")
            if not prompt.strip():
                break
            print(generate_text(model, stoi, itos, prompt=prompt, device=device))
        return
    if args.mode == "bench":
        test_bench()
        return
# ─────────────────────────────────────────────────────────────────────────────
# 16. Menu
# ─────────────────────────────────────────────────────────────────────────────
def menu() -> None:
    while True:
        print("\nLM — choose an action")
        print("----------------------")
        print("  1) Train existing model (resume)")
        print("  2) Create new model (train fresh)")
        print("  3) Predict (generate text)")
        print("  4) Test/Bench model")
        print("  5) Quit")
        choice = input("Select [1-5]: ").strip()
        if choice == "1":
            train_resume()
        elif choice == "2":
            create_new_model()
        elif choice == "3":
            predict_loop()
        elif choice == "4":
            test_bench()
        elif choice == "5":
            break
        else:
            print("Invalid choice.")
# ─────────────────────────────────────────────────────────────────────────────
# 17. Integrity check + __main__
# ─────────────────────────────────────────────────────────────────────────────
def verify_core_functions() -> None:
    """
    Startup integrity check.
    Confirms all required entrypoints are defined and smoke-tests every
    supported architecture (including Phase-4 gpt2ish_v2 variants).
    """
    required = {
        "menu", "train_resume", "train_fresh", "predict_loop", "test_bench",
        "create_model", "build_model_from_ckpt", "load_checkpoint", "save_checkpoint",
        "build_vocab", "generate_text", "iter_dataset_pairs", "eval_loss_perplexity",
        # Phase-4
        "make_optimizer", "Muon", "MultiOptimizer",
        "MLAttention", "MLAKVCache", "DeepSeekMoEFFN",
        "GPTBlockV2", "GPTModelV2", "MTPModule",
        "BPETokenizer", "build_tokenizer",
        "_wsd_schedule", "_compute_loss",
        # Phase-5
        "gpu_info", "vram_free_gb", "estimate_vram_gb",
        "auto_batch_size", "thermal_ok", "log_gpu_stats",
        "print_training_plan",
        # Phase-6
        "LayerSpec", "parse_layer_spec", "validate_layer_spec",
        "build_block_from_spec", "HeterogeneousGPT",
        "PRESET_SPECS", "spec_to_dict_list", "estimate_vram_spec",
    }
    missing = [n for n in sorted(required) if n not in globals()]
    if missing:
        raise RuntimeError("Missing required symbols: " + ", ".join(missing))
    BASE = {"vocab_size": 100, "seq_len": 16, "d_model": 64,
            "n_heads": 4, "n_layers": 2, "d_ff": 256, "dropout": 0.0}
    _x = torch.zeros(2, 16, dtype=torch.long)
    # ── Standard architectures ────────────────────────────────────────────────
    for arch in ("tiny_transformer", "tiny_mlp", "gpt2ish"):
        m = create_model({"arch": arch, **BASE})
        assert hasattr(m, "seq_len"), f"{arch}: missing .seq_len"
        with torch.no_grad():
            out = m(_x)
        assert out.shape == (2, 100), f"{arch}: got {tuple(out.shape)}"
        del m, out
    # ── gpt2ish_v2 — plain (no MLA, no MoE, no MTP) ──────────────────────────
    m = create_model({"arch": "gpt2ish_v2", **BASE})
    with torch.no_grad():
        out = m(_x)
    assert out.shape == (2, 100), f"gpt2ish_v2 plain: got {tuple(out.shape)}"
    del m, out
    # ── gpt2ish_v2 + MLA ─────────────────────────────────────────────────────
    m = create_model({"arch": "gpt2ish_v2", **BASE,
                      "use_mla": True, "kv_latent_dim": 32, "rope_head_dim": 16})
    with torch.no_grad():
        out = m(_x)
    assert out.shape == (2, 100), f"gpt2ish_v2+MLA: got {tuple(out.shape)}"
    # Test KV cache incremental decode
    caches = m.init_kv_cache(2, device=torch.device("cpu"), dtype=torch.float32)
    with torch.no_grad():
        for t in range(4):
            logits, caches = m.forward_incremental(_x[:, t:t+1], caches)
    assert logits.shape == (2, 100)
    del m, out, caches, logits
    # ── gpt2ish_v2 + MoE ─────────────────────────────────────────────────────
    m = create_model({"arch": "gpt2ish_v2", **BASE,
                      "use_moe": True, "n_experts": 4, "n_active_experts": 2, "n_shared_experts": 1})
    with torch.no_grad():
        out = m(_x)
    assert out.shape == (2, 100), f"gpt2ish_v2+MoE: got {tuple(out.shape)}"
    del m, out
    # ── gpt2ish_v2 + MTP ─────────────────────────────────────────────────────
    m = create_model({"arch": "gpt2ish_v2", **BASE, "n_mtp_heads": 2})
    _y_seq = torch.zeros(2, 16, dtype=torch.long)   # full-sequence labels
    with torch.no_grad():
        out = m(_x)
    assert isinstance(out, (tuple, list)) and len(out) == 2, \
        f"gpt2ish_v2+MTP: expected (main, [aux...]), got {type(out)}"
    main_l, aux_l = out
    assert main_l.shape == (2, 16, 100), f"MTP main: {tuple(main_l.shape)}"
    assert len(aux_l) == 2, f"Expected 2 MTP aux heads, got {len(aux_l)}"
    # Smoke-test _compute_loss with MTP
    loss = _compute_loss(m, _x, _y_seq, full_seq=True, mtp_weight=0.3)
    assert loss.ndim == 0 and loss.item() > 0
    del m, out, main_l, aux_l, loss
    # ── gpt2ish_v2 + MLA + MoE + MTP (full DeepSeek-style) ───────────────────
    m = create_model({
        "arch": "gpt2ish_v2", **BASE,
        "use_mla": True, "kv_latent_dim": 32, "rope_head_dim": 16,
        "use_moe": True, "n_experts": 4, "n_active_experts": 2, "n_shared_experts": 1,
        "n_mtp_heads": 1,
    })
    with torch.no_grad():
        out = m(_x)
    assert isinstance(out, (tuple, list)), "Full combo: expected (main, [aux])"
    del m, out
    # ── Arch aliases ──────────────────────────────────────────────────────────
    # custom/hetero/spec aliases need a layer_spec — skip in alias loop,
    # they are tested explicitly below.
    _custom_aliases = {"custom", "hetero", "spec"}
    for alias in _ARCH_ALIASES:
        if alias in _custom_aliases:
            continue
        m = create_model({"arch": alias, **BASE})
        del m
    # ── Phase-6: LayerSpec parsing ────────────────────────────────────────────
    # Pattern string parser
    specs = parse_layer_spec("full-swa*4-full", n_layers=6)
    assert len(specs) == 6
    assert specs[0].attn_type == "full"
    assert specs[1].attn_type == "swa"
    assert specs[1].window_size == 128
    assert specs[5].attn_type == "full"
    # swa with explicit window
    specs2 = parse_layer_spec("swa64*3")
    assert all(s.window_size == 64 for s in specs2)
    # swa_moe compound token
    specs3 = parse_layer_spec("swa_moe*2")
    assert all(s.attn_type == "swa" and s.ffn_type == "moe" for s in specs3)
    # list-of-dicts (JSON round-trip)
    raw_dicts = spec_to_dict_list(specs)
    specs_rt  = parse_layer_spec(raw_dicts)
    assert len(specs_rt) == len(specs)
    assert specs_rt[1].attn_type == "swa"
    # ── Phase-6: validate_layer_spec ─────────────────────────────────────────
    # All-SWA should warn
    all_swa = [LayerSpec(attn_type="swa", window_size=64)] * 4
    issues  = validate_layer_spec(all_swa)
    assert any("WARNING" in i for i in issues), "All-SWA should warn"
    # Missing window_size should error
    bad = [LayerSpec(attn_type="swa", window_size=None)]
    issues2 = validate_layer_spec(bad)
    assert any("ERROR" in i for i in issues2), "Missing window_size should error"
    # Clean spec — no issues
    good = [LayerSpec("full"), LayerSpec("swa", window_size=64), LayerSpec("full")]
    assert validate_layer_spec(good) == []
    # ── Phase-6: All preset factories ────────────────────────────────────────
    for name, factory in PRESET_SPECS.items():
        preset_specs = factory(6)
        assert len(preset_specs) == 6, f"Preset {name} returned {len(preset_specs)} specs"
        assert all(isinstance(s, LayerSpec) for s in preset_specs)
    # ── Phase-6: HeterogeneousGPT — plain forward ─────────────────────────────
    spec_plain = [LayerSpec("full")] * 2
    m_h = create_model({"arch": "custom", **BASE, "layer_specs": spec_to_dict_list(spec_plain)})
    assert isinstance(m_h, HeterogeneousGPT)
    with torch.no_grad():
        out_h = m_h(_x)
    assert out_h.shape == (2, 100), f"HeterogeneousGPT plain: {out_h.shape}"
    del m_h, out_h
    # ── Phase-6: HeterogeneousGPT — SWA layers ────────────────────────────────
    spec_swa = [LayerSpec("full"), LayerSpec("swa", window_size=8),
                LayerSpec("swa", window_size=8), LayerSpec("full")]
    BASE4 = {**BASE, "n_layers": 4}
    m_swa = create_model({"arch": "custom", **BASE4,
                          "layer_specs": spec_to_dict_list(spec_swa)})
    with torch.no_grad():
        out_swa = m_swa(_x)
    assert out_swa.shape == (2, 100), f"HeterogeneousGPT+SWA: {out_swa.shape}"
    del m_swa, out_swa
    # ── Phase-6: HeterogeneousGPT — mixed MoE ────────────────────────────────
    spec_moe = [LayerSpec("full", "swiglu"),
                LayerSpec("swa",  "moe",    window_size=8),
                LayerSpec("full", "moe"),
                LayerSpec("swa",  "swiglu", window_size=8)]
    m_moe = create_model({"arch": "custom", **BASE4,
                          "layer_specs": spec_to_dict_list(spec_moe),
                          "n_experts": 4, "n_active_experts": 2, "n_shared_experts": 1})
    with torch.no_grad():
        out_moe = m_moe(_x)
    assert out_moe.shape == (2, 100), f"HeterogeneousGPT+MoE: {out_moe.shape}"
    del m_moe, out_moe
    # ── Phase-6: HeterogeneousGPT — swa_heavy preset via pattern ─────────────
    m_preset = create_model({"arch": "custom", **BASE4,
                             "layer_pattern": "full-swa*2-full"})
    with torch.no_grad():
        out_preset = m_preset(_x)
    assert out_preset.shape == (2, 100)
    del m_preset, out_preset
    # ── Phase-6: HeterogeneousGPT — arch_summary ─────────────────────────────
    spec_sum = _make_preset_swa_heavy(4)
    m_sum = create_model({"arch": "custom", **BASE4,
                          "layer_specs": spec_to_dict_list(spec_sum)})
    summary = m_sum.arch_summary()
    assert "swa" in summary and "full" in summary
    del m_sum
    # ── Phase-6: SWA mask correctness ────────────────────────────────────────
    mask_full = GPTAttention._make_causal_mask(8, None, "cpu")
    mask_swa  = GPTAttention._make_causal_mask(8, 3, "cpu")
    # SWA mask should be strictly sparser than full causal
    assert mask_full.sum() > mask_swa.sum(), "SWA mask should mask more positions"
    # Position 7 should not attend to position 0 (distance 7 > window 3)
    assert not mask_swa[7, 0].item(), "SWA: token 7 should not see token 0 with window=3"
    # Position 7 should attend to position 6 (distance 1 ≤ window 3)
    assert mask_swa[7, 6].item(), "SWA: token 7 should see token 6 with window=3"
    # ── Phase-6: estimate_vram_spec ───────────────────────────────────────────
    spec_est = [LayerSpec("full")] * 4
    est_full = estimate_vram_spec(spec_est, 1_000_000, 32, 256, 256)
    spec_swa_est = [LayerSpec("swa", window_size=32)] * 2 + [LayerSpec("full")] * 2
    est_swa  = estimate_vram_spec(spec_swa_est, 1_000_000, 32, 256, 256)
    assert est_swa["total_gb"] < est_full["total_gb"], \
        "SWA spec should use less VRAM than all-full spec"
    # ── Phase-6: custom aliases ───────────────────────────────────────────────
    spec_alias = spec_to_dict_list([LayerSpec("full"), LayerSpec("full")])
    for alias in ("custom", "hetero", "spec"):
        m = create_model({"arch": alias, **BASE, "layer_specs": spec_alias})
        assert isinstance(m, HeterogeneousGPT)
        del m
    print("[verify] all Phase-6 checks passed.")
    # ── Muon optimizer ────────────────────────────────────────────────────────
    _test_model = create_model({"arch": "gpt2ish_v2", **BASE})
    opt = make_optimizer(_test_model, optimizer_type="muon", lr=3e-4)
    assert opt is not None
    _xb = torch.zeros(2, 16, dtype=torch.long)
    _yb = torch.zeros(2, dtype=torch.long)
    _test_model.train()
    opt.zero_grad(set_to_none=True)
    raw = _test_model(_xb)
    logits = raw[0][:, -1] if isinstance(raw, (tuple, list)) else raw
    loss = F.cross_entropy(logits, _yb)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    del _test_model, opt, raw, logits, loss
    # ── WSD schedule boundary conditions ─────────────────────────────────────
    assert _wsd_schedule(0,   100, 900, 1000) == 0.0
    assert _wsd_schedule(100, 100, 900, 1000) == 1.0
    assert _wsd_schedule(999, 100, 900, 1000) > 0.0
    assert _wsd_schedule(999, 100, 900, 1000) <= 1.0
    # ── Phase-5: grad_checkpoint smoke test ──────────────────────────────────
    m_gc = create_model({"arch": "gpt2ish_v2", **BASE, "grad_checkpoint": True})
    with torch.no_grad():  # no_grad → checkpointing disabled (correct behaviour)
        out_gc = m_gc(_x)
    assert out_gc.shape == (2, 100), f"grad_checkpoint model shape: {out_gc.shape}"
    del m_gc, out_gc
    # ── Phase-5: hardware utilities ───────────────────────────────────────────
    info = gpu_info()   # must not raise
    _ = vram_free_gb()
    est = estimate_vram_gb(1_000_000, 32, 256, 4, 256, precision="bf16",
                            use_grad_ckpt=False, optimizer="adamw")
    assert est > 0, "estimate_vram_gb returned non-positive value"
    est_gc = estimate_vram_gb(1_000_000, 32, 256, 4, 256, precision="bf16",
                               use_grad_ckpt=True, optimizer="adamw")
    assert est_gc < est, "grad_ckpt should reduce VRAM estimate"
    # ── Phase-5: pick_device MPS/CPU fallback (no CUDA needed) ───────────────
    cpu_dev = pick_device("cpu")
    assert cpu_dev == "cpu"
    auto_dev = pick_device("auto")
    assert auto_dev in ("cuda", "mps", "cpu")
    # ── Phase-5: Windows num_workers=0 check ─────────────────────────────────
    tiny_ds = torch.utils.data.TensorDataset(torch.zeros(4, 16, dtype=torch.long),
                                              torch.zeros(4, dtype=torch.long))
    loader = make_loader(tiny_ds, batch_size=2, device="cpu", shuffle=False)
    assert loader.num_workers == 0, "CPU loader should use 0 workers"
    batches = list(loader)
    assert len(batches) == 2
    print("[verify] all Phase-5 and hardware checks passed.")
    print("[verify] ✓ All checks passed — Phase 1–6 complete.")
if __name__ == "__main__":
    args = parse_args()
    if getattr(args, "verify_only", False):
        verify_core_functions()
        raise SystemExit(0)
    if not getattr(args, "skip_verify", False):
        verify_core_functions()
    run_from_args(args)