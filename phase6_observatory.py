"""
phase6_observatory.py  –  Neural Observatory Backend
Improved version: robust hooks, compact/on-demand payloads,
all model types supported, LLM-ready text export.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import textwrap
import threading
import time
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import traceback
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Payload size limits ────────────────────────────────────────────────────────
MAX_TOKENS_HEATMAP = 64    # max tokens passed into attention re-computation
MAX_HEADS_PAYLOAD  = 16    # heads returned in the bulk observation payload
MAX_DIM_STATS      = 512   # dimensions reported for dead-neuron analysis
MAX_TRAINING_PTS   = 5000  # ring-buffer size for training metrics
NEAR_ZERO_THRESH   = 1e-4


# ─── Module loader ────────────────────────────────────────────────────────────

def load_phase_module(module_path: str):
    module_path = str(Path(module_path).resolve())
    spec = importlib.util.spec_from_file_location("phase6_module", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import module from {module_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["phase6_module"] = mod
    spec.loader.exec_module(mod)
    return mod


# ─── Training metrics ring buffer ─────────────────────────────────────────────

class TrainingMetricsStore:
    def __init__(self, max_points: int = MAX_TRAINING_PTS):
        self.max_points = int(max_points)
        self.lock = threading.Lock()
        self.metrics: List[Dict[str, Any]] = []

    def append(self, item: Dict[str, Any]) -> None:
        with self.lock:
            self.metrics.append(item)
            if len(self.metrics) > self.max_points:
                self.metrics = self.metrics[-self.max_points:]

    def export(self) -> Dict[str, Any]:
        with self.lock:
            return {"count": len(self.metrics), "metrics": list(self.metrics)}


# ─── Observation store (summary + per-layer detail) ───────────────────────────

class ObservationStore:
    """Holds the most-recent observation as compact summary + per-layer blobs."""

    def __init__(self):
        self._lock = threading.Lock()
        self._summary: Optional[Dict[str, Any]] = None
        self._layer_details: List[Dict[str, Any]] = []

    def set(self, summary: Dict[str, Any], layer_details: List[Dict[str, Any]]) -> None:
        with self._lock:
            self._summary = summary
            self._layer_details = layer_details

    def get_summary(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._summary

    def get_layer_detail(self, idx: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            if 0 <= idx < len(self._layer_details):
                return self._layer_details[idx]
            return None

    def get_full(self) -> Optional[Dict[str, Any]]:
        """Returns summary merged with compact layer list (no heavy heatmaps)."""
        with self._lock:
            if self._summary is None:
                return None
            return dict(self._summary)


# ─── Tokenizer adapter ────────────────────────────────────────────────────────

class Phase6TokenizerAdapter:
    def __init__(
        self,
        phase_mod,
        stoi: Dict[str, int],
        itos: List[str],
        cfg: Dict[str, Any],
        tokenizer_json: Optional[str] = None,
    ):
        self.phase_mod = phase_mod
        self.stoi = stoi
        self.itos = itos
        self.cfg = cfg
        self.seq_len = int(cfg.get("seq_len", 256))
        self.tokenizer_json = tokenizer_json
        self.bpe = None
        if tokenizer_json:
            try:
                from tokenizers import Tokenizer
                self.bpe = Tokenizer.from_file(str(tokenizer_json))
            except Exception:
                self.bpe = None

    def encode(self, text: str) -> torch.Tensor:
        if self.bpe is not None:
            ids = self.bpe.encode(text.strip()).ids
            pad_id = self.stoi.get("<PAD>", 0)
            if len(ids) >= self.seq_len:
                ids = ids[-self.seq_len:]
            else:
                ids = [pad_id] * (self.seq_len - len(ids)) + ids
            return torch.tensor(ids, dtype=torch.long)
        if hasattr(self.phase_mod, "encode_ctx"):
            try:
                out = self.phase_mod.encode_ctx(text, self.stoi, self.seq_len)
                if isinstance(out, torch.Tensor):
                    return out.to(dtype=torch.long)
                return torch.tensor(list(out), dtype=torch.long)
            except Exception:
                pass
        pad_id = self.stoi.get("<PAD>", 0)
        unk_id = self.stoi.get("<UNK>", 1)
        toks = text.strip().split()
        ids = [self.stoi.get(t, unk_id) for t in toks]
        if len(ids) >= self.seq_len:
            ids = ids[-self.seq_len:]
        else:
            ids = [pad_id] * (self.seq_len - len(ids)) + ids
        return torch.tensor(ids, dtype=torch.long)

    def decode_visible(self, ids: List[int]) -> List[str]:
        out = []
        for i in ids:
            if 0 <= i < len(self.itos):
                tok = self.itos[i]
                out.append(tok if tok else f"<{i}>")
            else:
                out.append(f"<{i}>")
        return out


# ─── Per-layer capture container ──────────────────────────────────────────────

class LayerCapture:
    __slots__ = (
        "pre_norm", "attn_input", "attn_output",
        "mlp_input", "mlp_output", "block_output", "meta",
    )

    def __init__(self):
        self.pre_norm:     Optional[torch.Tensor] = None
        self.attn_input:   Optional[torch.Tensor] = None
        self.attn_output:  Optional[torch.Tensor] = None
        self.mlp_input:    Optional[torch.Tensor] = None
        self.mlp_output:   Optional[torch.Tensor] = None
        self.block_output: Optional[torch.Tensor] = None
        self.meta:         Dict[str, Any] = {}

    def clear(self) -> None:
        for slot in self.__slots__:
            if slot != "meta":
                setattr(self, slot, None)
        self.meta = {}


# ─── Main observatory class ───────────────────────────────────────────────────

class TransformerObservatory:
    def __init__(
        self,
        model: nn.Module,
        phase_mod,
        stoi: Dict[str, int],
        itos: List[str],
        cfg: Dict[str, Any],
        device: str = "cpu",
        tokenizer_json: Optional[str] = None,
    ):
        self.model = model
        self.phase_mod = phase_mod
        self.stoi = stoi
        self.itos = itos
        self.cfg = cfg
        self.device = device
        self.tokenizer = Phase6TokenizerAdapter(
            phase_mod, stoi, itos, cfg, tokenizer_json=tokenizer_json
        )
        self.training_store = TrainingMetricsStore()
        self._obs_store = ObservationStore()
        self._hooks: List[Any] = []
        self._captures: List[LayerCapture] = []
        self._model_info = self._detect_model_info()
        self._install_hooks()

    # ── Model detection ───────────────────────────────────────────────────────

    def _get_model_blocks(self):
        blocks_attr = getattr(self.model, "blocks", None)

        if isinstance(blocks_attr, (nn.ModuleList, list, tuple)):
            return blocks_attr

        if callable(blocks_attr):
            try:
                out = blocks_attr()
                if isinstance(out, (nn.ModuleList, list, tuple)):
                    return out
            except Exception:
                pass

        if hasattr(self.model, "enc"):
            enc_layers = getattr(self.model.enc, "layers", None)
            if isinstance(enc_layers, (nn.ModuleList, list, tuple)):
                return enc_layers

        return None

    def _detect_model_info(self) -> Dict[str, Any]:
        cls = type(self.model).__name__
        blocks = self._get_model_blocks()
        n_layers = len(blocks) if blocks is not None else 0
        return {
            "class": cls,
            "n_layers": n_layers,
            "has_layer_specs": hasattr(self.model, "layer_specs"),
            "has_run_blocks": hasattr(self.model, "_run_blocks"),
            "is_heterogeneous": cls == "HeterogeneousGPT",
            "has_blocks": blocks is not None,
        }

    # ── Hook installation ─────────────────────────────────────────────────────

    # Progress callback set transiently during observe_text()
    _active_progress_cb = None

    def _install_hooks(self) -> None:
        blocks = self._get_model_blocks()

        if blocks is None:
            raise RuntimeError(f"Model '{type(self.model).__name__}' does not expose transformer blocks.")

        self._captures = [LayerCapture() for _ in range(len(blocks))]
    

        for layer_idx, block in enumerate(blocks):
            self._attach_block_hooks(layer_idx, block)

    def _attach_block_hooks(self, layer_idx: int, block: nn.Module) -> None:
        """Attach all hooks for one block. Handles cross-PyTorch-version differences."""

        # Block pre-hook: capture residual stream entering the block
        def _block_pre(mod, args, kwargs, layer_idx=layer_idx):
            x = args[0] if args else None
            if isinstance(x, torch.Tensor):
                self._captures[layer_idx].pre_norm = x.detach().float().cpu()

        # Try with_kwargs=True (PyTorch >= 2.0) then fall back
        try:
            h = block.register_forward_pre_hook(_block_pre, with_kwargs=True)
        except TypeError:
            h = block.register_forward_pre_hook(_block_pre)
        self._hooks.append(h)

        # norm1 output → attn input
        if hasattr(block, "norm1"):
            def _norm1(mod, args, out, layer_idx=layer_idx):
                if isinstance(out, torch.Tensor):
                    self._captures[layer_idx].attn_input = out.detach().float().cpu()
            self._hooks.append(block.norm1.register_forward_hook(_norm1))

        if hasattr(block, "self_attn"):
            def _attn(mod, args, out, layer_idx=layer_idx):
                result = out[0] if isinstance(out, tuple) else out
                if isinstance(result, torch.Tensor):
                    self._captures[layer_idx].attn_output = result.detach().float().cpu()
                self._captures[layer_idx].meta["attn_class"] = type(mod).__name__
            self._hooks.append(block.self_attn.register_forward_hook(_attn))

        # attention output
        if hasattr(block, "attn"):
            def _attn(mod, args, out, layer_idx=layer_idx):
                result = out[0] if isinstance(out, tuple) else out
                if isinstance(result, torch.Tensor):
                    self._captures[layer_idx].attn_output = result.detach().float().cpu()
                self._captures[layer_idx].meta["attn_class"] = type(mod).__name__
                for attr in ("window_size", "n_heads", "n_kv_heads",
                             "kv_latent_dim", "rope_head_dim"):
                    val = getattr(mod, attr, None)
                    if val is not None:
                        self._captures[layer_idx].meta[attr] = val
            self._hooks.append(block.attn.register_forward_hook(_attn))

        # norm2 output → mlp input
        if hasattr(block, "norm2"):
           
            def _norm2(mod, args, out, layer_idx=layer_idx):
                if isinstance(out, torch.Tensor):
                    self._captures[layer_idx].mlp_input = out.detach().float().cpu()
            self._hooks.append(block.norm2.register_forward_hook(_norm2))

        # mlp output
        if hasattr(block, "mlp"):
            def _mlp(mod, args, out, layer_idx=layer_idx):
                if isinstance(out, torch.Tensor):
                    self._captures[layer_idx].mlp_output = out.detach().float().cpu()
                    self._captures[layer_idx].meta["mlp_class"] = type(mod).__name__
            self._hooks.append(block.mlp.register_forward_hook(_mlp))

        if hasattr(block, "linear2"):
            def _mlp(mod, args, out, layer_idx=layer_idx):
                if isinstance(out, torch.Tensor):
                    self._captures[layer_idx].mlp_output = out.detach().float().cpu()
                    self._captures[layer_idx].meta["mlp_class"] = type(mod).__name__
            self._hooks.append(block.linear2.register_forward_hook(_mlp))
        # Block output
        def _block_out(mod, args, out, layer_idx=layer_idx):
            result = out[0] if isinstance(out, tuple) else out
            if isinstance(result, torch.Tensor):
                self._captures[layer_idx].block_output = result.detach().float().cpu()
            # Emit forward-pass progress via any registered callback
            cb = self._active_progress_cb
            if cb is not None:
                n = max(len(self._captures), 1)
                overall = 10 + int(layer_idx / n * 48)
                step    = int(layer_idx / n * 100)
                try:
                    cb(overall, step, f"Forward pass: layer {layer_idx + 1}/{n}")
                except Exception:
                    pass
        self._hooks.append(block.register_forward_hook(_block_out))

    def close(self) -> None:
        for h in self._hooks:
            try:
                h.remove()
            except Exception:
                pass
        self._hooks = []

    # ── Tensor statistics helpers ──────────────────────────────────────────────

    @staticmethod
    def _tensor_stats(x: Optional[torch.Tensor]) -> Dict[str, Any]:
        if x is None:
            return {"available": False}
        x = x.float()
        flat = x.reshape(-1)
        if flat.numel() == 0:
            return {"available": False}
        near_zero = (flat.abs() < NEAR_ZERO_THRESH).float().mean().item()
        return {
            "available": True,
            "mean": round(float(flat.mean()), 6),
            "std":  round(float(flat.std(unbiased=False)), 6),
            "min":  round(float(flat.min()), 6),
            "max":  round(float(flat.max()), 6),
            "near_zero_frac": round(float(near_zero), 6),
        }

    @staticmethod
    def _per_dim_deadness(x: Optional[torch.Tensor]) -> Dict[str, Any]:
        if x is None or x.ndim < 2:
            return {"dead_frac": 0.0, "per_dim_abs_mean": [], "per_dim_std": [], "dead_indices": []}
        mat = x.reshape(-1, x.shape[-1]).float()
        abs_mean = mat.abs().mean(dim=0)
        std = mat.std(dim=0, unbiased=False)
        dead_mask = (abs_mean < NEAR_ZERO_THRESH) | (std < NEAR_ZERO_THRESH)
        n = min(MAX_DIM_STATS, abs_mean.shape[0])
        dead_idx = torch.nonzero(dead_mask, as_tuple=False).flatten()[:256].tolist()
        return {
            "dead_frac":       round(float(dead_mask.float().mean()), 6),
            "per_dim_abs_mean": abs_mean[:n].tolist(),
            "per_dim_std":      std[:n].tolist(),
            "dead_indices":     dead_idx,
            "n_dead":           int(dead_mask.sum().item()),
            "n_total":          int(dead_mask.numel()),
        }

    @staticmethod
    def _topk_probs(logits: torch.Tensor, itos: List[str], k: int = 8) -> List[Dict[str, Any]]:
        probs = logits.float().softmax(dim=-1)
        vals, idx = torch.topk(probs, k=min(k, probs.shape[-1]))
        return [
            {
                "token": itos[int(i)] if 0 <= int(i) < len(itos) else f"<{int(i)}>",
                "id":    int(i),
                "prob":  round(float(p), 6),
            }
            for p, i in zip(vals.tolist(), idx.tolist())
        ]

    @staticmethod
    def _project_tokens(hidden: torch.Tensor) -> Dict[str, Any]:
        x = hidden.float()
        x = x - x.mean(dim=0, keepdim=True)
        if x.shape[0] < 2 or x.shape[1] < 2:
            return {"coords": [[0.0, 0.0]] * x.shape[0], "explained_var": [0.0, 0.0, 0.0]}
        try:
            q = min(2, x.shape[0], x.shape[1])
            U, S, V = torch.pca_lowrank(x, q=q)
            coords = (x @ V[:, :2]).tolist()
            total = max((x ** 2).sum().item(), 1e-12)
            ss = (S ** 2).sum().item()
            f1 = float(S[0] ** 2 / max(ss, 1e-12)) if S.numel() >= 1 else 0.0
            f2 = float(S[1] ** 2 / max(ss, 1e-12)) if S.numel() >= 2 else 0.0
            return {"coords": coords, "explained_var": [f1, f2, float((S[:2]**2).sum() / max(total, 1e-12))]}
        except Exception:
            return {"coords": [[0.0, 0.0]] * x.shape[0], "explained_var": [0.0, 0.0, 0.0]}

    @staticmethod
    def _pairwise_distances(hidden: torch.Tensor) -> List[List[float]]:
        x = hidden.float()
        d = torch.cdist(x, x, p=2)
        return [[round(v, 4) for v in row] for row in d.tolist()]

    # ── Attention computation ──────────────────────────────────────────────────

    def _compute_standard_attention(
        self, attn_mod: nn.Module, x: torch.Tensor
    ) -> Tuple[Optional[torch.Tensor], Dict[str, Any]]:
        """Re-compute attention weights from the captured pre-norm input.
        x: (1, T, D) on CPU. Returns (attn_weights: (1, H, T, T), meta)."""
        if isinstance(attn_mod, nn.MultiheadAttention):
            device = next(attn_mod.parameters()).device
            x = x.to(device)
            inp = x if getattr(attn_mod, "batch_first", False) else x.transpose(0, 1)
            _, w = attn_mod(inp, inp, inp, need_weights=True, average_attn_weights=False)
            if w is not None:
                if w.dim() == 3:
                    w = w.unsqueeze(0)
                return w.detach().float().cpu(), {"attention_family": "full", "n_heads": attn_mod.num_heads}
            return None, {"error": "weights None", "attention_family": "full"}
        device = next(attn_mod.parameters()).device
        x = x.to(device)
        B, T, D = x.shape
        n_heads    = int(getattr(attn_mod, "n_heads", 1))
        n_kv_heads = int(getattr(attn_mod, "n_kv_heads", n_heads))
        head_dim   = D // n_heads
        kv_dim     = getattr(attn_mod, "kv_dim", head_dim)
        window     = getattr(attn_mod, "window_size", None)
        q = attn_mod.q_proj(x).view(B, T, n_heads,    head_dim).transpose(1, 2)
        k = attn_mod.k_proj(x).view(B, T, n_kv_heads, kv_dim  ).transpose(1, 2)
        v = attn_mod.v_proj(x).view(B, T, n_kv_heads, kv_dim  ).transpose(1, 2)

        cos, sin = attn_mod.rope.get(k, seq_len=T)
        apply_rope = getattr(self.phase_mod, "apply_rope", None)
        if apply_rope is not None:
            rope_out = apply_rope(q, k, cos, sin)
            if isinstance(rope_out, (tuple, list)):
                if len(rope_out) >= 2:
                    q, k = rope_out[0], rope_out[1]
                else:
                    raise RuntimeError(f"apply_rope returned too few values: {len(rope_out)}")
            else:
                raise RuntimeError(f"apply_rope returned non-sequence: {type(rope_out).__name__}")
            if n_kv_heads != n_heads:
                repeat = n_heads // n_kv_heads
                k = k.repeat_interleave(repeat, dim=1)
                v = v.repeat_interleave(repeat, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
        causal = torch.ones(T, T, device=device, dtype=torch.bool).tril()
        if window is not None:
            too_old = torch.ones(T, T, device=device, dtype=torch.bool).tril(-(int(window) + 1))
        causal = causal & ~too_old
        scores = scores.masked_fill(~causal.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = scores.softmax(dim=-1)

        family = "swa" if window else ("gqa" if n_kv_heads != n_heads else "full")
        meta = {
            "attention_family": family,
            "window_size": window,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
        }
        
        return attn.detach().float().cpu(), meta


    def _apply_rope_4d(self, x, cos, sin):
        rotate_half = getattr(self.phase_mod, "_rotate_half", None)
        if rotate_half is None:
            # fallback
            def rotate_half(t):
                x1, x2 = t[..., :t.shape[-1]//2], t[..., t.shape[-1]//2:]
                return torch.cat((-x2, x1), dim=-1)
        cos_ = cos[None, None]
        sin_ = sin[None, None]
        return (x * cos_) + (rotate_half(x) * sin_)

    def _compute_mla_attention(
        self, attn_mod: nn.Module, x: torch.Tensor
    ) -> Tuple[Optional[torch.Tensor], Dict[str, Any]]:
        try:
            device = next(attn_mod.parameters()).device
            x = x.to(device)
            B, T, _ = x.shape
            c_kv = attn_mod.W_DKV(x)
            k_r  = attn_mod.W_KR(x)
            c_q  = attn_mod.W_DQ(x)
            q_cont = attn_mod.W_UQ(c_q).view(B, T, attn_mod.n_heads, attn_mod.head_dim).transpose(1, 2)
            q_r    = attn_mod.W_QR(x).view(B, T, attn_mod.n_heads, attn_mod.rope_head_dim).transpose(1, 2)
            cos, sin = attn_mod.rope.get(k_r, seq_len=T)
            q_r    = self._apply_rope_4d(q_r, cos, sin)
            k_cont = attn_mod.W_UK(c_kv).view(B, T, attn_mod.n_heads, attn_mod.head_dim).transpose(1, 2)
            v      = attn_mod.W_UV(c_kv).view(B, T, attn_mod.n_heads, attn_mod.head_dim).transpose(1, 2)
            k_r_4d = k_r[:, None, :, :]
            k_r_rot = self._apply_rope_4d(k_r_4d, cos, sin).expand(-1, attn_mod.n_heads, -1, -1)
            Q = torch.cat([q_cont, q_r],    dim=-1)
            K = torch.cat([k_cont, k_r_rot], dim=-1)
            scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(Q.shape[-1])
            causal = torch.ones(T, T, device=device, dtype=torch.bool).tril()
            scores = scores.masked_fill(~causal.unsqueeze(0).unsqueeze(0), float("-inf"))
            attn = scores.softmax(dim=-1)
            meta = {
                "attention_family": "mla",
                "n_heads": int(attn_mod.n_heads),
                "kv_latent_dim": int(attn_mod.kv_latent_dim),
                "rope_head_dim": int(attn_mod.rope_head_dim),
            }
            return attn.detach().float().cpu(), meta
        except Exception as e:
            return None, {"error": str(e), "attention_family": "mla"}

    def _compute_moe_stats(self, mlp_mod: nn.Module, x: torch.Tensor) -> Optional[Dict[str, Any]]:
        try:
            device = next(mlp_mod.parameters()).device
            x = x.to(device)
            B, T, D = x.shape
            xf = x.reshape(B * T, D)
            scores = mlp_mod.router(xf)
            routing_scores = scores + mlp_mod.router_bias.unsqueeze(0)
            _, topk_idx = routing_scores.topk(mlp_mod.n_active, dim=-1)
            topk_weights = F.softmax(scores.gather(1, topk_idx), dim=-1)
            counts = torch.bincount(topk_idx.reshape(-1), minlength=mlp_mod.n_experts).float()
            counts = counts / max(1.0, counts.sum().item())
            entropy = float((-(counts * counts.clamp_min(1e-9).log()).sum()).item())
            bias = mlp_mod.router_bias.detach().float().cpu().tolist()
            return {
                "n_experts": int(mlp_mod.n_experts),
                "n_active":  int(mlp_mod.n_active),
                "router_bias": [round(b, 6) for b in bias],
                "expert_fraction": [round(f, 6) for f in counts.tolist()],
                "mean_weight": [round(w, 6) for w in topk_weights.mean(dim=0).tolist()],
                "routing_entropy": round(entropy, 6),
                "topk_example": topk_idx[:min(16, topk_idx.shape[0])].cpu().tolist(),
            }
        except Exception:
            return None

    # ── Layer spec helpers ────────────────────────────────────────────────────

    def _layer_specs_payload(self) -> List[Dict[str, Any]]:
        specs = getattr(self.model, "layer_specs", None)
        if specs is None:
            out = []
            blocks = self._get_model_blocks() or []
            for blk in blocks:
                # Check multiple naming conventions for attention
                attn = getattr(blk, "attn", None) or getattr(blk, "self_attn", None) or getattr(blk, "attention", None)
                # Check multiple naming conventions for MLP
                mlp = getattr(blk, "mlp", None) or getattr(blk, "ffn", None) or getattr(blk, "feed_forward", None)
                # Get window size if it exists
                window_size = None
                if attn is not None:
                    window_size = getattr(attn, "window_size", None)
                
                # Classify attention type by inspecting class name patterns
                attn_name = "unknown"
                if attn is not None:
                    class_name = type(attn).__name__.lower()
                    if "mla" in class_name or "multilatent" in class_name:
                        attn_name = "mla"
                    elif "gqa" in class_name or "grouped" in class_name:
                        attn_name = "gqa"
                    elif "swa" in class_name or "sliding" in class_name or (window_size is not None):
                        attn_name = "swa"
                    elif "multihead" in class_name or "standard" in class_name or "full" in class_name:
                        attn_name = "full"
                    else:
                        attn_name = class_name[:4]  # Use first 4 chars of class name
                
                # Classify MLP type by inspecting class name patterns
                mlp_name = "unknown"
                if mlp is not None:
                    class_name = type(mlp).__name__.lower()
                    if "moe" in class_name:
                        mlp_name = "moe"
                    elif "deepseek" in class_name:
                        mlp_name = "dsk"
                    else:
                        mlp_name = class_name[:4]  # Use first 4 chars of class name
                out.append({
                    "attn_type":   attn_name,
                    "ffn_type":    mlp_name,
                    "window_size": window_size,
                })
            return out
        out = []
        for s in specs:
            out.append(asdict(s) if is_dataclass(s) else dict(s))
        return out

    def _cfg_summary(self) -> Dict[str, Any]:
        blocks = self._get_model_blocks() or []
        n_layers = getattr(self.model, "n_layers", len(blocks))
        return {
            "arch":       self.cfg.get("arch"),
            "seq_len":    self.cfg.get("seq_len"),
            "d_model":    self.cfg.get("d_model"),
            "n_heads":    self.cfg.get("n_heads"),
            "n_layers":   n_layers,
            "vocab_size": len(self.itos),
            "device":     self.device,
            "model_class": self._model_info["class"],
        }

    # ── Final logits helper ───────────────────────────────────────────────────

    def _compute_final_logits(
        self, norm_f, lm_head, ids: torch.Tensor
    ) -> torch.Tensor:
        """Extract final logits without an extra full forward pass."""
        last_cap = self._captures[-1] if self._captures else None
        if last_cap is not None and last_cap.block_output is not None and lm_head is not None:
            try:
                hidden = last_cap.block_output.to(self.device)
                if norm_f is not None:
                    norm_out = norm_f(hidden)
                    normed = norm_out[0] if isinstance(norm_out, tuple) else norm_out
                else:
                    normed = hidden
                
                # Get last token
                last_hidden = normed[:, -1, :] if normed.dim() == 3 else normed[-1, :]
                head_out = lm_head(last_hidden.unsqueeze(0) if last_hidden.dim() == 1 else last_hidden)
                logits = head_out[0] if isinstance(head_out, tuple) else head_out
                
                # Ensure we return (vocab_size,) shape
                if logits.dim() == 2:
                    logits = logits[0] if logits.size(0) == 1 else logits[-1]
                return logits.detach().cpu()
            except Exception:
                pass
        # Fallback: re-run forward (expensive but correct)
        try:
            with torch.no_grad():
                raw = self.model(ids)
            logits = raw[0] if isinstance(raw, (tuple, list)) else raw
            if logits.dim() == 3:
                logits = logits[0, -1, :] if logits.size(0) == 1 else logits[-1, :, :]
            if logits.dim() == 1:
                return logits.detach().cpu()
            return logits[0].detach().cpu() if logits.dim() == 2 else logits.detach().cpu()
        except Exception:
            return torch.zeros(len(self.itos))

    # ── Build per-layer data ──────────────────────────────────────────────────

    def _build_layer_data(
        self,
        idx: int,
        blk: nn.Module,
        cap: LayerCapture,
        spec: Dict[str, Any],
        vis_tokens: List[str],
        norm_f,
        lm_head,
        topk: int,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Returns (compact_summary, full_detail).
        summary  – goes into the bulk observation payload (no large arrays)
        detail   – served on-demand via /api/layer/<idx>
        """
        # Extract first batch element if needed
        hidden     = cap.block_output[0] if cap.block_output is not None and cap.block_output.dim() == 3 else cap.block_output
        attn_input = cap.attn_input[0] if cap.attn_input is not None and cap.attn_input.dim() == 3 else cap.attn_input
        mlp_input = cap.mlp_input[0] if cap.mlp_input is not None and cap.mlp_input.dim() == 3 else cap.mlp_input

        # Attention weights (computed once, stored in detail)
        attn_map, attn_meta = None, {}
        if attn_input is not None:
            attn_module = None
            # Check multiple naming conventions
            if hasattr(blk, "attn"):
                attn_module = blk.attn
            elif hasattr(blk, "self_attn"):
                attn_module = blk.self_attn
            elif hasattr(blk, "attention"):
                attn_module = blk.attention
            if attn_module is not None:
                attn_cls = type(attn_module).__name__
                if attn_cls == "MLAttention":
                    attn_map, attn_meta = self._compute_mla_attention(attn_module, attn_input)
                else:
                    attn_map, attn_meta = self._compute_standard_attention(attn_module, attn_input)

        # Merge attn meta from hook captures
        for k, v in cap.meta.items():
            attn_meta.setdefault(k, v)

        # MoE stats
        moe = None
        if type(getattr(blk, "mlp", None)).__name__ == "DeepSeekMoEFFN" and mlp_input is not None:
            moe = self._compute_moe_stats(blk.mlp, mlp_input)

        # Per-layer top predictions
        layer_topk = []
        if hidden is not None and lm_head is not None:
            try:
                # Ensure hidden is on device and has correct shape
                h = hidden.to(self.device)
                orig_shape = h.shape
                if h.dim() == 2:  # (seq_len, d_model)
                    h = h.unsqueeze(0)  # (1, seq_len, d_model)
                
                # Try: apply norm_f if available, otherwise use hidden directly
                if norm_f is not None:
                    norm_out = norm_f(h)
                    normed = norm_out[0] if isinstance(norm_out, tuple) else norm_out
                else:
                    normed = h  # Use hidden directly if no norm layer
                    
                # Apply lm_head to last token
                # normed shape: (1, seq_len, d_model) or (batch, seq_len, d_model)
                if normed.dim() == 3:
                    last_hidden = normed[..., -1, :].squeeze(0)  # Should be (d_model,)
                else:
                    last_hidden = normed[-1, :] if normed.dim() == 2 else normed
                    
                # Get logits - handle both tuple and tensor returns
                if last_hidden.dim() == 1:
                    last_hidden_batch = last_hidden.unsqueeze(0)  # (1, d_model)
                else:
                    last_hidden_batch = last_hidden
                
                head_out = lm_head(last_hidden_batch)
                logits = head_out[0] if isinstance(head_out, tuple) else head_out
                    
                    # Extract final logits properly
                if logits.dim() == 3:  # (batch, seq_len, vocab)
                    logits = logits[-1]  # Take last seq
                if logits.dim() == 2:  # (batch, vocab)
                    logits = logits[0] if logits.size(0) == 1 else logits[-1]
                
                # Now logits should be (vocab_size,)
                layer_topk = self._topk_probs(logits.detach().cpu(), self.itos, k=topk)
            except Exception:
                pass

        # Dead-neuron stats
        dead = self._per_dim_deadness(hidden)

        # Hidden-state stats
        h_stats = self._tensor_stats(hidden)
        attn_stats = self._tensor_stats(cap.attn_output)
        mlp_stats = self._tensor_stats(cap.mlp_output)

        # Compact summary (no large arrays)
        summary = {
            "layer_index":     idx,
            "spec":            spec,
            "attn_meta":       attn_meta,
            "hidden_stats":    h_stats,
            "attn_stats":      attn_stats,
            "mlp_stats":       mlp_stats,
            "dead_frac":       dead["dead_frac"],
            "n_dead":          dead.get("n_dead", 0),
            "n_total":         dead.get("n_total", 0),
            "moe":             moe,
            "top_predictions": layer_topk,
        }

        # Semantic projection and distances (light enough for summary)
        if hidden is not None:
            h2d = hidden[0] if hidden.dim() == 3 else hidden
            last_h = h2d[-len(vis_tokens):]
            summary["semantic_projection"] = self._project_tokens(last_h)
            if len(vis_tokens) <= 48:
                summary["semantic_distances"] = self._pairwise_distances(last_h)

        # Full detail: includes heatmaps, per-dim arrays
        n_heads_total = int(attn_meta.get("n_heads", 1))
        n_heads_out   = min(n_heads_total, MAX_HEADS_PAYLOAD)

        avg_heatmap = []
        head_heatmaps = []
        if attn_map is not None:
            # attn_map: (1, H, T, T) or (H, T, T)
            am = attn_map[0] if attn_map.dim() == 4 else attn_map
            avg_heatmap  = [[round(v, 5) for v in row] for row in am.mean(dim=0).tolist()]
            head_heatmaps = [
                [[round(v, 5) for v in row] for row in am[h].tolist()]
                for h in range(min(n_heads_out, am.shape[0]))
            ]

        detail = {
            **summary,
            "attn_heatmap":   avg_heatmap,
            "head_heatmaps":  head_heatmaps,
            "dead_neurons":   dead,
        }

        return summary, detail

    # ── Main observation entry point ──────────────────────────────────────────

    @torch.no_grad()
    def observe_text(self, text: str, topk: int = 8, progress_cb=None) -> Dict[str, Any]:
        """
        Run a single forward pass, capture activations, build and store payloads.
        Returns the compact summary dict (safe to broadcast via Socket.IO).
        progress_cb(overall_pct, step_pct, step_name) is called at key stages.
        """
        def _prog(overall, step, name):
            if progress_cb:
                try:
                    progress_cb(int(overall), int(step), name)
                except Exception:
                    pass

        self.model.eval()
        _prog(2, 0, "Tokenizing...")

        # Tokenize and truncate
        ids_full    = self.tokenizer.encode(text)
        if not isinstance(ids_full, torch.Tensor):
            ids_full = torch.tensor(list(ids_full), dtype=torch.long)
        pad_id      = self.stoi.get("<PAD>", 0)
        visible_ids = [int(i) for i in ids_full.tolist() if int(i) != pad_id]
        if not visible_ids:
            visible_ids = [self.stoi.get("<UNK>", 1)]
        visible_ids = visible_ids[-MAX_TOKENS_HEATMAP:]

        ids = torch.tensor(visible_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        _prog(8, 100, f"Tokenized {len(visible_ids)} tokens")

        # Clear previous captures
        for cap in self._captures:
            cap.clear()

        # Forward pass  -  triggers all hooks (hooks emit per-layer progress)
        _prog(10, 0, "Running forward pass...")
        self._active_progress_cb = progress_cb
        try:
            _ = self.model(ids)
        finally:
            self._active_progress_cb = None
        _prog(60, 100, "Forward pass complete")

        vis_tokens = self.tokenizer.decode_visible(visible_ids)

        # Embedding representation
        _prog(62, 0, "Computing embeddings...")
        try:
            hidden0 = self.model.drop(self.model.tok_emb(ids)).detach().float().cpu()[0]
        except Exception:
            hidden0 = None

        # Try multiple names for final norm and lm_head
        norm_f = None
        for attr_name in ["norm_f", "final_norm", "norm", "ln_f", "output_norm", "ln", "layer_norm", "norm_final"]:
            norm_f = getattr(self.model, attr_name, None)
            if norm_f is not None:
                break
        
        lm_head = None
        for attr_name in ["lm_head", "head", "output_head", "output_layer", "linear"]:
            lm_head = getattr(self.model, attr_name, None)
            if lm_head is not None:
                break

        # Final predictions
        _prog(64, 0, "Computing final predictions...")
        final_logits = self._compute_final_logits(norm_f, lm_head, ids)

        # Per-layer data
        layer_specs   = self._layer_specs_payload()
        layer_summaries = []
        layer_details   = []
        blocks = self._get_model_blocks() or []
        n_layers = len(blocks)

        blocks = self._get_model_blocks() or []
        for i, blk in enumerate(blocks):
            pct_overall = 66 + int(i / max(n_layers, 1) * 26)
            pct_step    = int(i / max(n_layers, 1) * 100)
            _prog(pct_overall, pct_step, f"Processing layer {i + 1}/{n_layers}")
            cap  = self._captures[i]
            spec = layer_specs[i] if i < len(layer_specs) else {}
            summary, detail = self._build_layer_data(
                i, blk, cap, spec, vis_tokens, norm_f, lm_head, topk
            )
            layer_summaries.append(summary)
            layer_details.append(detail)

        # Embedding-level stats
        _prog(93, 0, "Computing embedding statistics...")
        emb_dead     = self._per_dim_deadness(hidden0) if hidden0 is not None else {}
        emb_semantic = self._project_tokens(hidden0[-len(vis_tokens):]) if hidden0 is not None else {}
        # Add pairwise distances for embedding level
        if hidden0 is not None:
            h_emb = hidden0[-len(vis_tokens):]
            emb_semantic["pairwise_distances"] = self._pairwise_distances(h_emb)

        _prog(97, 50, "Building observation summary...")
        observation = {
            "text":                    text,
            "tokens":                  vis_tokens,
            "token_ids":               visible_ids,
            "timestamp":               time.time(),
            "cfg_summary":             self._cfg_summary(),
            "layer_specs":             layer_specs,
            "embedding_dead_neurons":  emb_dead,
            "embedding_semantic":      emb_semantic,
            "final_top_predictions":   self._topk_probs(final_logits, self.itos, k=topk),
            "layers":                  layer_summaries,
        }

        self._obs_store.set(observation, layer_details)
        _prog(100, 100, "Analysis complete")
        return observation

    # ── On-demand layer detail ─────────────────────────────────────────────────

    def get_layer_detail(self, idx: int) -> Optional[Dict[str, Any]]:
        return self._obs_store.get_layer_detail(idx)

    def get_observation_summary(self) -> Optional[Dict[str, Any]]:
        return self._obs_store.get_summary()

    # ── Training metrics export ────────────────────────────────────────────────

    def export_training_metrics_json(self, path: str) -> str:
        path = str(Path(path))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.training_store.export(), f, indent=2)
        return path

    # ── LLM text report ───────────────────────────────────────────────────────

    def export_analysis_text(self) -> str:
        """
        Generate a comprehensive, LLM-ready markdown report from the last observation.
        The report contains enough structured detail for an LLM to reason about
        the model's internal health and suggest improvements.
        """
        obs = self._obs_store.get_summary()
        if obs is None:
            return "# Neural Observatory\n\nNo observation has been made yet."

        cfg   = obs.get("cfg_summary", {})
        specs = obs.get("layer_specs", [])
        lyrs  = obs.get("layers", [])
        tokens= obs.get("tokens", [])
        final = obs.get("final_top_predictions", [])
        ts    = datetime.fromtimestamp(obs.get("timestamp", time.time())).strftime("%Y-%m-%d %H:%M:%S")

        n_params = sum(p.numel() for p in self.model.parameters())

        lines = [
            "# Neural Observatory Analysis Report",
            "",
            f"**Generated:** {ts}",
            f"**Model class:** {cfg.get('model_class', 'unknown')}  |  **Architecture:** {cfg.get('arch', '?')}",
            f"**Parameters:** {n_params:,}",
            f"**Device:** {cfg.get('device', '?')}",
            "",
            "---",
            "",
            "## Model Configuration",
            "",
            f"| Key | Value |",
            f"|-----|-------|",
            f"| Architecture | {cfg.get('arch', '?')} |",
            f"| Layers | {cfg.get('n_layers', '?')} |",
            f"| D_model | {cfg.get('d_model', '?')} |",
            f"| N_heads | {cfg.get('n_heads', '?')} |",
            f"| Sequence length | {cfg.get('seq_len', '?')} |",
            f"| Vocabulary size | {cfg.get('vocab_size', '?'):,} |" if isinstance(cfg.get('vocab_size'), int) else f"| Vocabulary size | {cfg.get('vocab_size', '?')} |",
            f"| Parameters | {n_params:,} |",
            "",
        ]

        # Layer stack table
        if specs:
            lines += [
                "### Layer Stack",
                "",
                "| Layer | Attention | FFN | Window | Notes |",
                "|-------|-----------|-----|--------|-------|",
            ]
            for i, s in enumerate(specs):
                at  = s.get("attn_type", "?")
                ft  = s.get("ffn_type",  "?")
                win = str(s.get("window_size", "-")) if s.get("window_size") else "-"
                notes = []
                if at == "mla":    notes.append("compressed KV")
                if at == "swa":    notes.append(f"local window")
                if ft == "moe":    notes.append("mixture-of-experts")
                lines.append(f"| {i} | {at} | {ft} | {win} | {', '.join(notes)} |")
            lines.append("")

        # Input analysis
        lines += [
            "---",
            "",
            "## Input Analysis",
            "",
            f"**Prompt:** `{obs.get('text', '')}`",
            "",
            f"**Tokens ({len(tokens)}):** " + " | ".join(f"`{t}`" for t in tokens[:32])
            + (" | ..." if len(tokens) > 32 else ""),
            "",
        ]

        # Final predictions
        if final:
            lines += [
                "## Final Model Predictions (Top 8)",
                "",
                "| Rank | Token | Probability |",
                "|------|-------|-------------|",
            ]
            for rank, p in enumerate(final, 1):
                if isinstance(p, dict):
                    tok = p.get("token", "")
                    prob = float(p.get("prob", 0.0)) if isinstance(p, dict) else (float(p[1]) if isinstance(p, (list, tuple)) and len(p) > 1 else 0.0)

                else:
                    tok = p[0] if len(p) > 0 else ""
                    prob = float(p[1]) if len(p) > 1 else 0.0
                bar = "#" * int(prob * 30)
                lines.append(f"| {rank} | `{tok}` | {prob:.4f} {bar} |")

        # Layer-by-layer
        lines += [
            "---",
            "",
            "## Layer-by-Layer Analysis",
            "",
        ]

        for ldata in lyrs:
            if not isinstance(ldata, dict):
                continue
            i     = ldata.get("layer_index", "?")
            spec  = ldata.get("spec", {})
            hs    = ldata.get("hidden_stats", {})
            attn  = ldata.get("attn_stats", {})
            mlp   = ldata.get("mlp_stats", {})
            am    = ldata.get("attn_meta", {})
            dead_frac = ldata.get("dead_frac", 0.0)
            moe   = ldata.get("moe")
            topk  = ldata.get("top_predictions", [])

            at_type = spec.get("attn_type") or am.get("attention_family", "?")
            ff_type = spec.get("ffn_type", "?")
            win     = spec.get("window_size") or am.get("window_size")

            # Status indicator
            if dead_frac > 0.4:
                status = "CRITICAL"
            elif dead_frac > 0.15:
                status = "WARN"
            else:
                status = "OK"

            lines += [
                f"### Layer {i}  [{at_type.upper()} + {ff_type.upper()}]  [{status}]",
                "",
            ]

            if hs.get("available"):
                lines += [
                    "**Hidden State Statistics**",
                    "",
                    f"| Stat | Value |",
                    f"|------|-------|",
                    f"| Mean | {hs['mean']:.6f} |",
                    f"| Std | {hs['std']:.6f} |",
                    f"| Min | {hs['min']:.6f} |",
                    f"| Max | {hs['max']:.6f} |",
                    f"| Near-zero fraction | {hs['near_zero_frac']:.4f} ({hs['near_zero_frac']*100:.1f}%) |",
                    "",
                ]

            lines += [
                f"**Dead Neuron Fraction:** {dead_frac:.4f} ({dead_frac*100:.1f}%)  "
                f"({ldata.get('n_dead', 0)} / {ldata.get('n_total', '?')} dimensions)",
                "",
            ]

            if attn.get("available"):
                lines += [
                    "**Attention Output Statistics**",
                    "",
                    f"- Mean: {attn['mean']:.6f}  |  Std: {attn['std']:.6f}  "
                    f"|  Near-zero: {attn['near_zero_frac']*100:.1f}%",
                    "",
                ]

            if mlp.get("available"):
                lines += [
                    "**MLP Output Statistics**",
                    "",
                    f"- Mean: {mlp['mean']:.6f}  |  Std: {mlp['std']:.6f}  "
                    f"|  Near-zero: {mlp['near_zero_frac']*100:.1f}%",
                    "",
                ]

            if win:
                lines.append(f"**SWA Window:** {win} tokens")
                lines.append("")

            if am:
                nh = am.get("n_heads", "?")
                nkv = am.get("n_kv_heads")
                kv_lat = am.get("kv_latent_dim")
                if nkv and nkv != nh:
                    lines.append(f"**GQA:** {nh} query heads, {nkv} KV heads (ratio {nh//nkv if isinstance(nkv,int) and nkv > 0 else '?'}x)")
                if kv_lat:
                    lines.append(f"**MLA KV latent dim:** {kv_lat}")
                lines.append("")

            if moe:
                ne = moe["n_experts"]
                na = moe["n_active"]
                ef = moe["expert_fraction"]
                max_load = max(ef) if ef else 0
                min_load = min(ef) if ef else 0
                imbalance = max_load - (1.0 / ne)
                lines += [
                    "**MoE Statistics**",
                    "",
                    f"| Metric | Value |",
                    f"|--------|-------|",
                    f"| Total experts | {ne} |",
                    f"| Active per token | {na} |",
                    f"| Routing entropy | {moe['routing_entropy']:.4f} |",
                    f"| Max expert load | {max_load:.4f} ({max_load*100:.1f}%) |",
                    f"| Min expert load | {min_load:.4f} ({min_load*100:.1f}%) |",
                    f"| Load imbalance vs ideal | {imbalance:+.4f} |",
                    "",
                    "Expert utilization: " + "  ".join(f"E{j}={f:.3f}" for j, f in enumerate(ef)),
                    "",
                ]

            if topk:
                t1 = topk[0] if topk else None
                tok1 = t1.get("token", "-") if isinstance(t1, dict) else (t1[0] if isinstance(t1, (list, tuple)) and len(t1) > 0 else "-")
                pr1 = float(t1.get("prob", 0.0)) if isinstance(t1, dict) else (float(t1[1]) if isinstance(t1, (list, tuple)) and len(t1) > 1 else 0.0)
                lines.append(f"**Top prediction at layer {i}:** `{tok1}` ({pr1*100:.1f}%)")
                lines.append("")

        # Health summary table
        lines += [
            "---",
            "",
            "## Health Summary",
            "",
            "| Layer | Attn Type | FFN | Dead % | Attn Near-zero | MLP Near-zero | Top Pred |",
            "|-------|-----------|-----|--------|----------------|---------------|----------|",
        ]
        for ldata in lyrs:
            if not isinstance(ldata, dict):
                continue
            i    = ldata.get("layer_index", "?")
            spec = ldata.get("spec", {})
            am   = ldata.get("attn_meta", {})
            hs   = ldata.get("hidden_stats", {})
            ast  = ldata.get("attn_stats", {})
            mst  = ldata.get("mlp_stats", {})
            df   = ldata.get("dead_frac", 0.0)
            tp   = ldata.get("top_predictions", [])
            at   = spec.get("attn_type") or am.get("attention_family", "?")
            ft   = spec.get("ffn_type", "?")
            a_nz = f"{ast.get('near_zero_frac',0)*100:.0f}%" if ast.get("available") else "-"
            m_nz = f"{mst.get('near_zero_frac',0)*100:.0f}%" if mst.get("available") else "-"
            first = tp[0] if tp else None

            if isinstance(first, dict):
                tok1 = first.get("token", "-")
            elif isinstance(first, (list, tuple)) and len(first) > 0:
                tok1 = first[0]
            else:
                tok1 = "-"

            t1 = f"`{tok1}`"
            flag = " [!]" if df > 0.15 else ""
            lines.append(f"| {i} | {at} | {ft} | {df*100:.1f}%{flag} | {a_nz} | {m_nz} | {t1} |")
        lines.append("")

        # Anomaly detection
        anomalies = []
        for ldata in lyrs:
            if not isinstance(ldata, dict):
                continue
            i  = ldata.get("layer_index", "?")
            df = ldata.get("dead_frac", 0.0)
            hs = ldata.get("hidden_stats", {})
            as_ = ldata.get("attn_stats", {})
            ms  = ldata.get("mlp_stats", {})
            moe = ldata.get("moe")

            if df > 0.40:
                anomalies.append(f"CRITICAL: Layer {i} has {df*100:.0f}% dead neurons. Consider reducing learning rate or adding regularization.")
            elif df > 0.15:
                anomalies.append(f"WARNING: Layer {i} has {df*100:.0f}% dead neurons. Potentially under-utilized capacity.")

            if hs.get("available") and hs.get("std", 1.0) < 0.01:
                anomalies.append(f"WARNING: Layer {i} hidden state has very low variance (std={hs['std']:.6f}). Possible rank collapse.")

            if as_.get("available") and as_.get("near_zero_frac", 0) > 0.7:
                anomalies.append(f"WARNING: Layer {i} attention output is {as_['near_zero_frac']*100:.0f}% near-zero. Possible attention collapse.")

            if moe:
                ef = moe["expert_fraction"]
                n_dead_exp = sum(1 for f in ef if f < 0.01)
                if n_dead_exp > 0:
                    anomalies.append(f"WARNING: Layer {i} MoE has {n_dead_exp} dead expert(s) (load < 1%). Routing may be degenerate.")
                if moe["routing_entropy"] < 0.5:
                    anomalies.append(f"WARNING: Layer {i} MoE routing entropy is very low ({moe['routing_entropy']:.3f}). Model may be routing to same expert.")

        # Check if predictions converge early
        if len(lyrs) > 2:
            top_preds = []
            for ld in lyrs:
                if not isinstance(ld, dict):
                    continue
                tp = ld.get("top_predictions", [])
                first = tp[0] if tp else None
                tok1 = first.get("token", "-") if isinstance(first, dict) else (first[0] if isinstance(first, (list, tuple)) and len(first) > 0 else "-")

                top_preds.append(tok1)
            if len(set(top_preds[len(top_preds)//2:])) == 1:
                mid = len(top_preds) // 2
                anomalies.append(
                    f"NOTE: Top prediction stabilizes at layer {mid} ('{top_preds[mid]}'). "
                    "Later layers may not be contributing meaningfully."
                )

        lines += [
            "## Anomalies Detected",
            "",
        ]
        if anomalies:
            for a in anomalies:
                lines.append(f"- {a}")
        else:
            lines.append("- No significant anomalies detected.")
        lines.append("")

        # Prediction evolution
        lines += [
            "---",
            "",
            "## Prediction Evolution Across Layers",
            "",
            "| Layer | Top-1 Token | Prob | Top-2 Token | Top-2 Prob |",
            "|-------|-------------|------|-------------|------------|",
        ]
        for ldata in lyrs:
            if not isinstance(ldata, dict):
                continue
            i  = ldata.get("layer_index", "?")
            tp = ldata.get("top_predictions", [])
            t1 = tp[0] if len(tp) > 0 else None
            t2 = tp[1] if len(tp) > 1 else None

            tok1 = t1.get("token", "-") if isinstance(t1, dict) else (t1[0] if isinstance(t1, (list, tuple)) and len(t1) > 0 else "-")
            pr1 = float(t1.get("prob", 0.0)) if isinstance(t1, dict) else (float(t1[1]) if isinstance(t1, (list, tuple)) and len(t1) > 1 else 0.0)

            tok2 = t2.get("token", "-") if isinstance(t2, dict) else (t2[0] if isinstance(t2, (list, tuple)) and len(t2) > 0 else "-")
            pr2 = float(t2.get("prob", 0.0)) if isinstance(t2, dict) else (float(t2[1]) if isinstance(t2, (list, tuple)) and len(t2) > 1 else 0.0)

            lines.append(f"| {i} | `{tok1}` | {pr1:.3f} | `{tok2}` | {pr2:.3f} |")
        lines.append("")

        # Questions for LLM
        lines += [
            "---",
            "",
            "## Analysis Questions for LLM Review",
            "",
            "The following questions are intended to guide your analysis of this model's behavior:",
            "",
            "1. Based on the dead-neuron fractions across layers, which parts of the model appear under-utilized?",
            "2. Does the attention type distribution (full / SWA / MLA) look appropriate for the sequence length and task?",
            "3. At which layer does the model first commit to its top prediction, and does this seem too early or too late?",
            "4. Are there any hidden-state variance collapses (very low std) that might indicate training instabilities?",
            "5. If MoE layers are present, is the expert routing entropy healthy, or are tokens routing to the same experts?",
            "6. Do the near-zero fractions in the attention and MLP outputs suggest over-regularization or dropout issues?",
            "7. What architectural changes (layer ordering, window sizes, expert counts) might improve the observed behavior?",
            "8. Does the semantic PCA projection data (see per-layer semantic_projection) suggest meaningful token clustering?",
            "",
            "---",
            "",
            f"*Report generated by Neural Observatory. Observation timestamp: {ts}*",
        ]

        return "\n".join(lines)


# ─── Checkpoint builder ────────────────────────────────────────────────────────

def build_observatory_from_checkpoint(
    module_path: str,
    checkpoint_path: str,
    device: str = "cpu",
    tokenizer_json: Optional[str] = None,
    progress_cb=None,
) -> Tuple["TransformerObservatory", Any, dict]:
    def _prog(pct, step):
        if progress_cb:
            try:
                progress_cb(int(pct), step)
            except Exception:
                pass

    _prog(5, "Importing phase module...")
    phase_mod = load_phase_module(module_path)
    _prog(20, "Loading checkpoint from disk...")
    ckpt = phase_mod.load_checkpoint(str(checkpoint_path), map_location=device)
    _prog(45, "Building model from checkpoint...")
    model, stoi, itos, cfg = phase_mod.build_model_from_ckpt(ckpt, device)
    model.eval()
    _prog(70, "Initializing observatory...")
    obs = TransformerObservatory(
        model, phase_mod, stoi, itos, cfg,
        device=device, tokenizer_json=tokenizer_json,
    )
    _prog(90, "Installing activation hooks...")
    _prog(100, "Observatory ready")
    return obs, phase_mod, ckpt


# ─── Training loop patch ───────────────────────────────────────────────────────

def patch_phase6_training_loop(
    phase_mod,
    observatory: "TransformerObservatory",
    socketio=None,
):
    """
    Monkey-patch train_one_epoch in the imported phase module.
    Emits training metrics to the Observatory store (and optionally Socket.IO)
    without altering the training loop's semantics.
    """
    original = phase_mod.train_one_epoch

    def wrapped_train_one_epoch(
        model, dl, optimizer, scaler, device, log_every, global_step,
        autosave_every=0, autosave_fn=None, max_grad_norm=1.0, scheduler=None,
        accum_steps=1, teacher_model=None, distil_temp=4.0, distil_alpha=0.5,
        mtp_weight=0.3, full_seq=False, precision="fp16", nonfinite_patience=1, ema=None,
    ):
        model.train()
        if teacher_model is not None:
            teacher_model.eval()
        use_scaler = precision == "fp16" and device == "cuda"
        accum = max(1, int(accum_steps))
        t0 = phase_mod.now()
        running = seen = n_skipped = nonfinite_count = 0
        stopped_early = False
        steps = len(dl)
        pbar = phase_mod._make_train_pbar(steps)
        optimizer.zero_grad(set_to_none=True)

        for step_i, (xb, yb) in enumerate(dl, start=1):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            try:
                with phase_mod.autocast_ctx(device, precision):
                    loss = phase_mod._compute_loss(
                        model, xb, yb,
                        teacher_model=teacher_model, distil_temp=distil_temp,
                        distil_alpha=distil_alpha, mtp_weight=mtp_weight,
                        full_seq=full_seq,
                    ) / accum
                loss_val = loss.detach()
                if not torch.isfinite(loss_val):
                    nonfinite_count += 1
                    optimizer.zero_grad(set_to_none=True)
                    if nonfinite_count >= max(1, int(nonfinite_patience)):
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
                pbar.update(1)
                continue

            grad_norm = None
            if step_i % accum == 0 or step_i == steps:
                global_step += 1
                if max_grad_norm > 0:
                    if use_scaler:
                        scaler.unscale_(optimizer)
                    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    grad_norm = float(gn.item()) if hasattr(gn, "item") else float(gn)
                if use_scaler:
                    sb = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() < sb:
                        n_skipped += 1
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
                    except Exception:
                        pass

            running += float(loss.detach().item()) * accum * xb.size(0)
            seen    += xb.size(0)
            avg      = running / max(1, seen)
            lr_now   = optimizer.param_groups[0]["lr"]
            elapsed  = max(1e-9, phase_mod.now() - t0)

            item = {
                "global_step":    int(global_step),
                "epoch_step":     int(step_i),
                "loss":           round(float(avg), 6),
                "micro_loss":     round(float(loss.detach().item() * accum), 6),
                "lr":             float(lr_now),
                "batch_size":     int(xb.shape[0]),
                "seq_len":        int(xb.shape[1]) if xb.ndim >= 2 else 1,
                "samples_seen":   int(seen),
                "steps_per_sec":  round(float(step_i / elapsed), 3),
                "samples_per_sec": round(float(seen / elapsed), 2),
                "grad_norm":      round(grad_norm, 6) if grad_norm is not None else None,
                "oom_skips":      int(n_skipped),
                "timestamp":      time.time(),
            }
            observatory.training_store.append(item)
            if socketio is not None:
                try:
                    socketio.emit("train_metrics", item)
                except Exception:
                    pass

            if (step_i % max(1, log_every)) == 0 or step_i == steps:
                pbar.set_postfix_str(
                    f"loss={avg:.4f} lr={lr_now:.1e} gs={global_step}"
                )
            pbar.update(1)

        pbar.close()
        return running / max(1, seen), phase_mod.now() - t0, global_step, stopped_early

    phase_mod.train_one_epoch = wrapped_train_one_epoch
    return original, wrapped_train_one_epoch
