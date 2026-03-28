# build_training_data_phase6_v7.py
# Phase 6 v7 — Universal Corpus Builder (books: fiction, math, philosophy, etc.)
# made by hayden dunn
#
# Output format: pickled list of (context_str, target_token_str) pairs
# Compatible with your SLM/Transformer code that expects contexts as " ".join(tokens)
#
# Key upgrades vs Phase5:
# - Handles hundreds of books: directory ingestion + per-file streaming processing
# - Robust tokenizer for prose + math + code: words, numbers, and all symbols preserved
# - Optional <DOC>/<DOC_END>/<NL> structural tokens to prevent cross-book bleed
# - Gutenberg boilerplate stripping (when detected) + generic cleanup
# - Stride with per-document random offset to reduce near-duplicate windows
# - Optional lookahead objective remains (as extra pairs), configurable
#
# Requirements: Python stdlib only (no external deps)

from __future__ import annotations

import os
import re
import sys
import math
import pickle
import random
from pathlib import Path
from dataclasses import dataclass
from collections import Counter
from typing import List, Tuple, Iterable, Optional

Pair = Tuple[str, str]

# =========================
# Defaults / knobs
# =========================

DEFAULT_SEED = 13

DEFAULT_CTX_LEN = 256                 # Titan16-ready default (you can set 256/512/1024)
DEFAULT_SAMPLE_STRIDE = 1             # 1 = every position; 4/8 recommended for very large corpora
DEFAULT_SAMPLE_MAX = 0                # 0 = no cap (dangerous on huge corpora; use stride or cap)
DEFAULT_RANDOM_OFFSET_PER_DOC = True  # reduces redundancy vs fixed i%stride==0

DEFAULT_INSERT_DOC_TOKENS = True
DOC_TOK = "<DOC>"
DOC_END_TOK = "<DOC_END>"
NL_TOK = "<NL>"

DEFAULT_STRIP_GUTENBERG = True
DEFAULT_GENERIC_CLEAN = True

# Keep probabilities by token type (to reduce over-weighting punctuation on huge corpora)
KEEP_PROB_WORD   = 1.00
KEEP_PROB_NUMBER = 0.95
KEEP_PROB_SYMBOL = 0.90
KEEP_PROB_NL     = 0.80

# Optional extra lookahead objective (adds pairs; can help semantics, hurts if overused on math/code)
DEFAULT_ENABLE_LOOKAHEAD = False
DEFAULT_LOOKAHEAD_FRACTION = 0.20
DEFAULT_LOOKAHEAD_TOKENS = 24
DEFAULT_LOOKAHEAD_REQUIRES_WORD = True

# File ingestion
ALLOWED_EXTS = {".txt", ".md", ".text"}

# =========================
# Gutenberg stripping
# =========================

GUT_START_RE = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", re.IGNORECASE)
GUT_END_RE   = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", re.IGNORECASE)

def strip_gutenberg_boilerplate(text: str) -> str:
    starts = list(GUT_START_RE.finditer(text))
    if not starts:
        return text
    parts = []
    for m in starts:
        start = m.end()
        end_m = GUT_END_RE.search(text, start)
        if end_m:
            parts.append(text[start:end_m.start()])
        else:
            parts.append(text[start:])
    return "\n\n".join(parts)

def generic_clean(text: str) -> str:
    """
    Conservative cleanup that works for many book types:
    - Removes obvious TOC headers and all-caps noise lines
    - Keeps math/code lines (does NOT delete symbol-heavy lines)
    """
    out = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            out.append("")
            continue

        # Drop very common front-matter noise
        low = s.lower()
        if low.startswith(("table of contents", "contents")):
            continue
        if low.startswith(("produced by", "transcribed by")):
            continue

        # Drop lines that are *mostly* uppercase letters (often chapter headers / OCR noise),
        # but keep if they contain digits or symbols (math headings).
        alpha = [c for c in s if c.isalpha()]
        if len(alpha) >= 12:
            upper_ratio = sum(c.isupper() for c in alpha) / max(1, len(alpha))
            if upper_ratio > 0.85:
                # if also contains math/code-ish characters, keep
                if any(c in "=+-/*^_[]{}()<>" for c in s):
                    out.append(line)
                else:
                    continue

        out.append(line)
    return "\n".join(out)

# =========================
# Tokenization (universal)
# =========================

SYMBOL_MULTI = {
    "==", "!=", "<=", ">=", "->", "=>", "**", "//", "::", "++", "--", "<<", ">>", "&&", "||",
    ":=", "+=", "-=", "*=", "/=", "%=", "^=", "&=", "|=",
}

def _is_word_char(ch: str) -> bool:
    # Unicode letters count as word chars; apostrophe allowed inside words.
    return ch.isalpha()

def _is_num_char(ch: str) -> bool:
    return ch.isdigit()

def tokenize_universal(text: str, keep_newlines: bool = True) -> List[str]:
    """
    Produces tokens suitable for:
    - prose: words + punctuation
    - math: operators, braces, symbols preserved
    - code: symbols preserved, multi-char operators captured
    """
    tokens: List[str] = []
    i = 0
    n = len(text)

    def emit_word(start: int, end: int):
        if end > start:
            tokens.append(text[start:end])

    while i < n:
        ch = text[i]

        # whitespace
        if ch.isspace():
            if ch == "\n" and keep_newlines:
                tokens.append(NL_TOK)
            i += 1
            continue

        # word (unicode letters) with optional internal apostrophes
        if _is_word_char(ch):
            j = i + 1
            while j < n:
                cj = text[j]
                if _is_word_char(cj):
                    j += 1
                    continue
                # allow apostrophe inside a word: don't, it's, l'homme (keeps as one token)
                if cj == "'" and j + 1 < n and _is_word_char(text[j + 1]):
                    j += 1
                    continue
                break
            emit_word(i, j)
            i = j
            continue

        # number (digits) with optional decimal points and fraction slashes
        if _is_num_char(ch):
            j = i + 1
            while j < n:
                cj = text[j]
                if _is_num_char(cj):
                    j += 1
                    continue
                if cj in ".,/" and (j + 1 < n and _is_num_char(text[j + 1])):
                    j += 1
                    continue
                break
            tokens.append(text[i:j])
            i = j
            continue

        # multi-char operators (check 2-char)
        if i + 1 < n:
            two = text[i:i+2]
            if two in SYMBOL_MULTI:
                tokens.append(two)
                i += 2
                continue

        # single symbol char
        tokens.append(ch)
        i += 1

    # light normalization: collapse consecutive <NL>
    if keep_newlines:
        compact = []
        prev_nl = False
        for t in tokens:
            if t == NL_TOK:
                if prev_nl:
                    continue
                prev_nl = True
            else:
                prev_nl = False
            compact.append(t)
        tokens = compact

    return tokens

def token_type(tok: str) -> str:
    if tok == NL_TOK:
        return "nl"
    if tok and all(c.isdigit() or c in ".,/" for c in tok) and any(c.isdigit() for c in tok):
        return "number"
    if tok and tok[0].isalpha():
        return "word"
    return "symbol"

def keep_target(tok: str) -> bool:
    tt = token_type(tok)
    r = random.random()
    if tt == "word":
        return r < KEEP_PROB_WORD
    if tt == "number":
        return r < KEEP_PROB_NUMBER
    if tt == "nl":
        return r < KEEP_PROB_NL
    return r < KEEP_PROB_SYMBOL

def is_word_like(tok: str) -> bool:
    return token_type(tok) == "word"

# =========================
# Pair building
# =========================

def build_pairs_from_tokens(tokens: List[str], ctx_len: int, stride: int, sample_max: int, random_offset: Optional[int]) -> List[Pair]:
    pairs: List[Pair] = []
    n = len(tokens)
    if n <= ctx_len + 1:
        return pairs

    stride = max(1, int(stride))
    sample_max = max(0, int(sample_max))
    if random_offset is None:
        offset = 0
    else:
        offset = int(random_offset) % stride

    for i in range(ctx_len, n):
        if stride > 1 and ((i - offset) % stride != 0):
            continue

        ctx_tokens = tokens[i - ctx_len:i]
        nxt = tokens[i]

        if keep_target(nxt):
            pairs.append((" ".join(ctx_tokens), nxt))

        # optional lookahead objective (adds extra pairs)
        if DEFAULT_ENABLE_LOOKAHEAD and (random.random() < float(DEFAULT_LOOKAHEAD_FRACTION)):
            limit = min(n, i + int(DEFAULT_LOOKAHEAD_TOKENS))
            chosen = None
            for j in range(i, limit):
                cand = tokens[j]
                if DEFAULT_LOOKAHEAD_REQUIRES_WORD and (not is_word_like(cand)):
                    continue
                if keep_target(cand):
                    chosen = cand
                    break
            if chosen is not None:
                pairs.append((" ".join(ctx_tokens), chosen))

        if sample_max and len(pairs) >= sample_max:
            break

    return pairs

# =========================
# Ingestion
# =========================

def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def iter_input_files(inp: str) -> List[str]:
    """
    inp can be:
    - a single .txt/.md file
    - a directory (recursively collects allowed extensions)
    - a .txt file list where each line is a path (if extension is .lst or .paths)
    """
    p = Path(inp)
    if p.is_dir():
        files = []
        for ext in ALLOWED_EXTS:
            files.extend([str(x) for x in p.rglob(f"*{ext}")])
        files = sorted(set(files))
        return files

    if p.is_file():
        if p.suffix.lower() in {".lst", ".paths"}:
            lines = []
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    s = line.strip()
                    if not s or s.startswith("#"):
                        continue
                    lines.append(s)
            return lines
        return [str(p)]

    raise FileNotFoundError(f"Input not found: {inp}")

# =========================
# Main
# =========================

def main() -> None:
    if DEFAULT_SEED is not None:
        random.seed(int(DEFAULT_SEED))

    mode = input("Do you want to (R)eplace, (A)dd, or (C)reate a new dataset file?\nEnter r/a/c: ").strip().lower()
    if mode not in ("r", "a", "c"):
        print("Invalid mode.")
        return

    inp = input("Input path (file OR folder OR .lst/.paths) [books/ or merged_gutenberg.txt]: ").strip() or "merged_gutenberg.txt"
    out_path = input("Output dataset (.pkl) [Dataset16.pkl]: ").strip() or "Dataset16.pkl"

    try:
        ctx_len = int(input(f"Context length (default {DEFAULT_CTX_LEN}): ").strip() or str(DEFAULT_CTX_LEN))
    except Exception:
        ctx_len = DEFAULT_CTX_LEN

    try:
        stride = int(input(f"Sample stride (default {DEFAULT_SAMPLE_STRIDE}; 1=every token): ").strip() or str(DEFAULT_SAMPLE_STRIDE))
    except Exception:
        stride = DEFAULT_SAMPLE_STRIDE

    try:
        sample_max = int(input(f"Max pairs (0=no cap, default {DEFAULT_SAMPLE_MAX}): ").strip() or str(DEFAULT_SAMPLE_MAX))
    except Exception:
        sample_max = DEFAULT_SAMPLE_MAX

    insert_doc = input(f"Insert {DOC_TOK}/{DOC_END_TOK} and {NL_TOK}? [y/n] (default {'Y' if DEFAULT_INSERT_DOC_TOKENS else 'N'}): ").strip().lower()
    if insert_doc == "":
        insert_doc = "y" if DEFAULT_INSERT_DOC_TOKENS else "n"
    insert_doc_tokens = insert_doc in ("y", "yes")

    strip_gut = input(f"Strip Project Gutenberg boilerplate if detected? [y/n] (default {'Y' if DEFAULT_STRIP_GUTENBERG else 'N'}): ").strip().lower()
    if strip_gut == "":
        strip_gut = "y" if DEFAULT_STRIP_GUTENBERG else "n"
    strip_gutenberg = strip_gut in ("y", "yes")

    do_clean = input(f"Generic cleanup (safe for many book types)? [y/n] (default {'Y' if DEFAULT_GENERIC_CLEAN else 'N'}): ").strip().lower()
    if do_clean == "":
        do_clean = "y" if DEFAULT_GENERIC_CLEAN else "n"
    do_clean = do_clean in ("y", "yes")

    files = iter_input_files(inp)
    if not files:
        print("No input files found.")
        return

    print(f"[info] files={len(files):,}")
    print(f"[info] ctx_len={ctx_len} stride={stride} max_pairs={sample_max or 'none'} insert_doc_tokens={insert_doc_tokens}")

    # Load existing (ADD mode)
    pairs: List[Pair] = []
    if mode == "a" and os.path.exists(out_path):
        # If the existing file is empty/corrupted, treat as empty instead of crashing.
        try:
            if os.path.getsize(out_path) == 0:
                raise EOFError("empty file")
            with open(out_path, "rb") as f:
                pairs = pickle.load(f)
            if not isinstance(pairs, list):
                raise ValueError("Existing dataset is not a list.")
            print(f"[info] loaded existing pairs={len(pairs):,}")
        except (EOFError, pickle.UnpicklingError, ValueError) as e:
            print(f"[warn] existing dataset '{out_path}' could not be loaded ({e}); starting from empty.")
            pairs = []

    tok_counts = Counter()
    target_counts = Counter()
    total_tokens = 0

    # For extremely huge corpora, suggest stride/cap
    hard_warn_tokens = 30_000_000

    for fi, fp in enumerate(files, 1):
        try:
            text = read_text(fp)
        except Exception as e:
            print(f"[warn] skip unreadable: {fp} ({e})")
            continue

        if strip_gutenberg:
            text = strip_gutenberg_boilerplate(text)
        if do_clean:
            text = generic_clean(text)

        toks = tokenize_universal(text, keep_newlines=insert_doc_tokens)

        if insert_doc_tokens:
            toks = [DOC_TOK] + toks + [DOC_END_TOK]

        total_tokens += len(toks)
        if total_tokens >= hard_warn_tokens and stride == 1 and sample_max == 0:
            print("[warn] Very large corpus with stride=1 and no cap will explode RAM/disk.")
            print("       Consider stride=4/8 or set Max pairs.")
            hard_warn_tokens = 10**18  # only warn once

        # per-doc random offset to reduce redundancy
        offset = None
        if DEFAULT_RANDOM_OFFSET_PER_DOC and stride > 1:
            offset = random.randint(0, stride - 1)

        new_pairs = build_pairs_from_tokens(
            toks, ctx_len=ctx_len, stride=stride, sample_max=(0 if sample_max == 0 else max(0, sample_max - len(pairs))),
            random_offset=offset
        )
        pairs.extend(new_pairs)

        # stats (cheap)
        for t in toks:
            tok_counts[token_type(t)] += 1
        for _, t in new_pairs:
            target_counts[t] += 1

        if fi == 1 or fi % 25 == 0:
            print(f"[progress] {fi}/{len(files)} files | tokens_total≈{total_tokens:,} | pairs_total={len(pairs):,}")
        if sample_max and len(pairs) >= sample_max:
            print("[info] reached Max pairs cap; stopping early.")
            break

    # Save
    with open(out_path, "wb") as f:
        pickle.dump(pairs, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Report
    print(f"[save] wrote pairs={len(pairs):,} -> {out_path}")
    print(f"[info] tokens_total≈{total_tokens:,}")
    if total_tokens > 0:
        for k in ("word", "number", "symbol", "nl"):
            print(f"  token_type[{k}]: {tok_counts[k]:,} ({100*tok_counts[k]/total_tokens:.2f}%)")

    total_targets = sum(target_counts.values())
    if total_targets:
        top20 = target_counts.most_common(20)
        print("[diag] top 20 targets:", top20)

        # crude density estimate
        # eligible positions per doc varies; approximate with total_tokens - ctx_len per doc; report rough
        rough_eligible = max(1, total_tokens - ctx_len)
        density = len(pairs) / rough_eligible
        print(f"[diag] rough_pair_density≈{density:.3f} pairs per eligible position")

    print("Done.")

if __name__ == "__main__":
    main()
