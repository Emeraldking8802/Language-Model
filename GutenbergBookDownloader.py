#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Gutenberg fetch & clean (plain text only, images removed).

- Input: One or more Project Gutenberg numeric IDs (e.g., 11 for "Alice's Adventures in Wonderland")
- Downloads the plaintext (tries several common URL patterns).
- Removes Gutenberg boilerplate ("*** START OF ...", "*** END OF ...").
- Strips images/illustrations (HTML <img>, markdown ![](), [Illustration: ...], captions).
- Normalizes whitespace.
- Saves one .txt per book; optional merged file.

Dependencies: Python standard library only.
"""

import os
import re
import sys
import time
import urllib.request
import urllib.error
from typing import List, Optional, Tuple

USER_AGENT = "Mozilla/5.0 (compatible; SLM-training-fetch/1.0)"
TIMEOUT = 30

# Common plaintext URL patterns on Project Gutenberg
URL_PATTERNS = [
    # canonical “ebooks/<id>.txt.utf-8”
    "https://www.gutenberg.org/ebooks/{id}.txt.utf-8",
    "https://www.gutenberg.org/ebooks/{id}.txt",
    # legacy “files/<id>/<id>-0.txt” / “-8.txt” / plain “.txt”
    "https://www.gutenberg.org/files/{id}/{id}-0.txt",
    "https://www.gutenberg.org/files/{id}/{id}-8.txt",
    "https://www.gutenberg.org/files/{id}/{id}.txt",
]

def http_get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        raw = resp.read()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        try:
            return raw.decode("latin-1")
        except UnicodeDecodeError:
            return raw.decode("utf-8", errors="ignore")

def try_download_gutenberg_text(book_id: int) -> Tuple[str, str]:
    """
    Try several URL patterns. Returns (text, url_used).
    Raises urllib.error.URLError if all fail.
    """
    last_err = None
    for pat in URL_PATTERNS:
        url = pat.format(id=book_id)
        try:
            txt = http_get(url)
            if len(txt.strip()) > 200:  # sanity
                return txt, url
        except Exception as e:
            last_err = e
            continue
    raise urllib.error.URLError(last_err or f"Could not fetch ID {book_id}")

# --- Cleaning utilities ---

START_RE = re.compile(r"^\*\*\*\s*START OF (THIS|THE) PROJECT GUTENBERG EBOOK.*$", re.IGNORECASE | re.MULTILINE)
END_RE   = re.compile(r"^\*\*\*\s*END OF (THIS|THE) PROJECT GUTENBERG EBOOK.*$", re.IGNORECASE | re.MULTILINE)

# Image-ish patterns to remove
IMG_LINE_HINTS = re.compile(r"\b(illustration|image|plate|frontispiece|engraving|figure)\b", re.IGNORECASE)
MD_IMAGE_RE    = re.compile(r"!\[[^\]]*\]\([^)]+\)")         # markdown images ![alt](url)
BRACKET_ILLUS  = re.compile(r"\[Illustration[^\]]*\]", re.IGNORECASE)  # [Illustration: ...]
HTML_IMG_RE    = re.compile(r"<img\b[^>]*>", re.IGNORECASE | re.DOTALL)
HTML_FIG_RE    = re.compile(r"<figure\b.*?</figure>", re.IGNORECASE | re.DOTALL)

TITLE_RE       = re.compile(r"^Title:\s*(.+)$", re.IGNORECASE | re.MULTILINE)

def strip_boilerplate(text: str) -> str:
    start = START_RE.search(text)
    end   = END_RE.search(text)
    if start and end and end.start() > start.end():
        body = text[start.end():end.start()]
        return body.strip()
    # fallback: try to trim first/last 5%
    n = len(text)
    return text[int(n * 0.05): int(n * 0.95)].strip()

def remove_images(text: str) -> str:
    # remove obvious html/markdown blocks first
    text = HTML_FIG_RE.sub(" ", text)
    text = HTML_IMG_RE.sub(" ", text)
    text = MD_IMAGE_RE.sub(" ", text)
    text = BRACKET_ILLUS.sub(" ", text)

    # drop standalone “image-ish” lines (captions, figure labels, etc.)
    lines = text.splitlines()
    kept = []
    for ln in lines:
        # if the line is almost all non-letters (ASCII art), skip it
        letters = sum(c.isalpha() for c in ln)
        if letters < max(3, int(0.2 * len(ln))):
            # keep if it's just a normal short line; but many image captions are short+non-lettery
            if IMG_LINE_HINTS.search(ln):
                continue
        # explicit hints
        if IMG_LINE_HINTS.search(ln):
            # if the line looks like “Illustration:” or “Figure 1. ...”, skip it
            continue
        kept.append(ln)
    text = "\n".join(kept)

    # remove leftover bracketed “[Illustration]” artifacts
    text = re.sub(r"\[\s*Illustration\s*\]", " ", text, flags=re.IGNORECASE)
    return text

def normalize_whitespace(text: str) -> str:
    # collapse 3+ blank lines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # normalize spaces around punctuation
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    # ensure final newline
    if not text.endswith("\n"):
        text += "\n"
    return text.strip() + "\n"

def extract_title(raw_text: str, fallback: str) -> str:
    m = TITLE_RE.search(raw_text)
    if m:
        t = m.group(1).strip()
        # sanitize filename-ish
        t = re.sub(r"[^\w\s.-]", "", t)
        t = re.sub(r"\s+", " ", t)
        return t[:120]
    return f"gutenberg_{fallback}"

def clean_gutenberg_text(raw: str) -> str:
    txt = strip_boilerplate(raw)
    txt = remove_images(txt)
    txt = normalize_whitespace(txt)
    return txt

# --- CLI ---

def parse_ids(s: str) -> List[int]:
    out = []
    for part in s.replace(",", " ").split():
        if part.isdigit():
            out.append(int(part))
    return out

def main():
    print("Project Gutenberg Downloader (plain text, images removed)")
    print("Enter one or more Gutenberg IDs (comma separated). Example: 11, 12, 55, 113")
    print("  - Find IDs on each book page URL, e.g. https://www.gutenberg.org/ebooks/11  -> ID = 11")
    raw_ids = input("IDs: ").strip()
    ids = parse_ids(raw_ids)
    if not ids:
        print("No IDs provided. Exiting.")
        return

    out_dir = input("Output folder (default: ./gutenberg_texts): ").strip() or "./gutenberg_texts"
    os.makedirs(out_dir, exist_ok=True)

    merge_choice = (input("Also create merged file? [y/N]: ").strip().lower() == "y")
    merged_parts: List[str] = []
    merged_names: List[str] = []

    for i, bid in enumerate(ids, 1):
        print(f"[{i}/{len(ids)}] Downloading ID {bid} ...")
        try:
            raw_text, url_used = try_download_gutenberg_text(bid)
        except Exception as e:
            print(f"  ! Failed to download {bid}: {e}")
            continue

        title = extract_title(raw_text, fallback=str(bid))
        cleaned = clean_gutenberg_text(raw_text)

        # save individual file
        fname = f"{title}.txt"
        full_path = os.path.join(out_dir, fname)
        try:
            with open(full_path, "w", encoding="utf-8") as f:
                f.write(cleaned)
            print(f"  ✓ Saved: {full_path}")
            print(f"    source: {url_used}")
        except Exception as e:
            print(f"  ! Failed to save {full_path}: {e}")
            continue

        if merge_choice:
            merged_parts.append(f"# {title}\n\n{cleaned}\n")
            merged_names.append(title)

        # be gentle to the server
        time.sleep(0.6)

    if merge_choice and merged_parts:
        merged_txt = "\n\n".join(merged_parts)
        merged_txt = normalize_whitespace(merged_txt)
        merged_path = os.path.join(out_dir, "merged_gutenberg.txt")
        try:
            with open(merged_path, "w", encoding="utf-8") as f:
                f.write(merged_txt)
            print(f"\n✓ Merged corpus saved -> {merged_path}")
            print(f"  Contains: {', '.join(merged_names)}")
        except Exception as e:
            print(f"! Failed to save merged file: {e}")

    print("\nDone.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[exit] Ctrl-C")
