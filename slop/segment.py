"""Markdown-aware sentence splitting.

Fenced code blocks, list items, and headings each count as one sentence; other
lines go through pysbd. Fenced blocks that look like prose are split as prose.
"""
import re

import pysbd

_SEG = pysbd.Segmenter(language="en", clean=False)
_FENCE = re.compile(r"```.*?(?:```|\Z)", re.S)
_LIST_ITEM = re.compile(r"^(?:[-*+•]|\d+[.)])\s+")
_HAS_WORD = re.compile(r"[A-Za-z0-9]")
_CODE_LINE = re.compile(r"[;{}=<>]|^\s{2,}\S|^\s*(def|class|import|return|for|if|function|const|var|let)\b")


def _split_prose(text):
    out = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if _LIST_ITEM.match(line) or line.startswith("#"):
            out.append(line)
        else:
            out += [s.strip() for s in _SEG.segment(line)]
    return out


def _is_code(block):
    """Fenced blocks are sometimes prose (a whole markdown document wrapped in ```)."""
    tag, _, body = block[3:].partition("\n")
    tag = tag.strip().lower()
    if tag in {"markdown", "md", "text", "txt", "plaintext"}:
        return False
    if tag:
        return True
    lines = [l for l in body.split("\n") if l.strip() and not l.startswith("```")]
    codey = sum(bool(_CODE_LINE.search(l)) for l in lines)
    return codey >= 0.3 * max(len(lines), 1)


def split_sentences(text):
    out, pos = [], 0
    for m in _FENCE.finditer(text):
        out += _split_prose(text[pos:m.start()])
        block = m.group().strip()
        if _is_code(block):
            out.append(block)
        else:
            body = block[3:].partition("\n")[2]
            out += _split_prose(body[:-3] if body.endswith("```") else body)
        pos = m.end()
    out += _split_prose(text[pos:])
    # Drops separators like "---" and markdown table rules.
    return [s for s in out if _HAS_WORD.search(s)]
