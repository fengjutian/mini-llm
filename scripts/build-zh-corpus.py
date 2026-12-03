#!/usr/bin/env python3
"""Build a Chinese char-level corpus from the repository's own Chinese docs.

The docs are Markdown with LaTeX, tables, images and repeated figure captions.
A character-level tokenizer treats every one of those characters as a token, so
the scaffolding has to go: otherwise the model learns to emit backslashes,
pipes and "\\：" instead of Chinese.

Usage:
    python scripts/build-zh-corpus.py                 # docs/ -> datasets/zh/docs-corpus.txt
    python scripts/build-zh-corpus.py docs out.txt

Rules:
  * fenced code blocks and image lines are dropped;
  * inline code and link syntax are unwrapped (link text is kept);
  * escaped LaTeX blocks (\\\\[ ... \\\\] and \\\\( ... \\\\) ) are removed;
  * leftover backslashes and "$" are removed;
  * a line is kept only when Chinese characters are at least half of it and
    there are at least 6 of them;
  * exact duplicate lines are dropped (the docs repeat figure captions a lot);
  * output uses LF newlines: on Windows a CRLF file silently adds "\\r" to the
    vocabulary and makes the checkpoint depend on the platform.
"""

import re
import sys
from pathlib import Path

CJK = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
LATEX_BLOCK = re.compile(r"\\\\[\[(].*?\\\\[\])]", re.S)


def clean_line(raw: str) -> str:
    line = raw
    line = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", line)
    line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line)
    line = re.sub(r"`([^`]*)`", r"\1", line)
    line = LATEX_BLOCK.sub("", line)
    line = re.sub(r"^\s{0,3}#{1,6}\s*", "", line)
    line = line.replace("|", "").replace("---", "")
    line = re.sub(r"[*_>]{1,}", "", line)
    line = line.replace("\\", "").replace("$", "")
    line = re.sub(r"\s+", " ", line)
    return line.strip()


def main() -> int:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "docs")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "datasets/zh/docs-corpus.txt")

    lines_out: list[str] = []
    seen: set[str] = set()

    for path in sorted(src.glob("*.md")):
        fenced = False
        for raw in path.read_text(encoding="utf-8").splitlines():
            if re.match(r"^\s*(```|~~~)", raw):
                fenced = not fenced
                continue
            if fenced:
                continue
            line = clean_line(raw)
            if not line:
                continue
            cjk = len(CJK.findall(line))
            if cjk < 6 or cjk / len(line) < 0.5:
                continue
            line = re.sub(r"^[-+]\s*[：:]\s*", "- ", line)   # "\\（V\\）：x" -> "- x"
            if line in seen:
                continue
            seen.add(line)
            lines_out.append(line)

    text = "\n".join(lines_out) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)

    cjk_total = len(CJK.findall(text))
    print(f"kept lines   : {len(lines_out):,}")
    print(f"total chars  : {len(text):,}")
    print(f"  CJK shares : {cjk_total / len(text):.1%}")
    print(f"distinct     : {len(set(text) - {chr(10)})} "
          f"(CJK {len({c for c in text if chr(0x4E00) <= c <= chr(0x9FFF)})})")
    print(f"output       : {out} ({out.stat().st_size / 1024 / 1024:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
