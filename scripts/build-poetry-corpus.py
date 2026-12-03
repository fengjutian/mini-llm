#!/usr/bin/env python3
"""Build a classical-Chinese poetry corpus from chinese-poetry/chinese-poetry.

The repository stores each dynasty as numbered JSON files. We download them once
into datasets/zh/poetry-raw/, cache them, and render one poem per block:

    静夜思 李白
    床前明月光，疑是地上霜。
    举头望明月，低头思故乡。
    <blank line>

Titles and authors are kept on purpose: a 700k-parameter model can learn to emit
"title author" and then verses, which makes the samples far more convincing than
bare verse lines.

Usage:
    python scripts/build-poetry-corpus.py                    # ~10 MB, default
    python scripts/build-poetry-corpus.py --target-mb 3
    python scripts/build-poetry-corpus.py --out datasets/zh/poetry-3mb.txt

Downloads use raw.githubusercontent.com (no API rate limit for content). The API
is only used to list directory contents.
"""

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

REPO = "chinese-poetry/chinese-poetry"
BRANCH = "master"
RAW = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/"
API = f"https://api.github.com/repos/{REPO}/contents/"

# Order matters: the most characteristic collections come first, so a small
# --target-mb still produces a coherent corpus.
SOURCES = ["宋词", "元曲", "诗经", "楚辞", "蒙学", "全唐诗", "宋诗", "五代诗词"]

UA = {"User-Agent": "mini-llm-study/0.1"}


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def list_dir(name: str) -> list[dict]:
    payload = json.loads(fetch(API + urllib.parse.quote(name)))
    if not isinstance(payload, list):
        raise RuntimeError(f"unexpected listing for {name}: {payload}")
    return [item for item in payload if item["type"] == "file" and item["name"].endswith(".json")]


def download(cache: Path, name: str, item: dict) -> Path:
    target = cache / name / item["name"]
    if target.exists() and target.stat().st_size == item["size"]:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    url = RAW + urllib.parse.quote(f"{name}/{item['name']}")
    target.write_bytes(fetch(url))
    return target


def walk_strings(value):
    """Yield every string reachable from a parsed JSON document."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from walk_strings(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key in {"title", "author", "rhythmic", "chapter", "section", "content", "paragraphs", "text"}:
                yield from walk_strings(item)


def render(document) -> list[str]:
    """Turn one JSON document into zero or more poem blocks."""
    records = document if isinstance(document, list) else [document]
    blocks = []

    for record in records:
        if not isinstance(record, dict):
            continue

        paragraphs = record.get("paragraphs") or record.get("content") or record.get("text")
        if isinstance(paragraphs, str):
            paragraphs = [paragraphs]
        if not isinstance(paragraphs, list) or not paragraphs:
            continue

        verses = [str(paragraph).strip() for paragraph in paragraphs if str(paragraph).strip()]
        if not verses:
            continue

        title = str(record.get("title") or record.get("rhythmic") or "").strip()
        author = str(record.get("author") or "").strip()
        header = " ".join(part for part in (title, author) if part)

        block = ([header] if header else []) + verses
        blocks.append(("\n".join(block)).strip())

    return blocks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-mb", type=float, default=10.0)
    parser.add_argument("--out", default="datasets/zh/poetry.txt")
    parser.add_argument("--cache", default="datasets/zh/poetry-raw")
    parser.add_argument(
        "--min-freq",
        type=int,
        default=20,
        help="drop poems that use a character seen fewer than N times; "
        "keeps the character vocabulary affordable for a small model",
    )
    parser.add_argument(
        "--shuffle",
        type=int,
        default=0,
        help="shuffle poems with this seed before writing; the trainer holds out "
        "the tail 10%, so an unshuffled corpus makes the validation split a "
        "different dynasty from the training split",
    )
    parser.add_argument(
        "--only",
        default="",
        help="comma-separated subset of collections to use, e.g. '全唐诗' or "
        "'宋词,元曲'; default is all of them in SOURCES order",
    )
    args = parser.parse_args()

    out = Path(args.out)
    cache = Path(args.cache)
    limit = int(args.target_mb * 1024 * 1024)

    blocks: list[str] = []
    seen: set[str] = set()
    written = 0
    used_files = 0

    sources = [name.strip() for name in args.only.split(",") if name.strip()] or SOURCES

    for name in sources:
        if written >= limit:
            break
        try:
            items = list_dir(name)
        except Exception as error:                       # noqa: BLE001 - report and continue
            print(f"  skip {name}: {error}", file=sys.stderr)
            continue

        items.sort(key=lambda item: item["name"])
        for item in items:
            if written >= limit:
                break
            try:
                path = download(cache, name, item)
                document = json.loads(path.read_text(encoding="utf-8"))
            except Exception as error:                   # noqa: BLE001
                print(f"  skip {name}/{item['name']}: {error}", file=sys.stderr)
                continue

            used_files += 1
            for block in render(document):
                if block in seen:
                    continue
                seen.add(block)
                blocks.append(block)
                written += len(block.encode("utf-8")) + 1
                if written >= limit:
                    break

        print(f"  {name}: {written / 1024 / 1024:.2f} MB so far")

    text = "\n\n".join(blocks) + "\n"

    # Character-level vocabularies grow with every rare character. 全唐诗 alone
    # has 10k+ distinct characters, most of them once; that would spend more
    # parameters on the embedding table than on the transformer. Drop the poems
    # that need them instead of keeping a 10k-way softmax.
    if args.min_freq > 1:
        counts: dict[str, int] = {}
        for character in text:
            counts[character] = counts.get(character, 0) + 1
        common = {character for character, count in counts.items() if count >= args.min_freq}
        kept = [block for block in blocks if all(character in common for character in block)]
        dropped = len(blocks) - len(kept)
        blocks = kept
        text = "\n\n".join(blocks) + "\n"
        print(f"  min-freq {args.min_freq}: dropped {dropped:,} poems, "
              f"kept {len(blocks):,}")

    if args.shuffle:
        import random

        random.Random(args.shuffle).shuffle(blocks)
        text = "\n\n".join(blocks) + "\n"
        print(f"  shuffled with seed {args.shuffle}")

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)

    poems = len(blocks)
    cjk = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    distinct = {c for c in text if c != "\n"}
    print(f"files used   : {used_files}")
    print(f"poems        : {poems:,}")
    print(f"total chars  : {len(text):,} ({out.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"  CJK share  : {cjk / len(text):.1%}")
    print(f"distinct     : {len(distinct)} (CJK {len({c for c in distinct if chr(0x4E00) <= c <= chr(0x9FFF)})})")
    print(f"output       : {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
