import argparse
import hashlib
import json
from pathlib import Path

import faiss
import numpy as np

from embed import CLIPEncoder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, default=Path("/data"))
    parser.add_argument("--limit", type=int, default=100_000)
    parser.add_argument("--exclude", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    if args.limit < 5:
        parser.error("--limit must be at least 5")

    seen = {hashlib.sha256(path.read_bytes()).digest() for path in args.exclude}
    paths = []
    for path in sorted(args.images.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        digest = hashlib.sha256(path.read_bytes()).digest()
        if digest not in seen:
            seen.add(digest)
            paths.append(path)
            if len(paths) == args.limit:
                break
    if len(paths) != args.limit:
        parser.error(f"Found {len(paths)} unique images, need {args.limit}")

    encoder = CLIPEncoder()
    print(f"Encoding {len(paths)} images on {encoder.device}", flush=True)
    index = faiss.IndexIDMap2(faiss.IndexFlatIP(512))
    for start in range(0, len(paths), 32):
        vectors = encoder.encode(paths[start:start + 32])
        ids = np.arange(start, start + len(vectors), dtype=np.int64)
        index.add_with_ids(vectors, ids)
        if index.ntotal % 3200 == 0:
            print(f"Encoded {index.ntotal}/{len(paths)} images", flush=True)
    out = Path("/artifacts")
    faiss.write_index(index, str(out / "catalog.faiss"))
    catalog = [path.relative_to(args.images).as_posix() for path in paths]
    (out / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False), encoding="utf-8")
    print(f"Vectors: {index.ntotal}, dimension: {index.d}, unique IDs: {len(catalog)}")


if __name__ == "__main__":
    main()
