import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from urllib.error import HTTPError

from embed import CLIPEncoder
from search import search_vector

DATA = Path("/data")
CATALOG = Path("/artifacts/catalog.json")


def photo_hash(path):
    return hashlib.sha256((DATA / path).read_bytes()).digest()


def holdout_queries(catalog, count):
    catalog_ids = {path: image_id for image_id, path in enumerate(catalog)}
    products = defaultdict(list)
    for split in ("train", "test"):
        with (DATA / f"Ebay_{split}.txt").open(encoding="utf-8") as source:
            next(source)
            for row in source:
                _, product_id, _, path = row.split(maxsplit=3)
                products[int(product_id)].append(path.strip())

    catalog_hashes = {photo_hash(path) for path in catalog}
    queries = []
    for _, paths in sorted(products.items()):
        expected = sorted(catalog_ids[path] for path in paths if path in catalog_ids)
        if not expected:
            continue
        for path in sorted(paths):
            if path not in catalog_ids and photo_hash(path) not in catalog_hashes:
                queries.append((path, expected))
                break
        if len(queries) == count:
            return queries
    raise SystemExit(f"Found only {len(queries)} held-out products with matches in the catalog")


def checked_search(vector, catalog_size):
    ids = search_vector(vector)
    if len(ids) != 5 or len(set(ids)) != 5 or any(
        type(image_id) is not int or not 0 <= image_id < catalog_size for image_id in ids
    ):
        raise SystemExit(f"Expected five distinct catalog IDs, got {ids}")
    return ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    if not 10 <= args.count <= len(catalog):
        parser.error("--count must be between 10 and the catalog size")

    queries = holdout_queries(catalog, args.count)
    for path, expected in queries:
        print(f"Ground truth: {path} -> {expected}")

    encoder = CLIPEncoder()
    self_ids = random.Random(0).sample(range(len(catalog)), args.count)
    self_vectors = encoder.encode([DATA / catalog[image_id] for image_id in self_ids])
    try:
        search_vector(self_vectors[0][:-1])
    except HTTPError as error:
        if error.code != 400:
            raise
        print("Invalid dimensions: HTTP 400")
    else:
        raise SystemExit("Triton accepted a vector with invalid dimensions")

    correct = 0
    for image_id, vector in zip(self_ids, self_vectors):
        ids = checked_search(vector, len(catalog))
        correct += ids[0] == image_id
        print(f"Self-match: expected={image_id}, top5={ids}")
    print(f"Self-match top-1: {correct}/{args.count}")

    hits = 0
    query_vectors = encoder.encode([DATA / path for path, _ in queries])
    for (path, expected), vector in zip(queries, query_vectors):
        ids = checked_search(vector, len(catalog))
        hit = bool(set(expected).intersection(ids))
        hits += hit
        print(f"Holdout: {path}, expected={expected}, top5={ids}, hit={hit}")
    print(f"Hit@5: {hits}/{args.count} ({hits / args.count:.1%})")
    if correct != args.count:
        raise SystemExit("At least one indexed photo did not find itself first")


if __name__ == "__main__":
    main()
