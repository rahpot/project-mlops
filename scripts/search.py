import json
import os
import sys
from pathlib import Path
from urllib.request import Request, urlopen

import faiss
import numpy as np

from embed import CLIPEncoder
from gallery import write_gallery


def search_vector(vector):
    payload = {"inputs": [{
        "name": "EMBEDDING",
        "shape": list(vector.shape),
        "datatype": "FP32",
        "data": vector.tolist(),
    }]}
    url = os.environ.get("TRITON_URL", "http://triton:8000")
    request = Request(f"{url}/v2/models/fashion_search/infer",
                      data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=30) as response:
        return json.load(response)["outputs"][0]["data"]


def main():
    query_path = Path(sys.argv[1])
    vector = CLIPEncoder().encode([query_path])[0]
    ids = search_vector(vector)
    artifacts = Path("/artifacts")
    catalog = json.loads((artifacts / "catalog.json").read_text(encoding="utf-8"))
    index = faiss.read_index(str(artifacts / "catalog.faiss"))
    query = vector.astype(np.float64)
    query = (query / np.linalg.norm(query)).astype(np.float32)
    results = []
    for image_id in ids:
        relative_path = catalog[image_id]
        score = float(np.dot(query, index.reconstruct(image_id)))
        results.append((image_id, Path("/data") / relative_path, score))
        print(image_id, relative_path, f"{score:.4f}")

    output = artifacts / "results.html"
    write_gallery(output, query_path, results)
    print(f"Gallery: {output}")


if __name__ == "__main__":
    main()
