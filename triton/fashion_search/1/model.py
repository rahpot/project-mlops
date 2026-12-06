import faiss
import numpy as np
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args):
        self.index = faiss.read_index("/artifacts/catalog.faiss")
        if self.index.d != 512 or self.index.ntotal < 5:
            raise ValueError("Expected a 512-dimensional index with at least five entries")

    def execute(self, requests):
        responses = []
        for request in requests:
            vector = pb_utils.get_input_tensor_by_name(request, "EMBEDDING").as_numpy()
            norm = float(np.linalg.norm(vector.astype(np.float64)))
            if vector.shape != (512,) or not np.isfinite(norm) or norm == 0:
                responses.append(pb_utils.InferenceResponse(
                    error=pb_utils.TritonError("Expected a finite nonzero FP32[512] vector")
                ))
                continue
            query = (vector.astype(np.float64) / norm).astype(np.float32).reshape(1, 512)
            _, ids = self.index.search(query, 5)
            responses.append(pb_utils.InferenceResponse(
                output_tensors=[pb_utils.Tensor("NEIGHBOR_IDS", ids[0])]
            ))
        return responses
