import json

import requests

DIAL_EMBEDDINGS = 'https://ai-proxy.lab.epam.com/openai/deployments/{model}/embeddings'


#TODO:
# ---
# https://dialx.ai/dial_api#operation/sendEmbeddingsRequest
# ---
# Implement DialEmbeddingsClient:
# - constructor should apply deployment name and api key
# - create method `get_embeddings` that will generate embeddings for input list (don't forget about dimensions)
#   with Embedding model and return back a dict with indexed embeddings (key is index from input list and value vector list)

class DialEmbeddingsClient:
    _endpoint: str
    _api_key: str

    def __init__(self, deployment_name: str, api_key: str | None = None):
        if not api_key or api_key.strip() == "":
            # fallback to constants if available
            try:
                from task._constants import API_KEY
                api_key = API_KEY
            except Exception:
                api_key = None

        if not api_key or api_key.strip() == "":
            raise ValueError("API key cannot be null or empty")

        if not deployment_name or deployment_name.strip() == "":
            raise ValueError("Deployment name cannot be null or empty")

        self._endpoint = DIAL_EMBEDDINGS.format(model=deployment_name)
        self._api_key = api_key

    def get_embeddings(self, inputs: list[str], dimensions: int = 1536, timeout: int = 60) -> dict:
        """Generate embeddings for a list of input strings.

        Returns a dict mapping input index -> embedding list.
        """
        if not inputs or len(inputs) == 0:
            raise ValueError("`inputs` must be a non-empty list of strings")

        headers = {
            "api-key": self._api_key,
            "Content-Type": "application/json"
        }

        request_data = {
            "input": inputs
        }

        response = requests.post(url=self._endpoint, headers=headers, json=request_data, timeout=timeout)

        if response.status_code != 200:
            raise Exception(f"HTTP {response.status_code}: {response.text}")

        data = response.json()
        items = data.get("data", [])
        if not items:
            raise ValueError("No embedding data present in response")

        result: dict[int, list[float]] = {}
        for item in items:
            idx = item.get("index")
            emb = item.get("embedding")
            if emb is None:
                raise ValueError(f"No embedding found for index {idx}")
            if dimensions and len(emb) != dimensions:
                raise ValueError(f"Embedding dimension mismatch for index {idx}. Expected {dimensions}, got {len(emb)}")
            result[int(idx)] = emb

        return result


# Hint:
#  Response JSON:
#  {
#     "data": [
#         {
#             "embedding": [
#                 0.19686688482761383,
#                 ...
#             ],
#             "index": 0,
#             "object": "embedding"
#         }
#     ],
#     ...
#  }
