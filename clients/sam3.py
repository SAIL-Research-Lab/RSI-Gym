"""Segmentation RPC backed by the existing SAM3 HTTP provider."""
import base64
import io

import numpy as np
from PIL import Image

from clients.http import HttpClient


class Sam3RPC:
    def __init__(self, url):
        self.client = HttpClient(url)

    def call(self, method, args=(), kwargs=None, *, timeout_s=None):
        if method == "healthz":
            return self.client.request("/healthz")
        if method not in {"sam3.segment", "segment"}:
            raise ValueError(f"unsupported SAM3 operation: {method}")
        body = dict(kwargs or {})
        image = body["image_base64"]
        minimum = float(body.get("min_score", .2))
        if body.get("text_prompt"):
            response = self.client.request("/segment", {"image_base64": image,
                "text_prompt": body["text_prompt"]})
            results = response["results"]
            if not results:
                return {"found": False, "reason": "SAM3 found no mask"}
            best = max(results, key=lambda item: item["score"])
            mask = np.frombuffer(base64.b64decode(best["mask_base64"], validate=True),
                                 dtype=np.uint8).reshape(best["shape"]) > 0
            score, box = float(best["score"]), best.get("box")
        else:
            row, col = body["point"]
            response = self.client.request("/segment_point", {"image_base64": image,
                "point_coords": [col, row]})
            scores = response["scores"]
            if not scores:
                return {"found": False, "reason": "SAM3 found no mask"}
            index = int(np.argmax(scores))
            dtype = np.dtype(response["masks_dtype"])
            if dtype.kind not in "biuf":
                raise ValueError("SAM3 returned a non-numeric mask")
            masks = np.frombuffer(base64.b64decode(response["masks_base64"], validate=True),
                                  dtype=dtype).reshape(response["masks_shape"])
            mask, score, box = masks[index] > 0, float(scores[index]), None
        if score < minimum or not mask.any():
            return {"found": False, "score": score, "reason": "no mask above min_score"}
        if box is None:
            rows, cols = np.where(mask)
            box = [int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1]
        buffer = io.BytesIO()
        Image.fromarray(mask.astype(np.uint8) * 255).save(buffer, format="PNG")
        return {"found": True, "score": score, "box": box,
                "mask_png_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
                "mask_shape": list(mask.shape)}
