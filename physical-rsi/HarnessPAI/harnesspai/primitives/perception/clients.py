"""SAM3 / Molmo service clients (perception primitives).

Callers depend on ``harnesspai.primitives`` rather than on ``capx.integrations``
directly. Endpoints follow configs/services.yaml.

Upstream capx pins the SAM3 client to ``127.0.0.1:8114``; one SAM3 server runs per
GPU here, so the SAM3 clients below read ``SAM3_SERVICE_URL`` (set per rollout
worker) at construction time and reuse capx's wire helpers. Molmo takes its
endpoint as ``base_url``; when omitted it reads ``MOLMO_SERVICE_URL``.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image

from capx.integrations.vision import molmo as _molmo
from capx.integrations.vision import sam3 as _sam3
from capx.utils.serve_utils import post_with_retries

__all__ = ["init_molmo", "init_sam3", "init_sam3_point_prompt"]


def _sam3_url() -> str:
    return os.environ.get("SAM3_SERVICE_URL", _sam3.SERVICE_URL).rstrip("/")


def init_molmo(base_url: str | None = None, **kwargs: Any):
    """Molmo pointing client; ``base_url`` defaults to ``MOLMO_SERVICE_URL``."""
    if base_url is None:
        base_url = os.environ.get("MOLMO_SERVICE_URL", _molmo.SERVICE_URL)
    return _molmo.init_molmo(base_url=base_url, **kwargs)


def init_sam3(
    checkpoint_path: str | None = None,
    device: str = "cuda",
    model_type: str = "vit_l",
) -> Any:
    """``segment_fn(image, text_prompt) -> [{"mask", "box", "score", "label"}]``.

    Arguments are ignored in client mode (kept for capx signature compatibility).
    """
    service_url = _sam3_url()

    def segment_fn(
        image: np.ndarray | Image.Image,
        text_prompt: str,
        box_prompt: Sequence[float] | None = None,
    ) -> list[dict[str, Any]]:
        payload = {"image_base64": _sam3._encode_image(image), "text_prompt": text_prompt}
        try:
            results_data = post_with_retries(f"{service_url}/segment", payload)["results"]
        except Exception as e:
            print(f"Failed to communicate with SAM3 service at {service_url}: {e}")
            return []
        if not results_data:
            print(f"SAM3 returned no results for prompt: '{text_prompt}'")
            return []
        return [
            {
                "mask": _sam3._decode_mask(item["mask_base64"], tuple(item["shape"])).astype(bool),
                "box": item["box"],
                "score": item["score"],
                "label": item["label"],
            }
            for item in results_data
        ]

    return segment_fn


def init_sam3_point_prompt(device: str = "cuda") -> Any:
    """``point_prompt_fn(image, (x, y)) -> [{"mask", "score"}]``."""
    service_url = _sam3_url()

    def point_prompt_fn(
        image: np.ndarray | Image.Image, point_coords: tuple[float, float]
    ) -> list[dict[str, Any]]:
        payload = {"image_base64": _sam3._encode_image(image), "point_coords": point_coords}
        try:
            resp = post_with_retries(f"{service_url}/segment_point", payload)
        except RuntimeError as e:
            raise RuntimeError(f"Failed to communicate with SAM3 service at {service_url}: {e}")
        masks = _sam3._decode_mask(
            resp.get("masks_base64", ""),
            tuple(resp.get("masks_shape", (0, 0, 0))),
            dtype=np.dtype(resp.get("masks_dtype", "float32")),
        ).astype(bool)
        return [{"mask": m, "score": s} for m, s in zip(masks, resp.get("scores", []))]

    return point_prompt_fn
