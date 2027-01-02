"""VLM backend (the diagnoser): Gemini on the OpenAI-compatible gateway.

Calls go through :mod:`harnesspai.agents.llm`. Gemini (configs/models.yaml ``vlm``)
is the only model on the gateway that accepts ``video_url`` mp4 input, so it
owns every "watch the video / look at the image" call. It must go through the
gpt-style gateway, never an Anthropic endpoint.
"""

from __future__ import annotations

import os
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from capx.utils.video_utils import _encode_video_base64

from harnesspai import config
from harnesspai.agents.llm import ModelQueryArgs, query_model

__all__ = [
    "ModelQueryArgs", "query_model", "build_vdm_args", "api_keys", "ensure_api_key",
    "encode_video_base64", "mp4_to_data_url",
    "DEFAULT_VDM_MODEL", "DEFAULT_VDM_URL",
]

# configs/models.yaml `vlm`; VDM_MODEL overrides the model.
_VLM_CFG = config.models()["vlm"]
DEFAULT_VDM_MODEL = os.environ.get("VDM_MODEL") or _VLM_CFG["model"]
DEFAULT_VDM_URL = _VLM_CFG["url"]

_NO_PROXY = [str(h) for h in _VLM_CFG.get("no_proxy") or []]

encode_video_base64 = _encode_video_base64


def api_keys() -> list[str]:
    """Gateway keys: ``API_KEY``, then ``API_KEYS`` (comma-separated), then
    ``vlm.api_keys`` from configs/models.yaml + configs/local.yaml. The gateway
    throttles a single key under bursts, so callers may rotate."""
    keys: list[str] = []
    for raw in [os.environ.get("API_KEY", ""), *os.environ.get("API_KEYS", "").split(","),
                *(str(k) for k in _VLM_CFG.get("api_keys") or [])]:
        k = raw.strip()
        if k and not k.startswith("$") and k not in keys:
            keys.append(k)
    return keys


def ensure_api_key() -> str | None:
    """Make sure ``API_KEY`` is set (falling back to the first ``API_KEYS`` entry)."""
    keys = api_keys()
    if keys:
        os.environ.setdefault("API_KEY", keys[0])
        return os.environ["API_KEY"]
    return None


def build_vdm_args(
    model: str = DEFAULT_VDM_MODEL,
    server_url: str | None = None,
    api_key: str | None = None,
    *,
    max_tokens: int = 2048,
    temperature: float = 0.2,
    timeout: float = 180.0,
) -> ModelQueryArgs:
    """ModelQueryArgs for the Gemini VDM, routed to the gpt-style gateway.

    Precedence: explicit arg > env (``VDM_URL``/``VDM_KEY`` or
    ``GATEWAY``/``API_KEY``) > configs/models.yaml (+ local.yaml) ``vlm``.
    """
    for k in ("no_proxy", "NO_PROXY"):
        cur = [h for h in os.environ.get(k, "").split(",") if h]
        missing = [h for h in _NO_PROXY if h not in cur]
        if missing:
            os.environ[k] = ",".join(cur + missing)

    url = (server_url
           or os.environ.get("VDM_URL")
           or os.environ.get("GATEWAY")
           or DEFAULT_VDM_URL)
    key = (api_key
           or os.environ.get("VDM_KEY")
           or next(iter(api_keys()), ""))
    return ModelQueryArgs(
        model=model,
        server_url=url,
        api_key=key or None,
        max_tokens=max_tokens,
        temperature=temperature,
        stream=True,            # keeps the connection alive for long video calls
        timeout=timeout,
    )


def mp4_to_data_url(video_path: str | Path, max_frames: int = 48, fps: int = 10) -> str:
    """Re-encode an mp4 to a base64 data URL with a bounded frame count.

    Re-encoding (rather than base64-ing the file) keeps frame count and size within
    the gateway's limits regardless of how the source mp4 was rendered.
    """
    reader = imageio.get_reader(str(video_path))
    total = reader.count_frames()
    if total == 0:
        raise ValueError(f"empty video {video_path}")
    if total > max_frames:
        idx = np.linspace(0, total - 1, max_frames).astype(int)
        frames = [reader.get_data(int(i)) for i in idx]
    else:
        frames = [reader.get_data(i) for i in range(total)]
    reader.close()
    return _encode_video_base64(frames, fps=fps)
