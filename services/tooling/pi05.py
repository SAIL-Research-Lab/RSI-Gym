"""Serve RLinf Pi0.5 for LIBERO or RoboDojo with one prediction response format."""
import argparse
from dataclasses import replace
import time
from uuid import uuid4

import numpy as np


# The converted 59999 checkpoint uses relative arm joints and absolute grippers.
ARM_DELTAS = (True,) * 6 + (False,)


def _arm_mask(pipeline, transform_type):
    """Change only this model's relative-joint mask, never global OpenPI classes."""
    matches = [t for t in pipeline if isinstance(t, transform_type)]
    if len(matches) != 1 or tuple(matches[0].mask or ()) != (True,) * 12 + (False,) * 2:
        raise ValueError(f"unexpected RLinf {transform_type.__name__} layout")
    return [replace(t, mask=ARM_DELTAS * 2) if t is matches[0] else t for t in pipeline]


def predict_chunk(model, obs, options):
    import torch

    options = options or {}
    kwargs = {"mode": options.get("mode", "eval")}
    seed = options.get("seed")
    if seed is not None:
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        kwargs["rng"] = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)

    start = time.perf_counter()
    with torch.no_grad():
        actions, _ = model.predict_action_batch(obs, **kwargs)
    elapsed = time.perf_counter() - start
    if hasattr(actions, "detach"):
        actions = actions.detach().cpu().numpy()
    actions = np.asarray(actions, dtype=np.float32)
    return {"actions": actions, "forward_id": uuid4().hex,
            "prediction_horizon_steps": int(model.config.action_horizon),
            "execution_horizon_steps": actions.shape[1], "inference_elapsed_s": elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embodiment", choices=("libero", "robodojo"), default="libero")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--norm-stats-path")
    parser.add_argument("--transport", choices=("http", "socket"), default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()

    from components.models.openpi.server import PI05_EMBODIMENTS, Pi05VLAFacade

    if args.embodiment == "libero":
        # Keep the RLinf evaluation setup used by the deployed LIBERO checkpoint.
        PI05_EMBODIMENTS["libero"]["openpi"].update(torch_compile=False, use_dsrl=False)

    class Policy(Pi05VLAFacade):
        def predict(self, obs, options=None):
            return predict_chunk(self._model, obs, options)

    policy = Policy(embodiment=args.embodiment, model_path=args.checkpoint,
                    norm_stats_path=args.norm_stats_path)
    if args.embodiment == "robodojo":
        from openpi import transforms

        model = policy._model
        inputs = model._input_transform_fn.transforms
        outputs = model._output_transform_fn.transforms
        if not any(isinstance(t, transforms.Normalize) and t.norm_stats is not None for t in inputs):
            raise ValueError("missing RoboDojo normalization statistics for this checkpoint")
        model.setup_transforms(_arm_mask(inputs, transforms.DeltaActions),
                               _arm_mask(outputs, transforms.AbsoluteActions))
    policy.serve(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
