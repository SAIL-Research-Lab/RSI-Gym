"""Orchestrate the perception-debugging stage over LIBERO-10 tasks × episodes.

Per task, ONE prompts.json is evolved; the ep 50–65 ready-frames are the
multi-sample validation set (placement noise). A task converges when Gemini
passes every noun/relation on every ep's ready-frame.

Pipeline per task (idempotent / resumable, mirrors stages/capability/harness):

  1. parse original instruction -> {nouns, relations}      (parse_task)
  2. seed prompts.json if absent                           (perceive.seed_prompts)
  3. for each ep: mp4 -> ready-frame (Gemini picks frame)  (frames)
  4. evolution loop (bounded rounds):
       for each ep ready-frame:
         SAM-all + Molmo nouns + SAM/Molmo relations        (perceive)
         Gemini verify -> pass/fail per item                (gemini_verify)
       if all eps all-pass: converged
       else: codex edits prompts.json from the failures      (evolve)
  5. write per-ep perception JSON + overlay, evolution.log, then REPORT.md

Run in the ``libero`` env with SAM3 + Molmo (configs/services.yaml) and API_KEY up.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from harnesspai.i18n import t
from harnesspai.evolution.stages.perception import evolve as evolve_mod
from harnesspai.evolution.stages.perception import frames as frames_mod
from harnesspai.evolution.stages.perception import gemini_verify as verify_mod
from harnesspai.evolution.stages.perception import parse_task as parse_mod
from harnesspai.evolution.stages.perception import perceive as perceive_mod

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("perceive.harness")

from harnesspai import config, layout
from harnesspai.infra import services

_REPO = config.ROOT
DEFAULT_OUT = layout.stage_dir("libero_10", "perception")
_VARIANTS = ("swap", "task")


@dataclass
class PerceiveConfig:
    tasks: list[int] = field(default_factory=lambda: list(range(10)))
    ep_start: int = 50
    ep_end: int = 66            # exclusive -> ep 50..65 (16 eps)
    n_candidates: int = 10      # first frames handed to Gemini for ready-pick
    max_rounds: int = 6         # codex evolution rounds upper bound
    out_dir: Path = DEFAULT_OUT
    rollouts_dir: Path | None = None
    task_prompts_json: Path | None = None  # None -> parse_task default (libero_10)
    instruction_field: str = "original"     # original (base/swap) | task_perturbed (task)
    scene_label_dir: Path | None = None     # 2_perception/scene_label/ (noun->bbox gold standard)
    expert_dir: Path | None = None          # 0_expert/ (noun->appearance)
    joint: bool = False                     # run base+swap+task eps together in one loop
    codex_model: str | None = None
    max_all_masks: int = 40
    endpoints: list[tuple[str, str]] | None = None   # None -> FLEET_ENDPOINTS

    def task_dir(self, task_id: int) -> Path:
        return Path(self.out_dir) / f"task{task_id}"


# --------------------------------------------------------------------------- #
# vision endpoints — the fleet serves SAM3 + Molmo per GPU (configs/services.yaml).
# No SAM2 (segment-everything) is served, so noun grounding uses SAM3 text masks.
# --------------------------------------------------------------------------- #
# (sam3_url, molmo_url) per GPU in services.yaml `fleet_gpus`.
FLEET_ENDPOINTS: list[tuple[str, str]] = [
    (services.endpoint("sam3", g), services.endpoint("molmo", g) + "/v1")
    for g in services.fleet_gpus()
]


def build_vision(sam3_url: str, molmo_url: str):
    """Build (sam_text_fn, sam_point_fn, molmo_fn) bound to one GPU's endpoints.

    ``init_sam3`` reads ``SAM3_SERVICE_URL`` at construction time, so we set it
    just before building; ``init_molmo`` takes ``base_url`` directly. Returns a
    dict consumed by ``run_task``. ``sam_point_fn`` enables SAM3 point-prompt
    segmentation (finer-grained than text-prompt).
    """
    from harnesspai.primitives.perception.clients import init_sam3, init_sam3_point_prompt
    from harnesspai.primitives.perception.clients import init_molmo
    os.environ["SAM3_SERVICE_URL"] = sam3_url
    sam_text_fn = init_sam3()
    sam_point_fn = init_sam3_point_prompt()
    molmo_fn = init_molmo(base_url=molmo_url)
    return {"sam_text_fn": sam_text_fn, "sam_point_fn": sam_point_fn,
            "molmo_fn": molmo_fn,
            "sam_all_fn": None, "sam3_url": sam3_url, "molmo_url": molmo_url}


def build_vision_fleet(
    endpoints: list[tuple[str, str]] | None = None,
) -> list[dict]:
    """Build one vision client per fleet endpoint (7 GPUs -> 7 clients).

    For episode-level parallelism: ``ThreadPoolExecutor`` with one client per episode
    (round-robin). Each client's ``sam_text_fn``/``molmo_fn`` closures bind their
    endpoint URL at construction (they do NOT read ``SAM3_SERVICE_URL`` at call time),
    so the clients are safe to use concurrently AFTER serial construction. Build them
    serially (``build_vision`` mutates the ``SAM3_SERVICE_URL`` env var each call); use
    them in parallel.
    """
    eps = endpoints or FLEET_ENDPOINTS
    return [build_vision(sam3_url, molmo_url) for sam3_url, molmo_url in eps]


def _load_expert(expert_dir: Path | None, task_id: int) -> str:
    """Load the 0_expert taskN.md (noun->appearance description).

    Returns "" if absent. codex uses this to know e.g. "alphabet soup = blue can".
    """
    if not expert_dir:
        return ""
    p = Path(expert_dir) / f"task{task_id}.md"
    if not p.is_file():
        return ""
    try:
        return p.read_text(encoding="utf-8")
    except OSError:
        return ""


def _load_labeled_image(scene_label_dir: Path | None, task_id: int):
    """Load the 2_perception/scene_label labeled.png (gold-standard bbox+name annotated frame).

    Returns a PIL Image (for Gemini verify cross-check) or None if absent.
    """
    if not scene_label_dir:
        return None
    p = Path(scene_label_dir) / f"task{task_id}" / "labeled.png"
    if not p.is_file():
        return None
    try:
        return Image.open(p).convert("RGB")
    except OSError:
        return None


def _base_bench_name(cfg: "PerceiveConfig") -> str:
    """The base bench key for the current bench (strip _swap/_task suffix).

    libero_object_swap -> libero_object. Used so all three variants share one
    perceive_taskN.py in the BASE out_dir.
    """
    # bench name isn't stored on cfg; derive it from runs/<bench>/<suite>/2_perception
    return _base_out_dir(cfg).parent.name


def _base_out_dir(cfg: "PerceiveConfig") -> Path:
    """The BASE 2_perception dir (variants live in its swap/ task/ subdirs)."""
    out = Path(cfg.out_dir)
    return out.parent if out.name in _VARIANTS else out


def cfg_variant_name(cfg: "PerceiveConfig") -> str:
    """The variant name (base/swap/task) of this config, from the out_dir subdir."""
    name = Path(cfg.out_dir).name
    return name if name in _VARIANTS else "base"


def args_bench_name(cfg: "PerceiveConfig") -> str:
    """Best-effort: the base bench name for this config (for BENCHES lookup)."""
    from harnesspai.evolution.stages.perception.benches import BENCHES
    base_out = _base_out_dir(cfg)
    for name, b in BENCHES.items():
        if b.out_dir == base_out:
            return name
    return list(BENCHES)[0]


def _collect_variant_targets(cfg: "PerceiveConfig", task_id: int) -> list[dict[str, Any]]:
    """Collect base/swap/task instructions + nouns for ONE task.

    Reads the task_library task_prompts.json (shared by all variants) and the
    2_perception/scene_label (which lists all nouns for the task, including the perturbed
    object). Returns [{variant, instruction, nouns}]. swap uses the same
    instruction as base (swap perturbs positions, not objects).
    """
    try:
        from harnesspai.evolution.stages.perception.parse_task import instruction_for
        pj = cfg.task_prompts_json
        all_nouns: list[str] = []
        out: list[dict[str, Any]] = []
        base_lang = instruction_for(task_id, "original", pj)
        out.append({"variant": "base", "instruction": base_lang, "nouns": all_nouns})
        task_lang = instruction_for(task_id, "task_perturbed", pj)
        if task_lang and task_lang != base_lang:
            out.append({"variant": "task", "instruction": task_lang, "nouns": all_nouns})
        out.append({"variant": "swap", "instruction": base_lang, "nouns": all_nouns,
                    "note": "positions perturbed, same objects as base"})
        return out
    except Exception as e:  # noqa: BLE001
        log.warning("[task%d] could not collect variant targets: %s", task_id, e)
        return []


def _normalize_task_result(result: dict[str, Any], frame: np.ndarray) -> dict[str, Any]:
    """Normalize a perceive_taskN.perceive() return into the shape render_overlay
    + verify_frame expect.

    Ensures each noun has noun_mask/point/point_in_mask/found/grounding and each
    relation has landmark_mask/obj_located/landmark_located. Fills defaults for
    missing fields so a buggy generated file degrades gracefully instead of
    crashing the verifier/overlay.
    """
    r = dict(result)
    nouns = []
    for n in (r.get("nouns") or []):
        if not isinstance(n, dict):
            continue
        nouns.append({
            "noun": n.get("noun", ""),
            "point": n.get("point"),
            "phrasing": n.get("phrasing", n.get("grounding", "")),
            "sam_text": n.get("sam_text", ""),
            "sam_score": n.get("sam_score", 0),
            "point_in_mask": bool(n.get("point_in_mask", False)),
            "found": bool(n.get("found", n.get("point") is not None)),
            "located": bool(n.get("located", n.get("point") is not None)),
            "from_cache": False,
            "on_mask": -1,
            "grounding": n.get("grounding", "task_code"),
            "identified": bool(n.get("identified", False)),
            "rgb": n.get("rgb"),
            "color_dist": n.get("color_dist"),
            "noun_mask": n.get("mask"),
        })
    r["nouns"] = nouns
    rels = []
    for rel in (r.get("relations") or []):
        if not isinstance(rel, dict):
            continue
        lm_mask = rel.get("landmark_mask")
        lm_located = bool(rel.get("landmark_located", False))
        # landmark_score: if the code didn't set it, infer from the mask — a
        # present non-empty mask means the landmark WAS located (score 0 means
        # "not found" to the Gemini verifier, which would wrongly fail a present
        # mask). Default to 1.0 when a valid mask exists, else 0.
        lm_score = rel.get("landmark_score")
        if lm_score is None:
            lm_score = 1.0 if (lm_mask is not None and getattr(lm_mask, "any", lambda: False)()) else 0.0
        lm_score = float(lm_score)
        if lm_located and lm_score == 0.0 and lm_mask is not None and getattr(lm_mask, "any", lambda: False)():
            lm_score = 1.0   # located + valid mask but score 0 → fix the score
        rels.append({
            "obj": rel.get("obj", ""), "relation": rel.get("relation", ""),
            "landmark": rel.get("landmark", ""),
            "obj_point": rel.get("obj_point"),
            "obj_phrasing": rel.get("obj_phrasing", ""),
            "obj_located": bool(rel.get("obj_located", False)),
            "landmark_sam_text": rel.get("landmark_sam_text", ""),
            "landmark_score": lm_score,
            "landmark_located": lm_located,
            "landmark_from_cache": False,
            "landmark_mask": lm_mask,
            "geometry_holds": rel.get("geometry_holds", False),
            "geometry_detail": rel.get("geometry_detail", ""),
        })
    r["relations"] = rels
    r.setdefault("inventory", [])
    r.setdefault("n_all_masks", 0)
    r.setdefault("all_mask_areas", [])
    r.setdefault("_all_masks", [])
    return r


# --------------------------------------------------------------------------- #
# one task
# --------------------------------------------------------------------------- #
def run_task(cfg: PerceiveConfig, task_id: int, visions: list[dict],
             force: bool = False) -> dict[str, Any]:
    sam_all_fn = visions[0].get("sam_all_fn")
    tdir = cfg.task_dir(task_id)
    prompts_path = tdir / "prompts.json"
    perception_dir = tdir / "perception"
    ready_dir = tdir / "ready_frames"
    evo_log = tdir / "evolution.log"
    done_marker = tdir / "converged.json"

    if done_marker.is_file() and not force:
        log.info("[task%d] SKIP — already converged (%s)", task_id, done_marker)
        return json.loads(done_marker.read_text(encoding="utf-8"))

    tdir.mkdir(parents=True, exist_ok=True)
    perception_dir.mkdir(parents=True, exist_ok=True)
    ready_dir.mkdir(parents=True, exist_ok=True)

    # 1) parse instruction
    targets = parse_mod.parse_task(task_id, prompts_json=cfg.task_prompts_json,
                                   instruction_field=cfg.instruction_field)
    lang = targets["instruction"]
    log.info("[task%d] %s", task_id, lang)
    log.info("[task%d] nouns=%s relations=%s", task_id,
             targets["nouns"], [f"{r['obj']} {r['relation']} {r['landmark']}"
                                for r in targets["relations"]])
    (tdir / "targets.json").write_text(
        perceive_mod.json_dumps(targets), encoding="utf-8")

    # 2) seed prompts.json (keep existing if present, unless forcing)
    if prompts_path.is_file() and not force:
        prompts = perceive_mod.load_prompts(prompts_path)
    else:
        prompts = perceive_mod.seed_prompts(targets)
        perceive_mod.save_prompts(prompts_path, prompts)

    # 3) resolve ready-frames. ALWAYS reuse cached ready_frames/*.png if present
    #    (frame selection is stable once done); --force only regenerates the CODE,
    #    not the frames. This makes re-runs skip straight to code generation.
    ready_frames: dict[tuple[str, int], np.ndarray] = {}
    variant_ctx: dict[str, dict[str, Any]] = {}

    def _build_variant_ctx(vname: str, vfield: str, vtargets: dict[str, Any]) -> dict[str, Any]:
        vprompts = perceive_mod.seed_prompts(vtargets)
        return {"targets": vtargets, "lang": vtargets["instruction"],
                "prompts": vprompts, "field": vfield}

    if cfg.joint:
        from harnesspai.evolution.stages.perception.benches import BENCHES
        base_out = _base_out_dir(cfg)
        base_bench = None
        for b in BENCHES.values():
            if b.out_dir == base_out:
                base_bench = b
                break
        if base_bench is None:
            base_bench = list(BENCHES.values())[0]
        for vspec in base_bench.variant_specs():
            rdir = vspec.rollouts_dir
            if not rdir.exists():
                continue
            vtargets = parse_mod.parse_task(task_id, prompts_json=cfg.task_prompts_json,
                                            instruction_field=vspec.instruction_field)
            variant_ctx[vspec.variant] = _build_variant_ctx(vspec.variant, vspec.instruction_field, vtargets)
            for ep in range(cfg.ep_start, cfg.ep_end):
                try:
                    # force=False: reuse cached png, never re-pick frames
                    frame, meta = frames_mod.resolve_ready_frame(
                        task_id, ep, variant_ctx[vspec.variant]["lang"],
                        objects=vtargets["nouns"], n_candidates=cfg.n_candidates,
                        rollouts_dir=rdir, save_dir=ready_dir / vspec.variant, force=False)
                except FileNotFoundError:
                    continue
                ready_frames[(vspec.variant, ep)] = frame
                if meta.get("ready_index", -1) >= 0:
                    log.info("[task%d/%s] ep%d ready_index=%d", task_id, vspec.variant, ep,
                             meta["ready_index"])
    else:
        variant_ctx[cfg_variant_name(cfg)] = _build_variant_ctx(
            cfg_variant_name(cfg), cfg.instruction_field, targets)
        for ep in range(cfg.ep_start, cfg.ep_end):
            try:
                frame, meta = frames_mod.resolve_ready_frame(
                    task_id, ep, lang, objects=targets["nouns"],
                    n_candidates=cfg.n_candidates, rollouts_dir=cfg.rollouts_dir,
                    save_dir=ready_dir, force=False)
            except FileNotFoundError as e:
                log.warning("[task%d] ep%d: %s — skipping", task_id, ep, e)
                continue
            ready_frames[(cfg_variant_name(cfg), ep)] = frame
            if meta.get("ready_index", -1) >= 0:
                log.info("[task%d] ep%d ready_index=%d (%s)", task_id, ep,
                         meta["ready_index"], meta.get("reason", "")[:80])
    if not ready_frames:
        raise RuntimeError(f"task{task_id}: no ready frames resolved (no rollout mp4s?)")

    # 3b) enumerate ALL visible objects on the first ready-frame (once per task).
    #     The perception pass grounds task nouns ∪ this inventory (distractors too).
    inventory_path = tdir / "inventory.json"
    if inventory_path.is_file():
        inv_objs = json.loads(inventory_path.read_text(encoding="utf-8")).get("objects", [])
    else:
        first_ep = sorted(ready_frames)[0]
        inv_objs = verify_mod.list_inventory(ready_frames[first_ep], lang)
        inventory_path.write_text(
            perceive_mod.json_dumps({"objects": inv_objs, "source_ep": first_ep}),
            encoding="utf-8")
    inv_names = [o["name"] for o in inv_objs if o.get("name")]
    static_hint = [o["name"] for o in inv_objs if o.get("likely_static")]
    log.info("[task%d] inventory=%d objects (static hint: %s)",
             task_id, len(inv_names), static_hint)

    # 3c) gather reference knowledge for codex: the 2_perception/scene_label bbox gold
    #     standard (noun->where on the base ready-frame) and the 0_expert
    #     description (noun->appearance, e.g. "alphabet soup = blue can"). These
    #     let codex write code that knows what each noun looks like without
    #     guessing. swap/task reuse the base suite's labels (same object set).
    expert_desc = _load_expert(cfg.expert_dir, task_id)
    # labeled.png — the gold-standard annotated frame (bbox + name per object);
    # attached to the codex call so it can SEE the scene.
    labeled_image = _load_labeled_image(cfg.scene_label_dir, task_id)
    if labeled_image is not None:
        log.info("[task%d] labeled.png loaded for codex cross-check", task_id)
    if expert_desc:
        log.info("[task%d] expert description: %d chars", task_id, len(expert_desc))

    # 3d) collect ALL THREE variants' (base/swap/task) instructions + nouns for
    #     this task, so codex generates ONE code file that handles all three.
    #     The file lives in the BASE out_dir and is reused by swap/task (the code
    #     adapts to which nouns the passed `prompts` asks for).
    variant_targets = _collect_variant_targets(cfg, task_id)
    base_out_dir = _base_out_dir(cfg)
    perceive_code_path = base_out_dir / f"task{task_id}" / f"perceive_task{task_id}.py"

    # images to attach to the codex call so it can SEE the scene: the first
    # ready-frame (what the perception actually runs on) + the gold-standard
    # labeled.png (each object's bbox + name). codex reads these instead of
    # guessing object appearances / RGB constants blind.
    code_images: list[Path] = []
    first_key = sorted(ready_frames)[0] if ready_frames else None
    if first_key is not None:
        vname, ep0 = first_key
        rf = ready_dir / vname / f"ep{ep0}.png"
        if rf.is_file():
            code_images.append(rf)
    labeled_p = cfg.scene_label_dir / f"task{task_id}" / "labeled.png" if cfg.scene_label_dir else None
    if labeled_p and labeled_p.is_file():
        code_images.append(labeled_p)

    if perceive_code_path.is_file() and not force:
        log.info("[task%d] reuse existing %s", task_id, perceive_code_path.name)
    else:
        log.info("[task%d] generating %s via codex (base/swap/task joint, %d images) ...",
                 task_id, perceive_code_path.name, len(code_images))
        gen = evolve_mod.evolve_perceive_code(
            perceive_code_path, lang, targets["nouns"], targets["relations"],
            expert_desc=expert_desc,
            variant_targets=variant_targets, image_paths=code_images,
            codex_model=cfg.codex_model)
        log.info("[task%d] code-gen ok=%s msg=%s", task_id, gen["ok"], gen["msg"][:120])
        if not gen["ok"]:
            raise RuntimeError(f"task{task_id}: initial code generation failed: {gen['msg']}")

    # 4) evolution loop — each round runs the task-specific perceive_taskN.perceive
    #    over ALL (variant, ep) pairs (base+swap+task jointly when cfg.joint).
    evo_lines: list[str] = []
    converged = False
    round_i = 0
    last_verdicts: dict[tuple[str, int], dict] = {}
    ep_keys = sorted(ready_frames)
    n_ep_workers = min(len(visions), len(ep_keys)) or 1
    if n_ep_workers > 1:
        log.info("[task%d] ep-parallel: %d GPU endpoint(s) over %d eps",
                 task_id, n_ep_workers, len(ep_keys))

    def _load_task_perceive(path: Path):
        """Dynamically import (or reload) perceive_taskN.perceive."""
        import importlib, importlib.util
        spec = importlib.util.spec_from_file_location(f"perceive_task{task_id}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.perceive

    for round_i in range(cfg.max_rounds):
        all_failures: list[dict[str, Any]] = []
        hit_stats: dict[str, dict[str, list[int]]] = {}
        lock = threading.Lock()
        task_perceive = _load_task_perceive(perceive_code_path)
        # per-ep artifacts for codex batch verification (replaces per-ep Gemini)
        ep_overlays: dict[tuple[str, int], Path] = {}
        ep_results: dict[tuple[str, int], dict] = {}
        ep_langs: dict[tuple[str, int], str] = {}

        def _do_ep(key: tuple[str, int]) -> None:
            vname, ep = key
            frame = ready_frames[key]
            vctx = variant_ctx[vname]
            vprompts = vctx["prompts"]
            vlang = vctx["lang"]
            v = visions[ep % len(visions)]
            try:
                # sam_point_fn as 6th arg (newer code uses it for finer-grained
                # SAM point-prompt segmentation; older 5-arg code falls back below)
                result = task_perceive(
                    frame, v["sam_text_fn"], v["molmo_fn"],
                    verify_mod.identify_crops, vprompts, v.get("sam_point_fn"))
            except TypeError:
                # older 5-arg perceive signature (no sam_point_fn)
                result = task_perceive(
                    frame, v["sam_text_fn"], v["molmo_fn"],
                    verify_mod.identify_crops, vprompts)
            except Exception as e:  # noqa: BLE001
                log.warning("[task%d/%s] ep%d perceive crashed: %s", task_id, vname, ep, e)
                result = {"nouns": [{"noun": n, "found": False, "point": None,
                                     "point_in_mask": False, "grounding": "error"}
                                    for n in vprompts.get("nouns", {})],
                          "relations": [], "_error": str(e)[:200]}
            result = _normalize_task_result(result, frame)
            overlay = perceive_mod.render_overlay(frame, result)

            out_name = f"{vname}_ep{ep}" if cfg.joint else f"ep{ep}"
            overlay_path = perception_dir / f"{out_name}_overlay.png"
            overlay.save(overlay_path)
            (perception_dir / f"{out_name}.json").write_text(
                perceive_mod.json_dumps({"round": round_i, "variant": vname,
                            "task": vlang,
                            "perception": perceive_mod.strip_masks(result)}),
                encoding="utf-8")
            # record for codex batch verification (no Gemini per-ep call)
            with lock:
                _accumulate_hits(hit_stats, result)
                ep_overlays[key] = overlay_path
                ep_results[key] = result
                ep_langs[key] = vlang

        if n_ep_workers == 1:
            for key in ep_keys:
                _do_ep(key)
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=n_ep_workers) as ex:
                list(ex.map(_do_ep, ep_keys))

        # 5) codex BATCH-VERIFIES by looking at the overlays + labeled image, then
        #    evolves the code in ONE call (replaces 45 per-ep Gemini calls).
        ep_summaries = []
        for key in ep_keys:
            vname, ep = key
            r = ep_results.get(key, {})
            nouns_s = ", ".join(
                f"{n.get('noun')}@{n.get('point')}(found={n.get('found')})"
                for n in r.get("nouns", []))
            ep_summaries.append({
                "variant": vname, "ep": ep, "task": ep_langs.get(key, ""),
                "overlay": str(ep_overlays.get(key)),
                "nouns": nouns_s,
            })
        gen = evolve_mod.verify_and_evolve(
            perceive_code_path, lang, targets["nouns"], targets["relations"],
            ep_summaries=ep_summaries,
            expert_desc=expert_desc, variant_targets=variant_targets,
            base_images=code_images, codex_model=cfg.codex_model)
        evo_lines.append(f"  [round {round_i}] codex batch-verify+evolve "
                         f"ok={gen['ok']} rolled_back={gen['rolled_back']}")
        if gen.get("verdicts"):
            vv = gen["verdicts"]
            n_pass = sum(1 for v in vv if v.get("all_pass"))
            verdicts_complete = len(vv) == len(ready_frames)
            round_converged = verdicts_complete and n_pass == len(vv)
            ep_pass = [f"{v['variant']}{v['ep']}" for v in vv if v.get("all_pass")]
            ep_fail = [f"{v['variant']}{v['ep']}" for v in vv if not v.get("all_pass")]
            line = (f"[round {round_i}] {n_pass}/{len(vv)} eps pass (codex-judged); "
                    f"{len(ep_fail)} failing; complete={verdicts_complete}")
            log.info("[task%d] %s", task_id, line)
            evo_lines.append(line)
            evo_lines.append("  " + ", ".join(
                f"{v['variant'][:1]}{v['ep']}:{'✓' if v.get('all_pass') else '✗'}"
                for v in vv))
            for v in vv:
                vk = (v.get("variant"), v.get("ep"))
                last_verdicts[vk] = v
                out_name = f"{v['variant']}_ep{v['ep']}" if cfg.joint else f"ep{v['ep']}"
                (perception_dir / f"{out_name}_verdict.json").write_text(
                    perceive_mod.json_dumps(v), encoding="utf-8")
            evo_log.write_text("\n".join(evo_lines) + "\n", encoding="utf-8")
            (tdir / f"round{round_i}.json").write_text(perceive_mod.json_dumps({
                "task_id": task_id, "round": round_i, "n_pass": n_pass,
                "n_eps": len(vv), "expected_eps": len(ready_frames),
                "converged": round_converged,
                "ep_pass": ep_pass, "ep_fail": ep_fail, "verdicts": vv}),
                encoding="utf-8")
            if round_converged:
                converged = True
                break
        else:
            evo_lines.append(f"  msg={gen.get('msg','')[:160]}")
            evo_log.write_text("\n".join(evo_lines) + "\n", encoding="utf-8")
        if not gen["ok"]:
            log.warning("[task%d] code evolve failed/rolled back; retrying next round",
                        task_id)

    evo_log.write_text("\n".join(evo_lines) + "\n", encoding="utf-8")

    summary = {
        "task_id": task_id, "instruction": lang,
        "nouns": targets["nouns"],
        "relations": [f"{r['obj']} {r['relation']} {r['landmark']}"
                      for r in targets["relations"]],
        "converged": converged, "rounds": round_i + 1,
        "n_eps": len(ready_frames),
        "n_eps_all_pass": sum(1 for v in last_verdicts.values() if v.get("all_pass")),
        "perceive_code": str(perceive_code_path),
        "final_prompts": prompts,
    }
    if converged:
        done_marker.write_text(perceive_mod.json_dumps(summary),
                               encoding="utf-8")
        log.info("[task%d] CONVERGED in %d round(s)", task_id, round_i + 1)
        # summarize the converged code into a reusable skill in the library
        skill_path = config.SKILL_LIBRARY_DIR / "perception" / f"task{task_id}_strategy.py"
        log.info("[task%d] summarizing converged code into skill %s ...", task_id, skill_path.name)
        sk = evolve_mod.summarize_to_skill(
            perceive_code_path, skill_path, lang, targets["nouns"],
            targets["relations"], expert_desc=expert_desc,
            variant_targets=variant_targets, codex_model=cfg.codex_model)
        summary["skill"] = sk
        log.info("[task%d] skill summary ok=%s msg=%s", task_id, sk["ok"], sk["msg"][:120])
        # generate a per-task README (how to evaluate + use the code)
        _write_task_readme(tdir, task_id, lang, targets, summary, round_i + 1,
                           perceive_code_path, skill_path if sk["ok"] else None)
        log.info("[task%d] wrote README.md", task_id)
    else:
        log.warning("[task%d] NOT converged after %d rounds (%d/%d eps pass)",
                    task_id, cfg.max_rounds, summary["n_eps_all_pass"], len(ready_frames))
    return summary


def _write_task_readme(tdir: Path, task_id: int, lang: str,
                       targets: dict, summary: dict, rounds: int,
                       code_path: Path, skill_path: Path | None) -> None:
    """Write a per-task README.md documenting how to evaluate + use the code."""
    import json as _json
    nouns = targets["nouns"]
    rels = [f"{r['obj']} {r['relation']} {r['landmark']}" for r in targets["relations"]]
    bench_name = Path(tdir).parent.parent.name  # LIBERO_OBJ / LIBERO_GOAL / LIBERO_10
    code_name = code_path.name

    # detect which skills the code uses
    skills_used = []
    try:
        src = code_path.read_text(encoding="utf-8")
        for s in ("ground_by_molmo_sam_point", "segment_at_point", "ground_single"):
            if s in src:
                skills_used.append(s)
    except OSError:
        pass

    n_pass, n_eps = summary.get('n_eps_all_pass', '?'), summary.get('n_eps', '?')
    md = [
        f"# task{task_id} — {lang}",
        "",
        t(f"**Benchmark**: {bench_name}  **收敛轮数**: {rounds}  **通过**: {n_pass}/{n_eps} eps",
          f"**Benchmark**: {bench_name}  **rounds to converge**: {rounds}  **passed**: {n_pass}/{n_eps} eps"),
        "",
        t("## 任务信息", "## Task"),
        t(f"- **指令(base)**: {lang}", f"- **instruction (base)**: {lang}"),
        t(f"- **名词**: {nouns}", f"- **nouns**: {nouns}"),
        t(f"- **关系**: {rels or '(无)'}", f"- **relations**: {rels or '(none)'}"),
        t("- **扰动变体**: base(原版) / swap(位置打乱) / task(物体替换),各 15 ep(ep50-64)",
          "- **variants**: base (original) / swap (positions shuffled) / task (object "
          "replaced), 15 eps each (ep50-64)"),
        "",
        t("## 感知代码", "## Perception code"),
        t(f"- **文件**: `{code_name}`", f"- **file**: `{code_name}`"),
        t(f"- **用的 skill**: {', '.join(skills_used) or '(自写逻辑)'}",
          f"- **skills used**: {', '.join(skills_used) or '(own logic)'}"),
        t("- **签名**: `def perceive(frame_rgb, sam_text_fn, molmo_fn, identify_fn, prompts) -> dict`",
          "- **signature**: `def perceive(frame_rgb, sam_text_fn, molmo_fn, identify_fn, prompts) -> dict`"),
        "",
        t("### 返回值", "### Return value"),
        "```python",
        "{",
        '  "nouns": [{"noun": str, "point": [x,y], "found": bool, "mask": ndarray, "grounding": str}],',
        '  "relations": [{"obj": str, "relation": str, "landmark": str, "obj_point": [x,y],',
        '                  "obj_located": bool, "landmark_mask": ndarray, "landmark_located": bool}]',
        "}",
        "```",
        "",
        t("## 如何评测(重新跑一次)", "## How to evaluate (run again)"),
        "",
        t("### 重新演化", "### Re-evolve"),
        "```bash",
        f"python -m harnesspai.evolution.stages.perception --bench {bench_name} --task-id {task_id} \\",
        "  --ep-start 50 --ep-end 65",
        "```",
        t("不 force:复用现有代码继续演化。加 `--force` 重新生成代码。",
          "Without --force: continue evolving the existing code. Add `--force` to regenerate it."),
        "",
        t("## 如何使用感知代码", "## How to use the perception code"),
        "```python",
        "import numpy as np, json, importlib.util",
        "from PIL import Image",
        "",
        t("# 初始化视觉服务(SAM3 + Molmo 必须在跑)", "# vision services (SAM3 + Molmo must be running)"),
        "import os",
        f'os.environ["SAM3_SERVICE_URL"] = "{services.endpoint("sam3")}"',
        "from harnesspai.primitives.perception.clients import init_sam3",
        "from harnesspai.primitives.perception.clients import init_molmo",
        "from harnesspai.evolution.stages.perception.gemini_verify import identify_crops",
        "",
        t("# 加载该 task 的感知代码", "# load this task's perception code"),
        f'code = "{layout.stage_dir(bench_name, "perception").relative_to(config.ROOT)}/task{task_id}/{code_name}"',
        f'spec = importlib.util.spec_from_file_location("pt{task_id}", code)',
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)",
        "",
        t("# 加载 prompts", "# load the prompts"),
        f'prompts = json.load(open("{layout.stage_dir(bench_name, "perception").relative_to(config.ROOT)}/task{task_id}/prompts.json"))',
        "",
        t("# 跑感知", "# run perception"),
        t('frame = np.array(Image.open("某帧.png").convert("RGB"))',
          'frame = np.array(Image.open("frame.png").convert("RGB"))'),
        f'result = mod.perceive(frame, init_sam3(), init_molmo("{services.endpoint("molmo")}/v1"),',
        '                      identify_crops, prompts)',
        'for n in result["nouns"]:',
        '    print(f"{n[\'noun\']}: point={n[\'point\']} found={n[\'found\']}")',
        "```",
        "",
        t("## 演化评测流程", "## Evolution loop"),
        "```",
        t("每轮:", "each round:"),
        t("  1. 跑 45 ep 感知(base+swap+task 各15),存 overlay",
          "  1. run perception on 45 eps (15 each of base + swap + task), save overlays"),
        t("  2. codex 批量看 45 张 overlay + labeled.png → 判断 pass/fail + 改代码",
          "  2. codex reviews the 45 overlays + labeled.png → pass/fail + edits the code"),
        t("  3. 45/45 全 pass → 收敛;否则下一轮", "  3. 45/45 pass → converged; otherwise next round"),
        "```",
        t(f"本 task 演化了 {rounds} 轮收敛。详见 `evolution.log` + `round{{N}}.json`。",
          f"This task converged in {rounds} rounds. See `evolution.log` + `round{{N}}.json`."),
        "",
    ]
    if skill_path:
        md += [
            t("## 演化出的通用 skill", "## Generalized skill"),
            t(f"收敛后 codex 把策略泛化成 skill: `{skill_path.name}`",
              f"After converging, codex generalized the strategy into a skill: `{skill_path.name}`"),
            t(f"路径: `harnesspai/memory/skill/data/perception/{skill_path.name}`",
              f"path: `harnesspai/memory/skill/data/perception/{skill_path.name}`"),
            "```python",
            t(f"# 按路径 import: harnesspai/memory/skill/data/perception/{skill_path.name}",
              f"# import by path: harnesspai/memory/skill/data/perception/{skill_path.name}"),
            t("# 调用方式见该文件的 docstring", "# see that file's docstring for how to call it"),
            "```",
            "",
        ]
    md += [
        t("## 文件说明", "## Files"),
        t("| 文件 | 说明 |", "| file | contents |"),
        "|------|------|",
        t(f"| `{code_name}` | 感知代码(codex 演化生成,核心产物) |",
          f"| `{code_name}` | perception code (evolved by codex; the main artifact) |"),
        t("| `prompts.json` | 查询措辞(nouns/relations/phrasings) |",
          "| `prompts.json` | query phrasings (nouns/relations/phrasings) |"),
        t("| `converged.json` | 收敛标记(轮数/pass数) |", "| `converged.json` | convergence marker (rounds / passes) |"),
        t("| `evolution.log` | 每轮演化日志 |", "| `evolution.log` | per-round evolution log |"),
        t("| `round{N}.json` | 每轮验证结果(verdicts) |", "| `round{N}.json` | per-round verification results (verdicts) |"),
        t("| `perception/` | 每 ep 的感知结果 + overlay 图 |", "| `perception/` | per-ep perception results + overlays |"),
    ]
    (tdir / "README.md").write_text("\n".join(md), encoding="utf-8")


def _accumulate_hits(hit_stats: dict[str, dict[str, list[int]]],
                     result: dict[str, Any]) -> None:
    """Tally which phrasing actually produced a valid point, per object.

    ``hit_stats[obj][phrasing] = [hits, total]``. A "hit" = the object was found
    (point produced) and its point landed in its own mask. Only the phrasing that
    won this frame is credited; every attempted object increments its total under
    the winning phrasing so codex sees the per-phrasing hit rate.
    """
    def bump(obj: str, phrasing: str, hit: bool) -> None:
        if not phrasing:
            return
        d = hit_stats.setdefault(obj, {})
        ht = d.setdefault(phrasing, [0, 0])
        ht[1] += 1
        if hit:
            ht[0] += 1

    for n in result.get("nouns", []):
        bump(n["noun"], n.get("phrasing", ""),
             bool(n.get("found") and n.get("point_in_mask")))
    for inv in result.get("inventory", []):
        bump(inv["name"], inv.get("phrasing", ""),
             bool(inv.get("found") and inv.get("point_in_mask")))
    for r in result.get("relations", []):
        key = f"{r['obj']} {r['relation']} {r['landmark']}"
        bump(key, r.get("obj_phrasing", ""), bool(r.get("obj_located")))
        bump(key + " [landmark]", r.get("landmark_sam_text", ""),
             bool(r.get("landmark_located")))


def _dedupe_failures(failures: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse the same (kind,target) across eps into one item (worst reason)."""
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for f in failures:
        key = (f["kind"], f["target"])
        if key not in by_key:
            by_key[key] = {"kind": f["kind"], "target": f["target"],
                           "reason": f.get("reason", ""), "eps": [f.get("ep")]}
        else:
            by_key[key]["eps"].append(f.get("ep"))
    return list(by_key.values())


# --------------------------------------------------------------------------- #
# suite + report
# --------------------------------------------------------------------------- #
def run(cfg: PerceiveConfig, force: bool = False) -> list[dict[str, Any]]:
    endpoints = cfg.endpoints or FLEET_ENDPOINTS
    # build all vision clients sequentially first — init_sam3 reads the global
    # SAM3_SERVICE_URL env at construction, so concurrent builds would race.
    visions = [build_vision(*ep) for ep in endpoints]
    log.info("=== perception stage: tasks=%s ep[%d,%d) max_rounds=%d ===",
             cfg.tasks, cfg.ep_start, cfg.ep_end, cfg.max_rounds)
    log.info("=== fleet: %d GPU endpoint(s) (ep-parallel within each task) ===",
             len(visions))
    for wi, v in enumerate(visions):
        log.info("[gpu%d] SAM3=%s Molmo=%s", wi, v["sam3_url"], v["molmo_url"])

    summaries: list[dict[str, Any]] = []
    for task_id in cfg.tasks:
        summaries.append(_run_task_safe(cfg, task_id, visions, force))

    _write_report(cfg, summaries)
    return summaries


def _run_task_safe(cfg: PerceiveConfig, task_id: int, visions: list[dict],
                   force: bool) -> dict[str, Any]:
    try:
        return run_task(cfg, task_id, visions, force=force)
    except Exception as e:  # noqa: BLE001
        log.exception("[task%d] FAILED: %s", task_id, e)
        return {"task_id": task_id, "converged": False, "error": str(e)}


def _write_report(cfg: PerceiveConfig, summaries: list[dict[str, Any]]) -> None:
    suite = _base_bench_name(cfg)
    md = [t(f"# 感知调试 — {suite}\n", f"# Perception debugging — {suite}\n"),
          t(f"- 场景窗口: episode [{cfg.ep_start}, {cfg.ep_end}) (每任务取各 ep 的 ready-frame)",
            f"- scene window: episodes [{cfg.ep_start}, {cfg.ep_end}) (each ep's ready-frame per task)"),
          t(f"- 演化上限: 每任务 {cfg.max_rounds} 轮 codex；收敛 = 全部 ep 全项通过验证\n",
            f"- evolution budget: {cfg.max_rounds} codex rounds per task; converged = every item "
            "passes verification on every ep\n"),
          t("## 各任务收敛情况\n", "## Convergence per task\n"),
          t("| 任务 | 指令 | 名词数 | 关系数 | 收敛 | 轮数 | 通过 ep |",
            "| task | instruction | nouns | relations | converged | rounds | eps passed |"),
          "|---|---|---|---|---|---|---|"]
    for s in sorted(summaries, key=lambda x: x["task_id"]):
        if s.get("error"):
            err = s['error'][:40]
            md.append(t(f"| task{s['task_id']} | (错误: {err}) | - | - | ✗ | - | - |",
                        f"| task{s['task_id']} | (error: {err}) | - | - | ✗ | - | - |"))
            continue
        md.append(
            f"| task{s['task_id']} | {s['instruction']} | {len(s['nouns'])} | "
            f"{len(s['relations'])} | {'✓' if s['converged'] else '✗'} | "
            f"{s['rounds']} | {s.get('n_eps_all_pass','?')}/{s.get('n_eps','?')} |")
    md.append(t("\n## 各任务最终提示词\n", "\n## Final prompts per task\n"))
    for s in sorted(summaries, key=lambda x: x["task_id"]):
        if s.get("error") or "final_prompts" not in s:
            continue
        md.append(f"\n### task{s['task_id']}: {s['instruction']}\n")
        md.append("```json")
        md.append(perceive_mod.json_dumps(s["final_prompts"]))
        md.append("```")
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(cfg.out_dir) / "REPORT.md").write_text("\n".join(md), encoding="utf-8")
    log.info("[report] wrote %s", Path(cfg.out_dir) / "REPORT.md")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parse_tasks(spec: str) -> list[int]:
    tasks: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            tasks.extend(range(int(a), int(b) + 1))
        elif part:
            tasks.append(int(part))
    return tasks


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("MUJOCO_GL", "egl")
    ap = argparse.ArgumentParser(
        prog="harnesspai.evolution.stages.perception",
        description="Perception-debugging stage: SAM+Molmo+Gemini+codex prompt evolution")
    ap.add_argument("--bench", default="libero_10",
                    help="benchmark key: libero_10 | libero_goal | libero_object")
    ap.add_argument("--tasks", default="0-9", help="task ids, e.g. '0-9' or '0,6'")
    ap.add_argument("--task-id", type=int, default=None, help="single task (overrides --tasks)")
    ap.add_argument("--ep-start", type=int, default=50)
    ap.add_argument("--ep-end", type=int, default=66, help="exclusive")
    ap.add_argument("--n-candidates", type=int, default=10)
    ap.add_argument("--max-rounds", type=int, default=6)
    ap.add_argument("--out-dir", default=None,
                    help="override output dir (default: runs/<bench>/<suite>/2_perception)")
    ap.add_argument("--rollouts-dir", default=None,
                    help="override rollout mp4 dir (default: <bench> stage-1 base_test)")
    ap.add_argument("--codex-model", default=None)
    ap.add_argument("--max-workers", type=int, default=None,
                    help="cap GPU endpoints used for ep-parallel (default: all 7 in the fleet)")
    ap.add_argument("--force", action="store_true", help="ignore converged marker; reseed prompts")
    ap.add_argument("--joint", action="store_true", default=True,
                    help="run base+swap+task eps together (default on; --no-joint to disable)")
    ap.add_argument("--no-joint", dest="joint", action="store_false",
                    help="run only the single bench variant (not base+swap+task jointly)")
    args = ap.parse_args(argv)

    from harnesspai.evolution.stages.perception.benches import get_bench
    bench = get_bench(args.bench)
    tasks = [args.task_id] if args.task_id is not None else _parse_tasks(args.tasks)
    endpoints = FLEET_ENDPOINTS[:args.max_workers] if args.max_workers else None
    cfg = PerceiveConfig(
        tasks=tasks, ep_start=args.ep_start, ep_end=args.ep_end,
        n_candidates=args.n_candidates, max_rounds=args.max_rounds,
        out_dir=Path(args.out_dir) if args.out_dir else bench.out_dir,
        rollouts_dir=Path(args.rollouts_dir) if args.rollouts_dir else bench.rollouts_dir,
        task_prompts_json=bench.task_prompts_json,
        instruction_field=bench.instruction_field,
        scene_label_dir=bench.scene_label_dir,
        expert_dir=bench.expert_dir,
        joint=args.joint,
        codex_model=args.codex_model, endpoints=endpoints)
    log.info("=== bench=%s variant=%s rollouts=%s out=%s ===",
             bench.name, bench.variant, cfg.rollouts_dir, cfg.out_dir)
    summaries = run(cfg, force=args.force)
    print(perceive_mod.json_dumps([{k: v for k, v in s.items() if k != "final_prompts"}
                      for s in summaries]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
