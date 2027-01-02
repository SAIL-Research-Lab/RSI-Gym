"""One-shot mechanical migration of capx/eva core framework into harnesspai (P1 step 1).

Copies files per docs/P1_PLAN.md and rewrites ``capx.eva.*`` module paths. It does
NOT change logic; the hand edits (Claude removal, RoboCasa removal, path config,
boundary fixes) come after and are committed separately.

    python3 scripts/migrate_from_capx.py /path/to/cap-x/capx/eva
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "harnesspai"
ST = "evolution/stages"

# source (relative to capx/eva) -> destination (relative to harnesspai/)
FILES: dict[str, str] = {
    # S1 agents
    "codex_demo.py": "agents/codex.py",
    "create_graph/gemini_watch.py": f"{ST}/graph/watch.py",
    # S2 primitives
    "skill_library/perception/shape_color.py": "primitives/perception/molmo_sam.py",
    # S3 envs (split into envs/base + envs/libero + primitives/model in the refactor step)
    "capability/adapters.py": "envs/adapters.py",
    # S4 memory
    "to_mermaid.py": "memory/graph/to_mermaid.py",
    "evolution/graph_skill.py": "memory/skill/graph_skill.py",
    "evolution/skill_search.py": "memory/skill/query.py",
    "evolution/skill_writeback.py": "memory/skill/writeback.py",
    "evolution/enrich_skill_code.py": "memory/skill/enrich.py",
    # S5 code_library framework
    "evolution/scaffold.py": "code_library/scaffold.py",
    "evolution/CODE_LIBRARY_TEMPLATE.md": "code_library/TEMPLATE.md",
    # S6 execution
    "evolution/rollout_runner.py": "execution/rollout.py",
    "evolution/phase_frame_logger.py": "execution/phase_logger.py",
    # S7 evolution
    "evolution/evolve.py": "evolution/loop.py",
    "evolution/success_contract.py": "evolution/contract.py",
    "evolution/task_contract.py": "evolution/preflight.py",
    "evolution/candidate_workspace.py": "evolution/candidate.py",
    "evolution/prompts.py": "evolution/prompts.py",
    "evolution/transcript_logger.py": "evolution/transcript.py",
    "evolution/TASK_PLAN_FRAMEWORK.md": "evolution/TASK_PLAN_FRAMEWORK.md",
    "evolution/video_analyzer.py": "evolution/diagnose/video.py",
    "evolution/gate_reward.py": "evolution/diagnose/gate.py",
    "evolution/target_state.py": "evolution/diagnose/target_state.py",
    "evolution/media_slicer.py": "evolution/diagnose/media.py",
    # S8 stages: optional step 1 (graph)
    "create_graph/__main__.py": f"{ST}/graph/__main__.py",
    "create_graph/builder.py": f"{ST}/graph/builder.py",
    "create_graph/codex_build.py": f"{ST}/graph/codex_build.py",
    "create_graph/prompts.py": f"{ST}/graph/prompts.py",
    "create_graph/trajectory.py": f"{ST}/graph/trajectory.py",
    "expert_understand/__main__.py": f"{ST}/graph/expert/__main__.py",
    "expert_understand/understand.py": f"{ST}/graph/expert/understand.py",
    "expert_understand/prompts.py": f"{ST}/graph/expert/prompts.py",
    "annotate_video/__main__.py": f"{ST}/graph/annotate/__main__.py",
    "annotate_video/harness.py": f"{ST}/graph/annotate/harness.py",
    "annotate_video/prompts.py": f"{ST}/graph/annotate/prompts.py",
    "annotate_video/tools.py": f"{ST}/graph/annotate/tools.py",
    # S8 stages: optional step 2 (capability)
    "capability/aggregate.py": f"{ST}/capability/aggregate.py",
    "capability/cli.py": f"{ST}/capability/cli.py",
    "capability/eval_rollout.py": f"{ST}/capability/eval_rollout.py",
    "capability/generate_init_states.py": f"{ST}/capability/generate_init_states.py",
    "capability/graph_split.py": f"{ST}/capability/graph_split.py",
    "capability/harness.py": f"{ST}/capability/harness.py",
    "capability/node_policy.py": f"{ST}/capability/node_policy.py",
    "capability/paths.py": f"{ST}/capability/paths.py",
    "capability/perturb.py": f"{ST}/capability/perturb.py",
    "vla_eval/__main__.py": f"{ST}/capability/phase/__main__.py",
    "vla_eval/harness.py": f"{ST}/capability/phase/harness.py",
    "vla_eval/prompts.py": f"{ST}/capability/phase/prompts.py",
    "vla_eval/tools.py": f"{ST}/capability/phase/tools.py",
    "evolution/vla_phase_scope.py": f"{ST}/capability/phase_scope.py",
    # S8 stages: optional step 3 (perception)
    "perceive/__main__.py": f"{ST}/perception/__main__.py",
    "perceive/benches.py": f"{ST}/perception/benches.py",
    "perceive/evolve.py": f"{ST}/perception/evolve.py",
    "perceive/frames.py": f"{ST}/perception/frames.py",
    "perceive/gemini_verify.py": f"{ST}/perception/gemini_verify.py",
    "perceive/harness.py": f"{ST}/perception/harness.py",
    "perceive/parse_task.py": f"{ST}/perception/parse_task.py",
    "perceive/perceive.py": f"{ST}/perception/perceive.py",
    "perceive/prompts.py": f"{ST}/perception/prompts.py",
    "scene_label/__main__.py": f"{ST}/perception/scene_label/__main__.py",
    "scene_label/label.py": f"{ST}/perception/scene_label/label.py",
    "scene_label/prompts.py": f"{ST}/perception/scene_label/prompts.py",
}

# data trees (source relative to capx/eva -> destination relative to harnesspai/)
DATA: dict[str, str] = {
    "graph_library/LIBERO": "memory/graph/data/LIBERO",
    "graph_library/ROBOSUITE": "memory/graph/data/ROBOSUITE",
    "task_library": "memory/task/data",
}

# old module -> new module (longest prefix first). Package-level names map too.
MODULES: dict[str, str] = {
    "capx.eva.codex_demo": "harnesspai.agents.codex",
    "capx.eva.create_graph.gemini_watch": f"harnesspai.{ST.replace('/', '.')}.graph.watch",
    "capx.eva.skill_library.perception.shape_color": "harnesspai.primitives.perception.molmo_sam",
    "capx.eva.capability.adapters": "harnesspai.envs.adapters",
    "capx.eva.to_mermaid": "harnesspai.memory.graph.to_mermaid",
    "capx.eva.evolution.graph_skill": "harnesspai.memory.skill.graph_skill",
    "capx.eva.evolution.skill_search": "harnesspai.memory.skill.query",
    "capx.eva.evolution.skill_writeback": "harnesspai.memory.skill.writeback",
    "capx.eva.evolution.enrich_skill_code": "harnesspai.memory.skill.enrich",
    "capx.eva.evolution.scaffold": "harnesspai.code_library.scaffold",
    "capx.eva.evolution.rollout_runner": "harnesspai.execution.rollout",
    "capx.eva.evolution.phase_frame_logger": "harnesspai.execution.phase_logger",
    "capx.eva.evolution.evolve": "harnesspai.evolution.loop",
    "capx.eva.evolution.success_contract": "harnesspai.evolution.contract",
    "capx.eva.evolution.task_contract": "harnesspai.evolution.preflight",
    "capx.eva.evolution.candidate_workspace": "harnesspai.evolution.candidate",
    "capx.eva.evolution.prompts": "harnesspai.evolution.prompts",
    "capx.eva.evolution.transcript_logger": "harnesspai.evolution.transcript",
    "capx.eva.evolution.video_analyzer": "harnesspai.evolution.diagnose.video",
    "capx.eva.evolution.gate_reward": "harnesspai.evolution.diagnose.gate",
    "capx.eva.evolution.target_state": "harnesspai.evolution.diagnose.target_state",
    "capx.eva.evolution.media_slicer": "harnesspai.evolution.diagnose.media",
    "capx.eva.evolution.vla_phase_scope": "harnesspai.evolution.stages.capability.phase_scope",
    "capx.eva.evolution": "harnesspai.evolution",
    "capx.eva.create_graph": "harnesspai.evolution.stages.graph",
    "capx.eva.expert_understand": "harnesspai.evolution.stages.graph.expert",
    "capx.eva.annotate_video": "harnesspai.evolution.stages.graph.annotate",
    "capx.eva.capability": "harnesspai.evolution.stages.capability",
    "capx.eva.vla_eval": "harnesspai.evolution.stages.capability.phase",
    "capx.eva.perceive": "harnesspai.evolution.stages.perception",
    "capx.eva.scene_label": "harnesspai.evolution.stages.perception.scene_label",
    # capx itself: route through the adapter layers
    "capx.llm.client": "harnesspai.agents.vlm",
    "capx.integrations.vision.sam3": "harnesspai.primitives.perception.clients",
    "capx.integrations.vision.molmo": "harnesspai.primitives.perception.clients",
}

_MOD_RE = re.compile("|".join(re.escape(k) for k in sorted(MODULES, key=len, reverse=True))
                     + r"(?![A-Za-z0-9_])")

EXTRA_SUBS: list[tuple[str, str]] = [
    # video encoding goes through agents.vlm
    ("from capx.utils.video_utils import _encode_video_base64",
     "from harnesspai.agents.vlm import encode_video_base64 as _encode_video_base64"),
    # build_vdm_args / _mp4_to_data_url now live in agents.vlm
    (r"from harnesspai\.evolution\.stages\.graph\.watch import build_vdm_args, _mp4_to_data_url",
     "from harnesspai.agents.vlm import build_vdm_args, mp4_to_data_url as _mp4_to_data_url"),
    (r"from harnesspai\.evolution\.stages\.graph\.watch import build_vdm_args, _extract_json",
     "from harnesspai.agents.vlm import build_vdm_args\n"
     "from harnesspai.evolution.stages.graph.watch import _extract_json"),
    (r"from harnesspai\.evolution\.stages\.graph\.watch import build_vdm_args, watch_expert",
     "from harnesspai.agents.vlm import build_vdm_args\n"
     "from harnesspai.evolution.stages.graph.watch import watch_expert"),
    (r"from harnesspai\.evolution\.stages\.graph\.watch import build_vdm_args\b",
     "from harnesspai.agents.vlm import build_vdm_args"),
]


def rewrite(text: str) -> str:
    text = _MOD_RE.sub(lambda m: MODULES[m.group(0)], text)
    for pat, rep in EXTRA_SUBS:
        text = re.sub(pat, rep, text)
    return text


def main(eva: Path) -> None:
    for src, dst in FILES.items():
        s, d = eva / src, PKG / dst
        d.parent.mkdir(parents=True, exist_ok=True)
        text = s.read_text(encoding="utf-8")
        d.write_text(rewrite(text) if s.suffix == ".py" else text, encoding="utf-8")
    for src, dst in DATA.items():
        d = PKG / dst
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(eva / src, d, ignore=shutil.ignore_patterns("__pycache__", "*.bak"))
    # every new directory needs to be a package
    for d in PKG.rglob("*"):
        if d.is_dir() and "data" not in d.relative_to(PKG).parts and d.name != "__pycache__":
            (d / "__init__.py").touch(exist_ok=True)
    print(f"migrated {len(FILES)} files, {len(DATA)} data trees")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
