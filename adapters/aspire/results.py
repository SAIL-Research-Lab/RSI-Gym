"""Read ASPIRE's native result summaries and register their published artifacts."""
import json
from pathlib import Path

from adapters.runtime.type import MethodReport


def read_results(manifest: dict) -> MethodReport:
    native = Path(manifest["native_root"]).resolve()
    root = native.parent
    artifacts, tasks = [], []
    results = {"tasks": tasks}

    def local_path(value):
        path = Path(value)
        return path if path.is_absolute() else native / path

    def reference(path):
        return path.resolve().relative_to(root).as_posix()

    def register(kind, path):
        if path.is_file():
            entry = {"kind": kind, "path": reference(path)}
            if entry not in artifacts:
                artifacts.append(entry)

    if manifest["mode"] == "iterative-debugging":
        campaign = local_path(manifest.get("campaign", "outputs/runs/LATEST")).resolve()
        results["campaign"] = reference(campaign)

    for task in manifest["tasks"]:
        task_name = f"{task['benchmark']}/{task['suite']}/task_{task['task_id']}"
        if manifest["mode"] == "iterative-debugging":
            selected = campaign / task_name
            reruns = sorted(selected.glob("rerun_*/fix_code.py"))
            if reruns:
                selected = reruns[-1].parent
            program = selected / "fix_code.py"
        else:
            selected = native / "outputs/evosearch" / task_name
            program = selected / "evosearch_best_code.py"

        summary = selected / "validation_result.json"
        data = json.loads(summary.read_text(encoding="utf-8"))
        tasks.append({"task": task_name, "summary": reference(summary),
                      "evaluated_trials": data["trials"], "successful_trials": data["passes"],
                      "success_rate": data["pass_rate"]})
        register("submission", program)
        register("report", summary)
        register("report", selected / "findings.md")
        if data.get("manifest"):
            register("evidence", local_path(data["manifest"]))

        skill_report = selected / "skill_report.json"
        if skill_report.is_file():
            register("report", skill_report)
            skills = json.loads(skill_report.read_text(encoding="utf-8"))
            for group in ("consulted", "proposed_new", "proposed_edits"):
                for entry in skills.get(group) or []:
                    register("skill", native / ".claude/skills/iterative-debugging/skills" / entry["skill"])

    trials = sum(task["evaluated_trials"] for task in tasks)
    passes = sum(task["successful_trials"] for task in tasks)
    rate = tasks[0]["success_rate"] if len(tasks) == 1 else passes / trials if trials else None
    return {"metrics": {"evaluated_trials": trials, "successful_trials": passes, "success_rate": rate},
            "artifacts": artifacts, "native": {"results": results}}
