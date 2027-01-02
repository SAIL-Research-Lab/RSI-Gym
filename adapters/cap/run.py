"""Shared CaP code-package submission and native attempt orchestration."""
import hashlib
import json
from pathlib import Path
import uuid

from adapters.base import MethodAdapter
from evaluation import call_evaluation


CAP_DOCS = Path(__file__).resolve().parents[2] / "services/robot_server/executors/cap/docs"


def code_package(entry_module, files):
    """Collect selected files keyed by their paths inside the Python import root."""
    return {"entry_module": entry_module, "files": {
        name: Path(path).read_text(encoding="utf-8") for name, path in files.items()}}


class CodeAsPolicyAdapter(MethodAdapter):
    """Share submission and process lifecycle without choosing a method workflow."""

    @staticmethod
    def submit_program(client, request, program):
        return client.submit({**request, "executor": "cap", "program": program})

    @staticmethod
    def publish_program(candidate, request, program, *, url=None):
        return call_evaluation(candidate, {**request, "executor": "cap", "program": program}, url=url)

    def evaluation(self, candidate, execution_request, prepared):
        payload = json.dumps(execution_request["program"], sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        identity = uuid.uuid5(uuid.NAMESPACE_URL, f"{candidate['version']}:{digest}").hex
        return {**candidate, "program_sha256": digest, "candidate_id": identity}, {
            **execution_request, "flat_run_dir": True}

    def _run_native_attempt(self, prepared, process, build_spec, *, manifest=None, **metadata):
        """Run a method-provided command and retain its attempt for finalization."""
        attempt_manifest = {**(manifest or {}), **prepared["new_attempt"](**metadata)}
        if prepared.get("frozen_resources"):
            attempt_manifest["frozen_resources"] = prepared["frozen_resources"]
        attempt = process.execute(attempt_manifest, build_spec,
            cancel_event=prepared["cancel_event"], complete_event=prepared["complete_event"],
            attempts=prepared["attempts"])
        prepared["execution"] = attempt
        if attempt["interrupted"] is not None:
            raise attempt["interrupted"]
        return process.report(attempt)
