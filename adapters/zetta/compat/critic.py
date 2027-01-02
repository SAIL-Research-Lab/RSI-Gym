"""Keep Zetta history and contact access local to one rollout."""
from adapters.runtime.critic_features import critic_fields


class ZettaScene:
    """Keep the evidence and history for one rollout, with no simulator access."""

    benchmark_options = {"include_scene_state": True}

    def __init__(self, *, arm="primary", enrich_history=None):
        self._arm = arm
        self._enrich_history = enrich_history
        self._history = {}

    def update(self, observation, info, *, reset=False):
        """Ingest the initial snapshot or one executed Gym control step."""
        self._scene = info["scene_state"]
        self._facts = critic_fields(info, observation["task_success"], self._arm)
        self._refresh_state(reset=reset)

    def _refresh_state(self, *, reset):
        if reset:
            self._history.clear()
        self._state = self._facts.copy()
        if self._enrich_history is not None:
            self._state = self._enrich_history(self._state, self._history)

    def privileged_critic_state(self, *, reset_tracker=False):
        if reset_tracker:
            self._refresh_state(reset=True)
        return self._state.copy()

    def privileged_contacts(self, *, include_all_contacts=False, max_contacts=64):
        contacts = self._scene["contacts"]
        limit = max(1, min(int(max_contacts), 256))
        selected = [row for row in contacts if include_all_contacts or row["involves_robot"]]
        returned = selected[:limit]
        return {
            "available": True, "status": "ok",
            "source": self._scene["contact_source"],
            "current_state_only": True, "trajectory_collision_certificate": False,
            "total_contact_count": len(contacts),
            "robot_contact_count": sum(row["involves_robot"] for row in contacts),
            "returned_contact_count": len(returned),
            "truncated": len(selected) > limit,
            "robot_geom_count": self._scene["robot_geometry_count"],
            "force_available": any(row["normal_force_n"] is not None for row in returned),
            "contacts": returned,
        }
