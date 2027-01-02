"""Zetta's single-session Runtime protocol over an existing Gym control connection."""
from contextlib import contextmanager
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from secrets import compare_digest, token_hex
from threading import Lock, Thread
import time
from urllib.parse import urlsplit

import httpx
import numpy as np
from scipy.spatial.transform import Rotation

from rollout_runtime.api import wire
from rollout_runtime.api.enums import ErrorCode
from rollout_runtime.api.errors import RuntimeApiError, make_error
from rollout_runtime.api.ids import new_request_id, new_session_id
from rollout_runtime.api.messages import Observation, PerStepRecord, PolicyInferResult, SessionHandle, StepResult
from rollout_runtime.api.result import err, ok
from rollout_runtime.backends.libero_critic import (
    TemporalCritic, critic_rules_from_payload, extract_libero_critic_features,
)
from rollout_runtime.backends.libero_privileged import _enrich_critic_history
from rollout_runtime.core.payload import decode_array, encode_array, encode_image
from zetta.compat.actions import prepare_actions_for_libero

from services.common.telemetry import child_context, current_context, headers
from .critic import ZettaScene
from .joint import privileged_semantic_joint_plan


class Runtime:
    """Bind one native rollout to a Gym episode. Action chunks execute in order."""

    def __init__(self, control, predict, task, seed, model_version, *, allow_missing_critic_features=False):
        self.control, self.predict = control, predict
        self.task, self.seed, self.model_version = task, seed, model_version
        self.allow_missing_critic_features = allow_missing_critic_features
        self.session = None
        self.closed = False
        self.scene = ZettaScene(enrich_history=_enrich_critic_history)
        self.observation = None
        self.receipts = {}

    def dispatch(self, path, body):
        if path == "/v1/sessions":
            request, = body["requests"]
            spec = request.env_spec
            if (spec.env_family != "libero" or spec.env_config.get("libero_variant") != "pro"
                    or spec.env_config.get("task_suite_name") != self.task["suite"]
                    or spec.env_config.get("task_id") != self.task["task_id"]
                    or request.metadata.get("seed") != self.seed):
                raise ValueError("session must use the assigned LIBERO-Pro task and seed")
            if self.session is None:
                self.session_key = request.client_session_key
                self.horizon = int(spec.env_config["max_episode_steps"])
                self.session = SessionHandle(
                    session_id=new_session_id(), application_id=request.application_id,
                    env_spec_digest=spec.digest(),
                    default_policy_id="pi05", lease_expiration=time.time() + request.lease_seconds,
                    gateway_epoch=1)
            elif (self.closed or request.client_session_key != self.session_key
                  or spec.digest() != self.session.env_spec_digest):
                raise ValueError("this endpoint is bound to one rollout session")
            return self.session

        if self.session is None or body["session_ids"] != [self.session.session_id]:
            raise RuntimeApiError(make_error(ErrorCode.UNKNOWN_SESSION, "unknown rollout session"))
        if path == "/v1/sessions/close":
            self.closed = True
            return None
        if self.closed:
            raise RuntimeApiError(make_error(ErrorCode.UNKNOWN_SESSION, "rollout session is closed"))
        request_ids = body.get("request_ids")
        request_id = request_ids[0] if request_ids is not None else new_request_id()
        if path in {"/v1/reset", "/v1/action_step"} and request_ids is not None:
            digest = sha256(wire.encode_bytes(body)).digest()
            if request_id in self.receipts:
                last_path, last_digest, result = self.receipts[request_id]
                if (path, digest) != (last_path, last_digest):
                    raise RuntimeApiError(make_error(ErrorCode.IDEMPOTENCY_CONFLICT, "request ID reused"))
                return result
            result = self._operate(path, body, request_id)
            self.receipts[request_id] = path, digest, result
            return result
        return self._operate(path, body, request_id)

    def _operate(self, path, body, request_id):
        if path == "/v1/reset":
            if self.observation is not None:
                raise ValueError("the assigned episode allows one reset")
            spec = body["reset_spec"]
            if spec.seed != self.seed or spec.task_id != self.task["task_id"]:
                raise ValueError("reset must use the assigned task and seed")
            rules = critic_rules_from_payload(spec.options.get("critic_rules", []))
            self.critic = TemporalCritic(rules) if rules else None
            self.transfer_critics = [
                ({rule.feature, *(guard.feature for guard in rule.activation_conditions)},
                 TemporalCritic((rule,))) for rule in rules
            ] if self.allow_missing_critic_features else []
            self.interrupt = spec.options.get("critic_interrupt_on_proposal", True)
            observation, info = self.control.call("env.reset")
            self._capture(observation, info, reset=True)
            return self._step_result(request_id)
        if self.observation is None:
            raise ValueError("reset the episode before using it")
        if path == "/v1/action_step":
            if len(body["actions"]) != 1:
                raise ValueError("the episode accepts one action block per request")
            try:
                return self.action_step(decode_array(body["actions"][0]), request_id)
            except Exception:
                # A dropped Gym response may follow an executed step; never replay the block.
                self.closed = True
                raise
        if path == "/v1/policy_infer":
            request = body["policy_request"]
            if request.policy_id not in (None, "pi05"):
                raise ValueError("the episode has one frozen pi05 policy")
            options = request.inference_parameters
            inputs = {
                "main_images": self._policy_image("agentview"),
                "wrist_images": self._policy_image("robot0_eye_in_hand"),
                "states": self.state,
                "task_descriptions": request.instruction_override or self.task["instruction"],
            }
            actions = self.predict(inputs, {"mode": options.get("mode", "eval"), "seed": options.get("seed")})
            return PolicyInferResult(request_id=request_id, session_id=self.session.session_id, episode_id=1,
                                     actions=encode_array(np.asarray(actions, dtype=np.float32)),
                                     observation_step_index=self.observation["step_count"],
                                     model_version=self.model_version, info={"policy_id": "pi05"})
        if path == "/v1/extension_call" and body["namespace"] == "libero":
            return self.extension(body["method"], body["args"])
        raise ValueError(f"unsupported Runtime operation: {path}")

    def _capture(self, observation, info, *, reset=False):
        self.observation = observation
        arm = observation["arms"]["primary"]
        self.world_from_base = arm.get("world_from_frame", np.eye(4))
        self.rotation = Rotation.from_matrix(self.world_from_base[:3, :3]) * Rotation.from_quat(arm["quaternion"])
        self.position = self.world_from_base[:3, :3] @ arm["position"] + self.world_from_base[:3, 3]
        self.state = np.concatenate((self.position, self.rotation.as_rotvec(),
                                     arm["gripper_joint_positions"])).astype(np.float32)
        if "scene_state" in info:
            self.info = info
            self.scene.update(observation, info, reset=reset)
        self.terminated = bool(observation["task_success"])
        self.truncated = not self.terminated and (
            observation["truncated"] or observation["terminated"] or observation["step_count"] >= self.horizon)

    def _policy_image(self, name):
        # Gym already flips MuJoCo rows; LIBERO's policy orientation flips both axes.
        return np.ascontiguousarray(self.observation["cameras"][name]["rgb"][:, ::-1])

    def _frame(self):
        return Observation(session_id=self.session.session_id, episode_id=1,
                           step_index=self.observation["step_count"], state=self.state.tolist(),
                           main_image=encode_image(self._policy_image("agentview")),
                           wrist_image=encode_image(self._policy_image("robot0_eye_in_hand")),
                           instruction=self.task["instruction"])

    def _step_result(self, request_id, *, records=(), proposals=()):
        info = {"task_id": self.task["task_id"], "reset_state_id": self.seed,
                "executed_horizon": len(records)}
        if self.critic is not None:
            info.update(critic_proposals=list(proposals), critic_rule_count=len(self.critic.rules),
                        step_records=[{key: value for key, value in row.info.items()
                                       if key != "privileged_state"} for row in records])
        return StepResult(
            request_id=request_id, session_id=self.session.session_id, episode_id=1,
            observation=records[-1].observation if records else self._frame(),
            reward=sum(row.reward for row in records), terminated=self.terminated, truncated=self.truncated,
            info=info, side_effect_applied=bool(records), executed_horizon=len(records), per_step=list(records))

    def action_step(self, block, request_id):
        if self.terminated or self.truncated:
            raise RuntimeApiError(make_error(ErrorCode.EPISODE_TERMINATED, "episode already ended"))
        if block.ndim != 2 or block.shape[1] != 7 or not len(block) or not np.isfinite(block).all():
            raise ValueError("actions must form a nonempty finite [steps, 7] LIBERO chunk")
        actions = prepare_actions_for_libero(block.copy(), "openpi")
        if np.any(np.abs(actions) > 1.0):
            raise ValueError("actions exceed the LIBERO controller bounds")
        records, proposals = [], []
        for raw, action in zip(block, actions, strict=True):
            prior_step = self.observation["step_count"]
            previous_eef = self.state[:3]
            observation, reward, _, _, info = self.control.call("env.step_native", action)
            self._capture(observation, info)
            step = observation["step_count"]
            if step == prior_step:
                if not records:
                    raise RuntimeApiError(make_error(
                        ErrorCode.DEADLINE_EXCEEDED, "Gym ended the episode before another action",
                        retryable=False))
                break
            privileged_state = self.scene.privileged_critic_state()
            details = {"privileged_state": privileged_state}
            if self.critic is not None:
                features = extract_libero_critic_features(
                    {"states": self.state}, step_index=step, reward=reward, terminated=self.terminated,
                    truncated=self.truncated, privileged_state=privileged_state,
                    action=raw, previous_eef=previous_eef)
                if self.transfer_critics:
                    hits = []
                    for required, critic in self.transfer_critics:
                        if required <= features.keys():
                            hits.extend(critic.evaluate(features, step_index=step))
                        else:
                            critic.reset()
                else:
                    hits = self.critic.evaluate(features, step_index=step)
                proposals.extend(hits)
                details.update(step_index=step, state=features,
                               critic_proposal_rule_ids=[hit["rule_id"] for hit in hits])
            records.append(PerStepRecord(step_index=step, reward=reward, terminated=self.terminated,
                                         truncated=self.truncated, observation=self._frame(), info=details))
            if self.terminated or self.truncated or (proposals and self.interrupt):
                break
        return self._step_result(request_id, records=records, proposals=proposals)

    def extension(self, method, arguments):
        if method == "critic_state":
            return self.scene.privileged_critic_state(**arguments)
        if method == "privileged_contacts":
            return self.scene.privileged_contacts(**arguments)
        if method == "semantic_joint_plan":
            return privileged_semantic_joint_plan(self.info["scene_state"], arm="primary", **arguments)
        if method == "cached_image":
            return {"available": True, "image": encode_image(self._policy_image("agentview"))}
        if method == "raw_obs":
            arm = self.observation["arms"]["primary"]
            arrays = {
                "robot0_eef_pos": self.position, "robot0_eef_quat": self.rotation.as_quat(),
                "robot0_gripper_qpos": arm["gripper_joint_positions"],
                **{f"{row['name']}_pos": np.asarray(row["position"]) for row in self.info["scene_objects"]},
            }
            for name, camera in self.observation["cameras"].items():
                arrays[f"{name}_image"] = camera["rgb"][::-1]
                arrays[f"{name}_depth"] = camera["depth"][::-1, :, None]
            return {"available": True, "scalars": {},
                    "arrays": {key: encode_array(value) for key, value in arrays.items()}}
        if method in {"get_camera_meta", "render_camera"}:
            camera = self.control.call(f"env.{method}", arguments["camera_name"],
                                       arguments["height"], arguments["width"])
            if method == "render_camera":
                return {"available": True, "image": encode_image(camera["rgb"]),
                        "depth": encode_array(camera["depth"].astype(np.float32)) if arguments.get("depth") else None}
            transform = np.eye(4)
            pose = camera["pose"]
            transform[:3, :3] = Rotation.from_quat(pose[3:][[1, 2, 3, 0]]).as_matrix()
            transform[:3, 3] = pose[:3]
            return {"camera_name": arguments["camera_name"], "height": arguments["height"],
                    "width": arguments["width"], "intrinsic_K": camera["intrinsics"].tolist(),
                    "extrinsic_cam2world": (self.world_from_base @ transform).tolist()}
        raise ValueError(f"unsupported LIBERO extension: {method}")


@contextmanager
def serve(runtime, llm_url, *, context=None):
    """Expose one local Runtime and carry experiment context to the Gym model gateway."""
    token = token_hex(24)
    context = current_context() if context is None else context
    lock = Lock()
    llm_paths = {"/v1/models", "/v1/responses", "/v1/responses/compact", "/v1/chat/completions"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self):
            if not compare_digest(self.headers.get("Authorization", ""), f"Bearer {token}"):
                self.send_error(401)
                return
            path = urlsplit(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= 64 * 1024 * 1024:
                self.send_error(413)
                return
            body = self.rfile.read(length)
            if path in llm_paths:
                style = self.headers.get("Content-Type", "application/json")
                with httpx.stream(
                    self.command, llm_url.rstrip("/") + path.removeprefix("/v1"), content=body,
                    headers={"Content-Type": style, **headers(child_context(context, request=True))},
                    timeout=None, trust_env=False,
                ) as response:
                    self.send_response(response.status_code)
                    self.send_header("Content-Type", response.headers.get("Content-Type", "application/json"))
                    self.end_headers()
                    try:
                        for chunk in response.iter_bytes():
                            self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                return
            if runtime is None or self.command != "POST":
                self.send_error(404)
                return
            with lock:
                try:
                    result = ok(runtime.dispatch(path, wire.decode_bytes(body)))
                except RuntimeApiError as exc:
                    result = err(exc.info)
                except (KeyError, TypeError, ValueError) as exc:
                    result = err(make_error(ErrorCode.INVALID_ARGUMENT, str(exc)))
                except Exception as exc:
                    result = err(make_error(ErrorCode.INTERNAL, str(exc)))
            encoded = wire.encode_bytes([result])
            self.send_response(200)
            self.send_header("Content-Type", "application/msgpack")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        do_GET = respond
        do_POST = respond

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .1}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", token
        finally:
            server.shutdown()
            thread.join()
