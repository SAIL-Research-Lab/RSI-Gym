"""Controller-owned inference; never replay a physical service on failure."""
from ..io import InputError, write_json
from ..robodojo_server.client import correction_targets
from ..robodojo_server.gate_assessment import validate_assessment
from ..robodojo_server.validation import validate_response
from ..skill.schema import _obj
from .output_contract import compact_response_schema
from .subtask_instruction import format_prompt, render_instruction, schema as subtask_schema


class GymEpisode:
    """ESI episode tools over a platform session and a policy-space step function."""

    control_tools = ('gym_start', 'gym_execute')

    def __init__(self, session, predict, step, *, poses, preview, correct, arms, chunk_size, route):
        self.session, self.predict, self.step = session, predict, step
        self.poses, self.preview, self.correct = poses, preview, correct
        self.arms = arms
        self.task = session.description['task']
        self.instruction = self.task['instruction']
        self.output = session.output.parent / 'controller'
        self.output.mkdir(parents=True)
        self.student_steps = min(chunk_size, 15)
        self.feedforward = route == 'subtask_feedforward_v1'
        self.phase, self.tick = 'start', 0
        self.history = []
        self.counters = dict(teacher_steps=0, interventions=0)

    def next_call(self):
        if self.phase == 'start':
            return dict(tool=self.control_tools[0])
        if self.phase == 'infer':
            return dict(tool='pi05_infer', observation_id=self.tick)
        if self.phase == 'execute':
            return dict(tool=self.control_tools[1], decision_id=self.prediction_id)
        return None

    def tool_specs(self):
        text = {'type': 'string'}

        response = compact_response_schema(arms=self.arms, student_steps=self.student_steps)
        specs = [
            dict(type='function', name=self.control_tools[0], description='Start the assigned episode.',
                 inputSchema=_obj({})),
            dict(type='function', name=self.control_tools[1],
                 description='Review the trajectory. Execute a student prefix, set an end-effector '
                             'target, edit the prefix, or stop. Use the frame shown in current_state.',
                 inputSchema=_obj(dict(response=response))),
        ]
        if self.feedforward:
            subtask = subtask_schema()
            if len(self.arms) == 1:
                subtask['anyOf'][0]['properties']['arm']['enum'] = list(self.arms)
            specs.append(dict(type='function', name='pi05_infer',
                description='Select an intent and optional subtask for the controlled arms.',
                inputSchema=_obj(dict(observation_id={'type': 'integer'}, current_intent=text, subtask=subtask))))
        return specs

    def start(self):
        self.observation, self.info = self.session.reset()
        return self._observe()

    def _observe(self):
        self.tick = self.observation['step_count']
        self.reason = self._terminal_reason()
        self.phase = 'done' if self.reason else 'infer'
        return self._packet()

    def _packet(self):
        from PIL import Image

        packet = dict(episode_id=self.session.episode_id, step_id=self.tick, next_call=self.next_call(),
                      episode_time_remaining_s=self.observation['episode_time_remaining_s'],
                      rollout_finished=self.phase == 'done')
        if self.phase == 'done':
            return packet
        packet['current_state'] = self.poses(self.observation)
        packet['images'] = []
        for name, camera in self.observation['cameras'].items():
            path = self.output / f'{self.tick:06d}-{name}.png'
            if not path.is_file():
                Image.fromarray(camera['rgb']).save(path)
            packet['images'].append(dict(name=name, path=str(path)))
        if self.history:
            packet['previous_result'] = self.history[-1]
        if self.phase == 'execute':
            packet['student_eef_trajectory'] = self.trajectory
            if self.feedforward:
                packet['conditioning'] = self.conditioning
        return packet

    def infer(self, observation_id, current_intent=None, subtask=None):
        if self.phase != 'infer' or observation_id != self.tick:
            raise InputError('Use the latest observation_id')
        if self.feedforward and (not isinstance(current_intent, str) or not current_intent.strip()):
            raise InputError('Supply a current intent before requesting inference')
        text = render_instruction(subtask)
        prompt = format_prompt(self.instruction, text)
        self.proposal = self.predict(self.observation, prompt)
        self.trajectory = self.preview(self.observation, self.proposal)
        self.prediction_id = f'{self.session.episode_id}:{self.tick}:{len(self.history)}'
        if self.feedforward:
            self.conditioning = dict(episode_id=self.session.episode_id, step_id=self.tick,
                prediction_id=self.prediction_id, episode_instruction=self.instruction,
                current_intent=current_intent, subtask=subtask, subtask_text=text, effective_prompt=prompt)
        self.phase = 'execute'
        return self._packet()

    def infer_subtask(self, arguments):
        return self.infer(arguments['observation_id'], arguments['current_intent'], arguments['subtask'])

    def _terminal_reason(self):
        return next((key for key in ('task_success', 'terminated', 'truncated') if self.observation[key]), None)

    def _step(self, action):
        self.observation, _, _, _, self.info = self.step(self.observation, action)
        self.tick = self.observation['step_count']
        return self.observation

    def execute(self, response):
        if response['decision_id'] != self.prediction_id:
            raise InputError('Use the latest decision_id')
        mode, start = response['mode'], self.tick
        source = {'student': 'student', 'eef': 'gpt_eef', 'edit': 'gpt_eef', 'stop': 'gpt_stop'}[mode]
        correction = None
        if mode == 'stop':
            self.phase, self.reason = 'done', 'teacher_stop'
        else:
            steps = response.get('steps')
            limit = min(len(self.proposal), self.student_steps if mode == 'student' else 5)
            if type(steps) is not int or not 1 <= steps <= limit:
                raise InputError(f'Set steps to an integer from 1 to {limit}')
            try:
                validate_assessment(response, {'step_id': start})
                if mode in ('eef', 'edit'):
                    field = 'target' if mode == 'eef' else 'edit'
                    values = response.get(field)
                    if (not isinstance(values, dict) or set(values) != set(self.arms)
                            or not all(isinstance(value, dict) for value in values.values())):
                        raise ValueError(f'{field} must map exactly {", ".join(self.arms)} to arm objects')
                    if mode == 'eef':
                        poses = self.poses(self.observation)
                        for arm, target in values.items():
                            validate_response(dict(response, request_id=self.prediction_id, target=target),
                                              dict(request_id=self.prediction_id, current_eef=poses[arm]))
                targets = correction_targets(response, self.trajectory) if mode != 'student' else None
            except KeyError as error:
                raise InputError(f'Missing required field: {error.args[0]}') from error
            except (TypeError, ValueError) as error:
                raise InputError(str(error)) from error
            if mode == 'student':
                for action in self.proposal[:steps]:
                    self._step(action)
                    if self._terminal_reason():
                        break
            else:
                correction = self.correct(targets, self.observation, self._step, steps,
                                          len(self.history), self.prediction_id)
                self.counters['teacher_steps'] += self.tick - start
                self.counters['interventions'] += 1
        record = dict(decision=len(self.history), start_tick=start, end_tick=self.tick,
                      executed_steps=self.tick-start, prediction_id=self.prediction_id,
                      source=source, response=response)
        if correction is not None:
            record['correction_result'] = dict(correction, executed_steps=record['executed_steps'])
        if self.feedforward:
            record['conditioning'] = self.conditioning
        if self.observation['task_success']:
            record['motion_result'] = {'status': 'task_success'}
        self.history.append(record)
        write_json(self.output/'history.json', self.history)
        return self._packet() if self.phase == 'done' else self._observe()


def dispatch(rollout, name, arguments, timing, call_id):
    gym_tools = getattr(rollout, 'control_tools', None)
    feedforward = getattr(rollout, 'feedforward', False)
    if feedforward and gym_tools is None:
        return rollout.dispatch_feedforward(name, arguments, timing, call_id)
    start, execute = gym_tools or ('robodojo_start', 'robodojo_execute')
    if gym_tools and (rollout.next_call() or {}).get('tool') != name:
        raise InputError('Use the latest next_call for this episode')
    if feedforward and name == 'pi05_infer':
        with timing.span('service.pi05_infer', step_id=rollout.tick, call_id=call_id):
            return rollout.infer_subtask(arguments)
    handlers = {start: rollout.start, execute: rollout.execute}
    if name not in handlers:
        raise InputError('Only robodojo_start and robodojo_execute are available; inference is automatic')
    # Keep service timing comparable to baseline: automatic inference is a
    # separate sibling span, not hidden inside the execute service duration.
    with timing.span('service.' + name, step_id=rollout.tick, call_id=call_id):
        observation = handlers[name](**arguments)
    if rollout.phase == 'done':
        if not observation.get('rollout_finished'):
            raise RuntimeError('Terminal state and observation disagree')
        return observation
    if feedforward:
        return observation
    try:
        if rollout.phase != 'infer' or observation.get('rollout_finished'):
            raise RuntimeError('Expected a fresh nonterminal observation')
        next_call = rollout.next_call()
        if not next_call or next_call['tool'] != 'pi05_infer':
            raise RuntimeError('Expected internal pi05_infer next_call')
        with timing.span('service.pi05_infer', step_id=rollout.tick,
                         call_id=call_id, automatic=True):
            proposal = rollout.infer(**{k: v for k, v in next_call.items() if k != 'tool'})
        for key in ('episode_id', 'step_id'):
            if proposal[key] != observation[key]:
                raise RuntimeError(f'Observation/proposal {key} mismatch')
        if (rollout.phase != 'execute' or proposal['next_call']['tool'] != execute or
                (gym_tools is None and (proposal['request_id'] != rollout.request['request_id'] or
                                       proposal['proposal_path'] != str(rollout.proposal_path)))):
            raise RuntimeError('Fresh proposal identity or next_call mismatch')
        # Observation-only fields (task_context, result, arrays/history paths)
        # survive. Proposal supplies fresh counters/request/next_call. Images
        # appear once and come from this same observation.
        return dict(observation, **proposal)
    except InputError as error:
        # start/execute already succeeded. A recoverable no_execution reply
        # would be false and could cause a reset or action replay.
        raise RuntimeError('Automatic inference failed after service completion; '
                           'do not replay start/execute') from error
