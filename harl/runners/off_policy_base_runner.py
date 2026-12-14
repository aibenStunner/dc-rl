"""Base runner for off-policy algorithms.

Fixed-month validation, warm start and warm-up are defined for hasac and had3qn, and for
haddpg, hatd3, maddpg and matd3 behind the pipeline environment's three-bin adapter, the
off-policy algorithms the thesis pipeline runs, and refused for the others:

- Validation (``eval.fixed_month_validation.enabled``) runs through the on-policy runners'
  ``ValidationMixin`` every ``train.eval_interval`` environment steps of the training loop
  (loop step x ``n_rollout_threads``), in place of the legacy evaluate-and-save path, whose
  ``eval_interval`` keeps counting loop steps. The interval must be whole updates
  (``check_validation_interval``). The validation actors act deterministically:
  ``DeterministicPolicyActor`` for hasac, ``QNetActor`` for had3qn and ``ThreeBinActor`` for the
  four continuous algorithms, from ``harl.utils.pretrained_actors.validation_actor``, the rule the
  pipeline's transfer gate and month scorer also use. A continuous algorithm validates only with
  ``pipeline_lockstep.action_adapter``, and its validation plays that environment without the
  adapter (``validation_env_args``), because ``ThreeBinActor`` acts in bins already. A validation
  leaves every training random stream where it found it.
- Warm start (``train.init_actors``): hasac loads each agent's actor; had3qn loads each
  agent's Q-network, and the continuous algorithms each agent's policy, then refresh that
  agent's target network from it.
- Warm-up (D7): hasac, haddpg, hatd3, maddpg and matd3 skip their actor updates (hasac also its
  temperature updates, the others also their target policies' soft updates) for the first
  ``train.actor_warmup_updates`` updates' worth of training-loop environment steps,
  ``actor_warmup_updates x episode_length x n_rollout_threads``, while the critics and their
  targets train, and the validations in that window are warm-up records. had3qn takes no
  warm-up; a warm-started had3qn run validates once before its first update instead, and that
  report is its warm-up record.
- Under ``state_type: FP`` the buffer stacks every agent's view of a sample, while the joint
  actions hold one row per sample. The continuous critics join the two row by row, so the runners
  repeat the joint actions once per view (``_fp_joint_actions``, ``_fp_policy_actions``), as the
  hasac and had3qn critics do inside their own ``train``.
"""
import os
import random
import time
import torch
import numpy as np
import setproctitle
from harl.common.valuenorm import ValueNorm
from torch.distributions import Categorical
from harl.utils.trans_tools import _t2n
from harl.utils.envs_tools import (
    make_eval_env,
    make_train_env,
    make_render_env,
    set_seed,
    get_num_agents,
)
from harl.utils.models_tools import init_device
from harl.utils.configs_tools import init_dir, save_config, get_task_name
from harl.algorithms.actors import ALGO_REGISTRY
from harl.algorithms.critics import CRITIC_REGISTRY
from harl.common.buffers.off_policy_buffer_ep import OffPolicyBufferEP
from harl.common.buffers.off_policy_buffer_fp import OffPolicyBufferFP
from harl.envs import LOGGER_REGISTRY
from harl.envs.sustaindc.pipeline_env import pipeline_action_adapter, validation_env_args
from harl.envs.sustaindc.sequential import sequential_battery_index
from harl.runners.validation_mixin import ValidationMixin, validation_cases
# The adapters and the warm-start builder live beside build_initial_actor so the pipeline's
# transfer gate and month scorer use exactly this runner's validation rule; imported back here.
from harl.utils.pretrained_actors import (  # noqa: F401 - re-exported names
    CONTINUOUS_ADAPTER_ALGORITHMS,
    OFF_POLICY_STATE_SHAPE,
    OFF_POLICY_VALIDATED_ALGORITHMS,
    DeterministicPolicyActor,
    OffPolicyObservationSlice,
    QNetActor,
    actor_warmup_updates,
    build_initial_off_policy_agent,
    cpu_validation_agent,
    initial_actor_entries,
    validation_actor,
)

# The transition run() and warmup() build, field by field; insert() unpacks it in this order.
TRANSITION_FIELDS = (
    "share_obs",
    "obs",
    "actions",
    "available_actions",
    "rewards",
    "dones",
    "infos",
    "next_share_obs",
    "next_obs",
    "next_available_actions",
)
NEXT_OBS = TRANSITION_FIELDS.index("next_obs")

# The algorithms whose validation actors, warm start and warm-up this runner defines.
VALIDATED_ALGORITHMS = OFF_POLICY_VALIDATED_ALGORITHMS + CONTINUOUS_ADAPTER_ALGORITHMS
# D7: hasac holds its actors and temperatures during warm-up, and the continuous algorithms
# their actors and target policies; had3qn takes none.
ACTOR_WARMUP_ALGORITHMS = ("hasac",) + CONTINUOUS_ADAPTER_ALGORITHMS


def off_policy_actor_warmup_steps(algo_args, *, algo):
    """Training-loop environment steps of critic-only updates, 0 without a warm-up.

    ``train.actor_warmup_updates`` counts updates' worth of environment steps, an update
    being ``episode_length x n_rollout_threads`` steps as in the on-policy runners. It is
    checked by ``actor_warmup_updates``, so a positive value needs fixed-month validation,
    an algorithm in ``ACTOR_WARMUP_ALGORITHMS`` and an update left after it. Without a
    warm-up nothing else is read: the haddpg, hatd3, maddpg and matd3 yamls have no
    ``episode_length``.
    """
    updates = actor_warmup_updates(algo_args, supported=algo in ACTOR_WARMUP_ALGORITHMS)
    if updates == 0:
        return 0
    train = algo_args["train"]
    return updates * train["episode_length"] * train["n_rollout_threads"]


def check_validation_interval(train):
    """Refuse a fixed-month validation interval that is not whole updates; return an update's steps.

    Under fixed-month validation ``train.eval_interval`` counts environment steps of the
    training loop and must be a positive multiple of one update, ``episode_length x
    n_rollout_threads`` steps. The pipeline's warm-up check (``pipeline/stages.py``
    ``_warmup_updates_validated``) turns the interval back into updates and stops on a
    remainder, so the runner and the stage accept the same intervals.
    """
    # The unit is chosen by algorithm group: pipeline/stages.py (_warmup_updates_validated)
    # and pipeline/config.py (seed_config) count eval_interval in environment steps for the
    # groups in OFF_POLICY_GROUPS, 'port' and 'opt_in', the algorithms of this runner.
    episode, threads = train.get("episode_length"), train.get("n_rollout_threads")
    for name, value in (("episode_length", episode), ("n_rollout_threads", threads)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"train.{name} {value!r} must be a positive integer under fixed-month validation")
    unit = episode * threads
    interval = train.get("eval_interval")
    if type(interval) is not int or interval <= 0 or interval % unit:
        raise ValueError(
            f"train.eval_interval {interval!r} counts environment steps under fixed-month validation and must "
            f"be a positive multiple of one update, episode_length {episode} x n_rollout_threads {threads} "
            f"= {unit} steps"
        )
    return unit


class OffPolicyBaseRunner(ValidationMixin):
    """Base runner for off-policy algorithms."""

    def __init__(self, args, algo_args, env_args):
        """Initialize the OffPolicyBaseRunner class.

        Args:
            args: command-line arguments parsed by argparse. Three keys: algo, env, exp_name.
            algo_args: arguments related to algo, loaded from config file and updated with unparsed command-line arguments.
            env_args: arguments related to env, loaded from config file and updated with unparsed command-line arguments.
        """
        self.args = args
        self.algo_args = algo_args
        self.env_args = env_args
        self._closed = False
        # SustainDC battery.observation_timing 'current': as in the on-policy
        # runner, the battery actor decides on begin_step's observation of this
        # interval's gross load. None in previous timing.
        self.sequential_battery_index = (
            sequential_battery_index(env_args) if args["env"] == "sustaindc" else None
        )
        if (
            self.sequential_battery_index is not None
            and algo_args["render"]["use_render"]
        ):
            raise NotImplementedError(
                "battery.observation_timing 'current' has no off-policy render path"
            )
        # Current timing only: the latest transition, held until the next
        # interval's begin_step gives the battery's next decision observation.
        self._held_transition = None

        algo = args["algo"]
        self.fixed_validation = dict(algo_args["eval"].get("fixed_month_validation", {}))
        self.fixed_validation_enabled = bool(self.fixed_validation.get("enabled", False))
        if self.fixed_validation_enabled:
            if algo not in VALIDATED_ALGORITHMS:
                raise ValueError(
                    f"eval.fixed_month_validation is defined for {list(VALIDATED_ALGORITHMS)} "
                    f"in the off-policy runners, not {algo}"
                )
            if algo in CONTINUOUS_ADAPTER_ALGORITHMS:
                block = env_args.get("pipeline_lockstep") if args["env"] == "sustaindc" else None
                if not isinstance(block, dict) or pipeline_action_adapter(env_args) is None:
                    raise ValueError(
                        f"eval.fixed_month_validation of {algo} needs pipeline_lockstep.action_adapter: "
                        "its validation actor plays three_bin of its action, the adapter's bins"
                    )
            validation_cases(self.fixed_validation)  # refuse a malformed cases key before any training
        self.validation_event = 0
        self.warmup_event = 0
        # Environment steps of the training loop through the loop step in progress, 0
        # before it. The random-action buffer fill before the loop is not counted.
        self.train_env_steps = 0
        # validate_fixed_months hands every actor a zero recurrent state of this shape;
        # the off-policy actors have none and pass it back.
        self.recurrent_n, self.rnn_hidden_size = OFF_POLICY_STATE_SHAPE
        # Refuses a bad warm-up setting before any environment is built.
        self.actor_warmup_steps = off_policy_actor_warmup_steps(algo_args, algo=algo)
        if self.fixed_validation_enabled:
            # After the warm-up check, so a refused warm-up is named first.
            check_validation_interval(algo_args["train"])

        if "policy_freq" in self.algo_args["algo"]:
            self.policy_freq = self.algo_args["algo"]["policy_freq"]
        else:
            self.policy_freq = 1

        self.state_type = env_args.get("state_type", "EP")
        self.share_param = algo_args["algo"]["share_param"]
        self.fixed_order = algo_args["algo"]["fixed_order"]

        set_seed(algo_args["seed"])
        self.device = init_device(algo_args["device"])
        self.task_name = get_task_name(args["env"], env_args)
        if not self.algo_args["render"]["use_render"]:
            self.run_dir, self.log_dir, self.save_dir, self.writter = init_dir(
                args["env"],
                env_args,
                args["algo"],
                args["exp_name"],
                algo_args["seed"]["seed"],
                logger_path=algo_args["logger"]["log_dir"],
                main_args=args,
                algo_args=algo_args,
                job_type=args.get("tracking_job_type", "train"),
            )
            save_config(args, algo_args, env_args, self.run_dir)
            self.log_file = open(
                os.path.join(self.run_dir, "progress.txt"), "w", encoding="utf-8"
            )
        setproctitle.setproctitle(
            str(args["algo"]) + "-" + str(args["env"]) + "-" + str(args["exp_name"])
        )

        # env
        if self.algo_args["render"]["use_render"]:  # make envs for rendering
            (
                self.envs,
                self.manual_render,
                self.manual_expand_dims,
                self.manual_delay,
                self.env_num,
            ) = make_render_env(args["env"], algo_args["seed"]["seed"], env_args)
        else:  # make envs for training and evaluation
            self.envs = make_train_env(
                args["env"],
                algo_args["seed"]["seed"],
                algo_args["train"]["n_rollout_threads"],
                env_args,
            )
            self.eval_envs = (
                make_eval_env(
                    args["env"],
                    algo_args["seed"]["seed"],
                    algo_args["eval"]["n_eval_rollout_threads"],
                    env_args,
                )
                if algo_args["eval"]["use_eval"]
                else None
            )
        if self.fixed_validation_enabled and algo in CONTINUOUS_ADAPTER_ALGORITHMS:
            # The mixin validates on self.env_args. ThreeBinActor acts in bins, so it plays the
            # environment without the adapter; every other run keeps the very same arguments.
            self.env_args = validation_env_args(env_args)
        self.num_agents = get_num_agents(args["env"], env_args, self.envs)
        self.agent_deaths = np.zeros(
            (self.algo_args["train"]["n_rollout_threads"], self.num_agents, 1)
        )

        self.action_spaces = self.envs.action_space
        for agent_id in range(self.num_agents):
            self.action_spaces[agent_id].seed(algo_args["seed"]["seed"] + agent_id + 1)

        # train.init_actors starts the listed agents from saved networks
        initial_entries = initial_actor_entries(algo_args, self.num_agents)
        if initial_entries is not None and args["algo"] not in VALIDATED_ALGORITHMS:
            raise ValueError(
                f"train.init_actors warm start is defined for {list(VALIDATED_ALGORITHMS)}, not {args['algo']}"
            )
        # had3qn has no actor warm-up: a warm-started run validates its starting
        # Q-networks once, before the first update, as its warm-up record.
        self._warmup_record_before_updates = (
            args["algo"] == "had3qn"
            and initial_entries is not None
            and self.fixed_validation_enabled
        )

        print("share_observation_space: ", self.envs.share_observation_space)
        print("observation_space: ", self.envs.observation_space)
        print("action_space: ", self.envs.action_space)

        if self.share_param:
            self.actor = []
            agent = ALGO_REGISTRY[args["algo"]](
                {**algo_args["model"], **algo_args["algo"]},
                self.envs.observation_space[0],
                self.envs.action_space[0],
                device=self.device,
            )
            self.actor.append(agent)
            for agent_id in range(1, self.num_agents):
                assert (
                    self.envs.observation_space[agent_id]
                    == self.envs.observation_space[0]
                ), "Agents have heterogeneous observation spaces, parameter sharing is not valid."
                assert (
                    self.envs.action_space[agent_id] == self.envs.action_space[0]
                ), "Agents have heterogeneous action spaces, parameter sharing is not valid."
                self.actor.append(self.actor[0])
        else:
            self.actor = []
            for agent_id in range(self.num_agents):
                if initial_entries is not None:
                    agent = build_initial_off_policy_agent(
                        initial_entries[agent_id],
                        index=agent_id,
                        algo=args["algo"],
                        algo_args=algo_args,
                        obs_space=self.envs.observation_space[agent_id],
                        act_space=self.envs.action_space[agent_id],
                        device=self.device,
                    )
                else:
                    agent = ALGO_REGISTRY[args["algo"]](
                        {**algo_args["model"], **algo_args["algo"]},
                        self.envs.observation_space[agent_id],
                        self.envs.action_space[agent_id],
                        device=self.device,
                    )
                self.actor.append(agent)

        if not self.algo_args["render"]["use_render"]:
            self.critic = CRITIC_REGISTRY[args["algo"]](
                {**algo_args["train"], **algo_args["model"], **algo_args["algo"]},
                self.envs.share_observation_space[0],
                self.envs.action_space,
                self.num_agents,
                self.state_type,
                device=self.device,
            )
            if self.state_type == "EP":
                self.buffer = OffPolicyBufferEP(
                    {**algo_args["train"], **algo_args["model"], **algo_args["algo"]},
                    self.envs.share_observation_space[0],
                    self.num_agents,
                    self.envs.observation_space,
                    self.envs.action_space,
                )
            elif self.state_type == "FP":
                self.buffer = OffPolicyBufferFP(
                    {**algo_args["train"], **algo_args["model"], **algo_args["algo"]},
                    self.envs.share_observation_space[0],
                    self.num_agents,
                    self.envs.observation_space,
                    self.envs.action_space,
                )
            else:
                raise NotImplementedError

        if (
            "use_valuenorm" in self.algo_args["train"].keys()
            and self.algo_args["train"]["use_valuenorm"]
        ):
            self.value_normalizer = ValueNorm(1, device=self.device)
        else:
            self.value_normalizer = None
            
        self.logger = LOGGER_REGISTRY[args["env"]](
                args, algo_args, env_args, self.num_agents, self.writter, self.run_dir
            )

        if self.algo_args["train"]["model_dir"] is not None:
            self.restore()

        self.total_it = 0  # total iteration

        if (
            "auto_alpha" in self.algo_args["algo"].keys()
            and self.algo_args["algo"]["auto_alpha"]
        ):
            self.target_entropy = []
            for agent_id in range(self.num_agents):
                if (
                    self.envs.action_space[agent_id].__class__.__name__ == "Box"
                ):  # Differential entropy can be negative
                    self.target_entropy.append(
                        -np.prod(self.envs.action_space[agent_id].shape)
                    )
                else:  # Discrete entropy is always positive. Thus we set the max possible entropy as the target entropy
                    self.target_entropy.append(
                        -0.98
                        * np.log(1.0 / np.prod(self.envs.action_space[agent_id].shape))
                    )
            self.log_alpha = []
            self.alpha_optimizer = []
            self.alpha = []
            for agent_id in range(self.num_agents):
                _log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
                self.log_alpha.append(_log_alpha)
                self.alpha_optimizer.append(
                    torch.optim.Adam(
                        [_log_alpha], lr=self.algo_args["algo"]["alpha_lr"]
                    )
                )
                self.alpha.append(torch.exp(_log_alpha.detach()))
        elif "alpha" in self.algo_args["algo"].keys():
            self.alpha = [self.algo_args["algo"]["alpha"]] * self.num_agents

    def run(self):
        """Run the training (or rendering) pipeline."""
        if self.algo_args["render"]["use_render"]:  # render, not train
            self.render()
            return
        self.train_episode_rewards = np.zeros(
            self.algo_args["train"]["n_rollout_threads"]
        )
        self.done_episodes_rewards = []
        # warmup
        print("start warmup")
        obs, share_obs, available_actions = self.warmup()
        print("finish warmup, start training")
        self.train_env_steps = 0
        if self._warmup_record_before_updates:
            print(
                f"Env {self.args['env']} Task {self.task_name} Algo {self.args['algo']} Exp {self.args['exp_name']} "
                "fixed-month validation of the warm-started Q-networks before the first update (warm-up record)"
            )
            self._validate(warmup=True)
        # train and eval
        steps = (
            self.algo_args["train"]["num_env_steps"]
            // self.algo_args["train"]["n_rollout_threads"]
        )
        update_num = int(  # update number per train
            self.algo_args["train"]["update_per_train"]
            * self.algo_args["train"]["train_interval"]
        )
        for step in range(1, steps + 1):
            self.train_env_steps = step * self.algo_args["train"]["n_rollout_threads"]
            if self.sequential_battery_index is None:
                actions = self.get_actions(
                    obs, available_actions=available_actions, add_random=True
                )
            else:
                actions, obs = self.get_decision_actions(
                    self.envs, obs, available_actions=available_actions, add_random=True
                )
                self._insert_held_transition(obs)
            (
                new_obs,
                new_share_obs,
                rewards,
                dones,
                infos,
                new_available_actions,
            ) = self.envs.step(
                actions
            )  # rewards: (n_threads, n_agents, 1); dones: (n_threads, n_agents)
            # available_actions: (n_threads, ) of None or (n_threads, n_agents, action_number)
            next_obs = new_obs.copy()
            next_share_obs = new_share_obs.copy()
            next_available_actions = new_available_actions.copy()
            data = (
                share_obs,
                obs.transpose(1, 0, 2),
                actions.transpose(1, 0, 2),
                available_actions.transpose(1, 0, 2)
                if len(np.array(available_actions).shape) == 3
                else None,
                rewards,
                dones,
                infos,
                next_share_obs,
                next_obs,
                next_available_actions.transpose(1, 0, 2)
                if len(np.array(available_actions).shape) == 3
                else None,
            )
            self._store_transition(data)
            obs = new_obs
            share_obs = new_share_obs
            available_actions = new_available_actions
            if step % self.algo_args["train"]["train_interval"] == 0:
                if self.algo_args["train"]["use_linear_lr_decay"]:
                    if self.share_param:
                        self.actor[0].lr_decay(step, steps)
                    else:
                        for agent_id in range(self.num_agents):
                            self.actor[agent_id].lr_decay(step, steps)
                    self.critic.lr_decay(step, steps)
                for _ in range(update_num):
                    self.train()
            if self.fixed_validation_enabled:
                if self.train_env_steps % self.algo_args["train"]["eval_interval"] == 0:
                    warmup_record = self.in_actor_warmup()
                    print(
                        f"Env {self.args['env']} Task {self.task_name} Algo {self.args['algo']} Exp {self.args['exp_name']} "
                        f"fixed-month validation at step {self._total_env_steps()} / {self.algo_args['train']['num_env_steps']}"
                        + (" (warm-up record)" if warmup_record else "")
                    )
                    self._validate(warmup=warmup_record)
            elif step % self.algo_args["train"]["eval_interval"] == 0:
                cur_step = (
                    self.algo_args["train"]["warmup_steps"]
                    + step * self.algo_args["train"]["n_rollout_threads"]
                )
                if self.algo_args["eval"]["use_eval"]:
                    print(
                        f"Env {self.args['env']} Task {self.task_name} Algo {self.args['algo']} Exp {self.args['exp_name']} Evaluation at step {cur_step} / {self.algo_args['train']['num_env_steps']}:"
                    )
                    self.eval(cur_step)
                else:
                    print(
                        f"Env {self.args['env']} Task {self.task_name} Algo {self.args['algo']} Exp {self.args['exp_name']} Step {cur_step} / {self.algo_args['train']['num_env_steps']}, average step reward in buffer: {self.buffer.get_mean_rewards()}.\n"
                    )
                    if len(self.done_episodes_rewards) > 0:
                        aver_episode_rewards = np.mean(self.done_episodes_rewards)
                        print(
                            "Some episodes done, average episode reward is {}.\n".format(
                                aver_episode_rewards
                            )
                        )
                        self.log_file.write(
                            ",".join(map(str, [cur_step, aver_episode_rewards])) + "\n"
                        )
                        self.log_file.flush()
                        self.done_episodes_rewards = []
                self.save()

    def warmup(self):
        """Warmup the replay buffer with random actions"""
        warmup_steps = (
            self.algo_args["train"]["warmup_steps"]
            // self.algo_args["train"]["n_rollout_threads"]
        )
        # obs: (n_threads, n_agents, dim)
        # share_obs: (n_threads, n_agents, dim)
        # available_actions: (threads, n_agents, dim)
        obs, share_obs, available_actions = self.envs.reset()
        # A transition held from before the reset has no next observation.
        self._held_transition = None
        for _ in range(warmup_steps):
            # action: (n_threads, n_agents, dim)
            actions = self.sample_actions(available_actions)
            if self.sequential_battery_index is not None:
                # Random actions do not read observations, so the battery's
                # sample stands; the interval begins with the earlier agents'.
                obs = self._begin_interval(
                    self.envs, obs, actions[:, : self.sequential_battery_index]
                )
                self._insert_held_transition(obs)
            (
                new_obs,
                new_share_obs,
                rewards,
                dones,
                infos,
                new_available_actions,
            ) = self.envs.step(actions)
            next_obs = new_obs.copy()
            next_share_obs = new_share_obs.copy()
            next_available_actions = new_available_actions.copy()
            data = (
                share_obs,
                obs.transpose(1, 0, 2),
                actions.transpose(1, 0, 2),
                available_actions.transpose(1, 0, 2)
                if len(np.array(available_actions).shape) == 3
                else None,
                rewards,
                dones,
                infos,
                next_share_obs,
                next_obs,
                next_available_actions.transpose(1, 0, 2)
                if len(np.array(available_actions).shape) == 3
                else None,
            )
            self._store_transition(data)
            obs = new_obs
            share_obs = new_share_obs
            available_actions = new_available_actions
        return obs, share_obs, available_actions

    def _store_transition(self, data):
        """Insert a transition; in current battery timing, hold it instead.

        The battery's next observation is the one it decides on in the next
        interval, which only that interval's begin_step returns, so a held
        transition enters the buffer through _insert_held_transition. Every
        interval releases the transition before it ahead of its step, so a
        transition still held here would be lost: that raises.

        Known limit, inherent to storing a decision observation: the battery's
        next observation comes from begin_step run on the earlier agents'
        behaviour actions, the ones stepped in the next interval, while the
        hasac and had3qn targets resample those agents' next actions from the
        current policies (hasac's actor on sp_next_obs, had3qn's target
        network). The target pairs the battery's next observation with
        resampled earlier actions that did not produce it.
        """
        if self.sequential_battery_index is None:
            self.insert(data)
        else:
            if self._held_transition is not None:
                raise RuntimeError(
                    "a transition is still held: storing another would drop it before "
                    "the next interval's begin_step gave its battery next observation"
                )
            self._held_transition = data

    def _insert_held_transition(self, decision_obs):
        """Insert the held transition with the battery's next observation from decision_obs.

        A thread whose episode ended keeps its terminal observation: insert
        restores it from the step's info. Its target is masked only because
        SustainDC never sets ``bad_transition``: insert then records every
        episode end, the month-end truncation included, as a termination, so
        the target multiplies the bootstrap by ``1 - term`` = 0. A wrapper that
        set ``bad_transition`` on month-end truncations would make the battery's
        target bootstrap on that terminal ``step()`` observation, which the
        battery never decides on.

        Args:
            decision_obs: (np.ndarray) this interval's decision observations,
                (n_threads, n_agents, dim), the battery's from begin_step.
        """
        if self._held_transition is None:
            return
        data, self._held_transition = self._held_transition, None
        next_obs = data[NEXT_OBS]  # (n_threads, n_agents, dim), a copy the runner made
        battery = self.sequential_battery_index
        next_obs[:, battery] = decision_obs[:, battery]
        self.insert(data)

    def _begin_interval(self, envs, obs, earlier_actions):
        """Begin the interval in current battery timing; return the decision observations.

        Calls envs.begin_step once with the actions of the agents ahead of the
        battery, (n_threads, n_earlier, action_dim), in agent order.

        Returns:
            decision_obs: (np.ndarray) a copy of obs, (n_threads, n_agents, dim),
                whose battery column holds begin_step's observation of this
                interval's gross load.
        """
        decision_obs = np.array(obs, copy=True)
        decision_obs[:, self.sequential_battery_index] = envs.begin_step(earlier_actions)
        return decision_obs

    def insert(self, data):
        (
            share_obs,  # (n_threads, n_agents, share_obs_dim)
            obs,  # (n_agents, n_threads, obs_dim)
            actions,  # (n_agents, n_threads, action_dim)
            available_actions,  # None or (n_agents, n_threads, action_number)
            rewards,  # (n_threads, n_agents, 1)
            dones,  # (n_threads, n_agents)
            infos,  # type: list, shape: (n_threads, n_agents)
            next_share_obs,  # (n_threads, n_agents, next_share_obs_dim)
            next_obs,  # (n_threads, n_agents, next_obs_dim)
            next_available_actions,  # None or (n_agents, n_threads, next_action_number)
        ) = data

        dones_env = np.all(dones, axis=1)  # if all agents are done, then env is done
        reward_env = np.mean(rewards, axis=1).flatten()
        self.train_episode_rewards += reward_env

        # valid_transition denotes whether each transition is valid or not (invalid if corresponding agent is dead)
        # shape: (n_threads, n_agents, 1)
        valid_transitions = 1 - self.agent_deaths

        self.agent_deaths = np.expand_dims(dones, axis=-1)

        # terms use False to denote truncation and True to denote termination
        if self.state_type == "EP":
            terms = np.full((self.algo_args["train"]["n_rollout_threads"], 1), False)
            for i in range(self.algo_args["train"]["n_rollout_threads"]):
                if dones_env[i]:
                    if not (
                        "bad_transition" in infos[i][0].keys()
                        and infos[i][0]["bad_transition"] == True
                    ):
                        terms[i][0] = True
        elif self.state_type == "FP":
            terms = np.full(
                (self.algo_args["train"]["n_rollout_threads"], self.num_agents, 1),
                False,
            )
            for i in range(self.algo_args["train"]["n_rollout_threads"]):
                for agent_id in range(self.num_agents):
                    if dones[i][agent_id]:
                        if not (
                            "bad_transition" in infos[i][agent_id].keys()
                            and infos[i][agent_id]["bad_transition"] == True
                        ):
                            terms[i][agent_id][0] = True

        for i in range(self.algo_args["train"]["n_rollout_threads"]):
            if dones_env[i]:
                self.done_episodes_rewards.append(self.train_episode_rewards[i])
                self.train_episode_rewards[i] = 0
                self.agent_deaths = np.zeros(
                    (self.algo_args["train"]["n_rollout_threads"], self.num_agents, 1)
                )
                if "original_obs" in infos[i][0]:
                    next_obs[i] = infos[i][0]["original_obs"].copy()
                if "original_state" in infos[i][0]:
                    next_share_obs[i] = infos[i][0]["original_state"].copy()

        if self.state_type == "EP":
            data = (
                share_obs[:, 0],  # (n_threads, share_obs_dim)
                obs,  # (n_agents, n_threads, obs_dim)
                actions,  # (n_agents, n_threads, action_dim)
                available_actions,  # None or (n_agents, n_threads, action_number)
                rewards[:, 0],  # (n_threads, 1)
                np.expand_dims(dones_env, axis=-1),  # (n_threads, 1)
                valid_transitions.transpose(1, 0, 2),  # (n_agents, n_threads, 1)
                terms,  # (n_threads, 1)
                next_share_obs[:, 0],  # (n_threads, next_share_obs_dim)
                next_obs.transpose(1, 0, 2),  # (n_agents, n_threads, next_obs_dim)
                next_available_actions,  # None or (n_agents, n_threads, next_action_number)
            )
        elif self.state_type == "FP":
            data = (
                share_obs,  # (n_threads, n_agents, share_obs_dim)
                obs,  # (n_agents, n_threads, obs_dim)
                actions,  # (n_agents, n_threads, action_dim)
                available_actions,  # None or (n_agents, n_threads, action_number)
                rewards,  # (n_threads, n_agents, 1)
                np.expand_dims(dones, axis=-1),  # (n_threads, n_agents, 1)
                valid_transitions.transpose(1, 0, 2),  # (n_agents, n_threads, 1)
                terms,  # (n_threads, n_agents, 1)
                next_share_obs,  # (n_threads, n_agents, next_share_obs_dim)
                next_obs.transpose(1, 0, 2),  # (n_agents, n_threads, next_obs_dim)
                next_available_actions,  # None or (n_agents, n_threads, next_action_number)
            )

        self.buffer.insert(data)

    def sample_actions(self, available_actions=None):
        """Sample random actions for warmup.

        Args:
            available_actions: (np.ndarray) denotes which actions are available to agent (if None, all actions available),
                                 shape is (n_threads, n_agents, action_number) or (n_threads, ) of None
        Returns:
            actions: (np.ndarray) sampled actions, shape is (n_threads, n_agents, dim)
        """
        actions = []
        for agent_id in range(self.num_agents):
            action = []
            for thread in range(self.algo_args["train"]["n_rollout_threads"]):
                if available_actions[thread] is None:
                    action.append(self.action_spaces[agent_id].sample())
                else:
                    action.append(
                        Categorical(
                            torch.tensor(available_actions[thread, agent_id, :])
                        ).sample()
                    )
            actions.append(action)
        if self.envs.action_space[agent_id].__class__.__name__ == "Discrete":
            return np.expand_dims(np.array(actions).transpose(1, 0), axis=-1)

        return np.array(actions).transpose(1, 0, 2)

    @torch.no_grad()
    def get_actions(self, obs, available_actions=None, add_random=True):
        """Get actions for rollout.
        
        Args:
            obs: (np.ndarray) input observation, shape is (n_threads, n_agents, dim)
            available_actions: (np.ndarray) denotes which actions are available to agent (if None, all actions available),
                                 shape is (n_threads, n_agents, action_number) or (n_threads, ) of None
            add_random: (bool) whether to add randomness
        Returns:
            actions: (np.ndarray) agent actions, shape is (n_threads, n_agents, dim)
        """
        actions = []
        for agent_id in range(self.num_agents):
            actions.append(
                self._agent_actions(
                    agent_id, obs[:, agent_id], available_actions, add_random
                )
            )
        return np.array(actions).transpose(1, 0, 2)

    @torch.no_grad()
    def get_decision_actions(self, envs, obs, available_actions=None, add_random=True):
        """Get actions in current battery timing, as the on-policy collect does.

        The agents ahead of the battery act on obs, envs.begin_step runs their
        actions for this interval, and the battery, then any later agent, acts on
        the decision observations.

        Args:
            envs: the vector environment of obs, which begins the interval.
            obs, available_actions, add_random: as for get_actions.
        Returns:
            actions: (np.ndarray) agent actions, shape is (n_threads, n_agents, dim)
            decision_obs: (np.ndarray) the observations the agents acted on, obs
                with the battery's column from begin_step
        """
        decision_obs = obs
        actions = []
        for agent_id in range(self.num_agents):
            if agent_id == self.sequential_battery_index:
                if actions:
                    earlier_actions = np.array(actions).transpose(1, 0, 2)
                else:  # the battery acts first: each thread begins with no actions
                    earlier_actions = np.zeros((obs.shape[0], 0, 1), dtype=np.int64)
                decision_obs = self._begin_interval(envs, obs, earlier_actions)
            actions.append(
                self._agent_actions(
                    agent_id, decision_obs[:, agent_id], available_actions, add_random
                )
            )
        return np.array(actions).transpose(1, 0, 2), decision_obs

    def _agent_actions(self, agent_id, agent_obs, available_actions, add_random):
        """One agent's actions, (n_threads, dim), for its observations agent_obs, (n_threads, obs_dim)."""
        if self.args["algo"] == "hasac":
            if (
                len(np.array(available_actions).shape) == 3
            ):  # (n_threads, n_agents, action_number)
                return _t2n(
                    self.actor[agent_id].get_actions(
                        agent_obs,
                        available_actions[:, agent_id],
                        add_random,
                    )
                )
            # (n_threads, ) of None
            return _t2n(
                self.actor[agent_id].get_actions(agent_obs, stochastic=add_random)
            )
        return _t2n(self.actor[agent_id].get_actions(agent_obs, add_random))

    def train(self):
        """Train the model"""
        raise NotImplementedError

    def _fp_joint_actions(self, sp_actions, next_actions):
        """The continuous critics' sampled and target joint actions, one row per critic row.

        Under FP the buffer stacks every agent's view of a sample, agent-major, so the shared
        observations, rewards and terms hold n_agents x batch rows, while ``sp_actions``,
        (n_agents, batch, dim), and each agent's ``next_actions``, (batch, dim), hold one row per
        sample. ContinuousQCritic and TwinContinuousQCritic join the observation and the joint
        action row by row, so each action row is repeated once per view, as
        SoftTwinContinuousQCritic does inside its own train. Under EP both come back unchanged.
        """
        if self.state_type != "FP":
            return sp_actions, next_actions
        views = self.num_agents
        return np.tile(sp_actions, (1, views, 1)), [torch.tile(action, (views, 1)) for action in next_actions]

    def _fp_policy_actions(self, actions_t):
        """A joint action batch, (batch, dim), as the critic's rows: once per view under FP, as it is under EP."""
        if self.state_type != "FP":
            return actions_t
        return torch.tile(actions_t, (self.num_agents, 1))

    def in_actor_warmup(self):
        """True while the update in progress lies in the warm-up's training-loop environment steps.

        That is the first ``actor_warmup_steps`` steps of the training loop; the
        random-action buffer fill before it holds no update and is not counted.
        """
        return 0 < self.train_env_steps <= self.actor_warmup_steps

    def _validate(self, *, warmup):
        """One fixed-month validation that leaves every training random stream as it found it.

        Building and seeding the validation environments reseeds Python's, NumPy's and
        torch's global generators (``SustainDC.seed``), which the training loop draws
        from: action sampling, epsilon tests, agent orders and replay sampling.
        """
        cuda = self.device.type == "cuda"
        state = (
            random.getstate(),
            np.random.get_state(),
            torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if cuda else None,
        )
        try:
            if warmup:
                self._run_warmup_validation()
            else:
                self._run_fixed_month_validation()
        finally:
            random.setstate(state[0])
            np.random.set_state(state[1])
            torch.set_rng_state(state[2])
            if cuda:
                torch.cuda.set_rng_state_all(state[3])

    # ValidationMixin hooks.

    def _validation_actors(self):
        """Every agent's deterministic validation actor, in simulator order, by the shared rule.

        haddpg, hatd3, maddpg and matd3 validate a CPU copy of each agent (``cpu_validation_agent``), so the
        runner's month is computed on the CPU like the gate's and the scorer's even when training runs elsewhere.
        """
        algo = self.args["algo"]
        agents = self.actor
        if algo in CONTINUOUS_ADAPTER_ALGORITHMS:
            agents = [cpu_validation_agent(agent) for agent in agents]
        return [validation_actor(agent, algo=algo) for agent in agents]

    def _write_checkpoint_files(self, directory):
        """Write every network of each family into ``directory``.

        Each agent saves its own: hasac its actor, had3qn its Q-network and its target
        network. The critic saves its networks and their targets, then the value
        normalizer, when there is one. ``actor_agent<i>.pt`` is what ``init_actors``
        loads.
        """
        for agent_id in range(self.num_agents):
            self.actor[agent_id].save(directory, agent_id)
        self.critic.save(directory)
        if self.value_normalizer is not None:
            torch.save(
                self.value_normalizer.state_dict(),
                str(directory) + "/value_normalizer" + ".pt",
            )

    def _total_env_steps(self):
        """The training loop's environment steps, where every algorithm charts validation event k.

        The random-action buffer fill before the loop is left out, so a validation sits at the same x
        as the on-policy runners' (updates x episode_length x n_rollout_threads). The fill's steps
        still count in the legacy evaluation charts and console lines (``cur_step``).
        """
        return self.train_env_steps

    @torch.no_grad()
    def eval(self, step):
        """Evaluate the model"""
        eval_episode_rewards = []
        one_episode_rewards = []
        for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
            one_episode_rewards.append([])
            eval_episode_rewards.append([])
        eval_episode = 0
        # do eval init
        if "sustaindc" in self.args["env"]:
            self.logger.eval_init_off_policy(total_num_steps=step)  # logger callback at the beginning of evaluation
        episode_lens = []
        one_episode_len = np.zeros(
            self.algo_args["eval"]["n_eval_rollout_threads"], dtype=int
        )

        eval_obs, eval_share_obs, eval_available_actions = self.eval_envs.reset()

        while True:
            if self.sequential_battery_index is None:
                eval_actions = self.get_actions(
                    eval_obs, available_actions=eval_available_actions, add_random=False
                )
            else:
                eval_actions, _ = self.get_decision_actions(
                    self.eval_envs,
                    eval_obs,
                    available_actions=eval_available_actions,
                    add_random=False,
                )
            (
                eval_obs,
                eval_share_obs,
                eval_rewards,
                eval_dones,
                eval_infos,
                eval_available_actions,
            ) = self.eval_envs.step(eval_actions)
            for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
                one_episode_rewards[eval_i].append(eval_rewards[eval_i])
                
            # do eval per step    
            if "sustaindc" in self.args["env"]:
                # append the information from each environment into the variables previously created using a for loop (for i in range(n_agents), for j in range(n_environments) -> eval_infos[j][i]... extract information)
                eval_data = (
                    eval_obs,
                    eval_share_obs,
                    eval_rewards,
                    eval_dones,
                    eval_infos,
                    eval_available_actions,
                )
                self.logger.eval_per_step(
                    eval_data
                )  # logger callback at each step of evaluation

            one_episode_len += 1

            eval_dones_env = np.all(eval_dones, axis=1)

            for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
                if eval_dones_env[eval_i]:
                    eval_episode += 1
                    eval_episode_rewards[eval_i].append(
                        np.sum(one_episode_rewards[eval_i], axis=0)
                    )
                    one_episode_rewards[eval_i] = []
                    episode_lens.append(one_episode_len[eval_i].copy())
                    one_episode_len[eval_i] = 0
                    
                    if "sustaindc" in self.args["env"]:
                        self.logger.eval_thread_done(eval_i)

            if eval_episode >= self.algo_args["eval"]["eval_episodes"]:
                # eval_log returns whether the current model should be saved
                eval_episode_rewards = np.concatenate(
                    [rewards for rewards in eval_episode_rewards if rewards]
                )
                if "sustaindc" in self.args["env"]:
                    self.logger.eval_log(eval_episode)
                eval_avg_rew = np.mean(eval_episode_rewards)
                eval_avg_len = np.mean(episode_lens)
                print(
                    f"Eval average episode reward is {eval_avg_rew}, eval average episode length is {eval_avg_len}.\n"
                )
                self.log_file.write(
                    ",".join(map(str, [step, eval_avg_rew, eval_avg_len])) + "\n"
                )
                self.log_file.flush()
                self.writter.add_scalar(
                    "eval_average_episode_rewards", eval_avg_rew, step
                )
                self.writter.add_scalar(
                    "eval_average_episode_length", eval_avg_len, step
                )
                break

    @torch.no_grad()
    def render(self):
        """Render the model"""
        print("start rendering")
        if self.manual_expand_dims:
            # this env needs manual expansion of the num_of_parallel_envs dimension
            for _ in range(self.algo_args["render"]["render_episodes"]):
                eval_obs, _, eval_available_actions = self.envs.reset()
                eval_obs = np.expand_dims(np.array(eval_obs), axis=0)
                eval_available_actions = np.array([eval_available_actions])
                rewards = 0
                while True:
                    eval_actions = self.get_actions(
                        eval_obs,
                        available_actions=eval_available_actions,
                        add_random=False,
                    )
                    (
                        eval_obs,
                        _,
                        eval_rewards,
                        eval_dones,
                        _,
                        eval_available_actions,
                    ) = self.envs.step(eval_actions[0])
                    rewards += eval_rewards[0][0]
                    eval_obs = np.expand_dims(np.array(eval_obs), axis=0)
                    eval_available_actions = np.array([eval_available_actions])
                    if self.manual_render:
                        self.envs.render()
                    if self.manual_delay:
                        time.sleep(0.1)
                    if eval_dones[0]:
                        print(f"total reward of this episode: {rewards}")
                        break
        else:
            # this env does not need manual expansion of the num_of_parallel_envs dimension
            # such as dexhands, which instantiates a parallel env of 64 pair of hands
            for _ in range(self.algo_args["render"]["render_episodes"]):
                eval_obs, _, eval_available_actions = self.envs.reset()
                rewards = 0
                while True:
                    eval_actions = self.get_actions(
                        eval_obs,
                        available_actions=eval_available_actions,
                        add_random=False,
                    )
                    (
                        eval_obs,
                        _,
                        eval_rewards,
                        eval_dones,
                        _,
                        eval_available_actions,
                    ) = self.envs.step(eval_actions)
                    rewards += eval_rewards[0][0][0]
                    if self.manual_render:
                        self.envs.render()
                    if self.manual_delay:
                        time.sleep(0.1)
                    if eval_dones[0][0]:
                        print(f"total reward of this episode: {rewards}")
                        break

    def restore(self):
        """Restore the model"""
        for agent_id in range(self.num_agents):
            self.actor[agent_id].restore(self.algo_args["train"]["model_dir"], agent_id)
        if not self.algo_args["render"]["use_render"]:
            self.critic.restore(self.algo_args["train"]["model_dir"])
            if self.value_normalizer is not None:
                value_normalizer_state_dict = torch.load(
                    str(self.algo_args["train"]["model_dir"])
                    + "/value_normalizer"
                    + ".pt"
                )
                self.value_normalizer.load_state_dict(value_normalizer_state_dict)

    def save(self):
        """Save the model"""
        self._write_checkpoint_files(self.save_dir)

    def close(self):
        """Close environment, writter, and log file exactly once."""
        if self._closed:
            return
        self._closed = True
        # post process
        if self.algo_args["render"]["use_render"]:
            self.envs.close()
        else:
            self.envs.close()
            if self.algo_args["eval"]["use_eval"] and self.eval_envs is not self.envs:
                self.eval_envs.close()
            self.logger.close()
            self.writter.export_scalars_to_json(str(self.log_dir + "/summary.json"))
            self.writter.close()
            self.log_file.close()
