"""Base runner for on-policy algorithms."""

import os
import csv
import json
import shutil
import time
from pathlib import Path
import numpy as np
import torch
import setproctitle
from harl.common.valuenorm import ValueNorm
from harl.common.buffers.on_policy_actor_buffer import OnPolicyActorBuffer
from harl.common.buffers.on_policy_critic_buffer_ep import OnPolicyCriticBufferEP
from harl.common.buffers.on_policy_critic_buffer_fp import OnPolicyCriticBufferFP
from harl.algorithms.actors import ALGO_REGISTRY
from harl.algorithms.critics.v_critic import VCritic
from harl.utils.trans_tools import _t2n
from harl.utils.envs_tools import (
    make_eval_env,
    make_train_env,
    make_render_env,
    set_seed,
    get_num_agents,
)
from harl.utils.models_tools import init_device
from harl.utils.configs_tools import init_dir, save_config
from harl.utils.pretrained_actors import actor_warmup_updates, build_initial_actor, initial_actor_entries
from harl.envs import LOGGER_REGISTRY
from harl.envs.sustaindc.metrics import build_trace_row, write_trace_csv
from harl.envs.sustaindc.sequential import sequential_battery_index
from harl.envs.sustaindc.fixed_month_validation import (
    ValidationResult,
    eligible as validation_eligible,
    ranking_key as validation_ranking_key,
    select_best as select_validation_best,
    validate_fixed_months,
)


def select_ep_team_rewards(rewards: np.ndarray, *, atol: float = 1e-7) -> np.ndarray:
    """Validate a scalar EP return is identical for every active agent."""
    if rewards.ndim != 3 or rewards.shape[-1] != 1:
        raise ValueError("EP rewards must have shape (threads, agents, 1)")
    if not np.allclose(rewards, rewards[:, :1, :], rtol=0.0, atol=atol):
        raise ValueError(
            "EP requires identical per-agent rewards; use FP for targeted rewards "
            "or configure an explicit scalar reward experiment."
        )
    return rewards[:, 0]


class OnPolicyBaseRunner:
    """Base runner for on-policy algorithms."""

    # A runner sets this True once its train() skips actor updates while
    # in_actor_warmup() holds. train.actor_warmup_updates is refused otherwise.
    supports_actor_warmup = False

    def __init__(self, args, algo_args, env_args):
        """Initialize the OnPolicyBaseRunner class.
        
        Args:
            args: command-line arguments parsed by argparse. Three keys: algo, env, exp_name.
            algo_args: arguments related to algo, loaded from config file and updated with unparsed command-line arguments.
            env_args: arguments related to env, loaded from config file and updated with unparsed command-line arguments.
        """
        self.args = args
        self.algo_args = algo_args
        self.env_args = env_args
        self._closed = False
        # SustainDC battery.observation_timing 'current': the battery actor
        # decides on begin_step's observation of this interval's gross load.
        self.sequential_battery_index = (
            sequential_battery_index(env_args) if args["env"] == "sustaindc" else None
        )

        self.hidden_sizes = algo_args["model"]["hidden_sizes"]
        self.rnn_hidden_size = self.hidden_sizes[-1]
        self.recurrent_n = algo_args["model"]["recurrent_n"]
        self.action_aggregation = algo_args["algo"]["action_aggregation"]
        self.state_type = env_args.get("state_type", "EP")
        self.share_param = algo_args["algo"]["share_param"]
        self.fixed_order = algo_args["algo"]["fixed_order"]
        
        self.current_best_avg_eval_episode_reward = -np.inf
        self.update_chkpoints = False
        
        self.dump_info = algo_args["eval"].get('dump_eval_metrcs', False)
        self.dump_render_info = algo_args["render"].get('dump_render_metrics', False)
        self.eval_event = 0
        self.completed_eval_trace_paths = []
        self.fixed_validation = dict(algo_args["eval"].get("fixed_month_validation", {}))
        self.fixed_validation_enabled = bool(self.fixed_validation.get("enabled", False))
        self.validation_event = 0
        # Position of the update in progress (1-based, 0 outside run()) and the
        # count of warm-up validation reports. Warm-up reports never become
        # candidates, so they keep their own counter.
        self.update_index = 0
        self.warmup_event = 0
        # Refuses a bad warm-up setting before any environment is built.
        self.actor_warmup_updates = actor_warmup_updates(
            algo_args, supported=self.supports_actor_warmup
        )

        set_seed(algo_args["seed"])
        self.device = init_device(algo_args["device"])
        # if not self.algo_args["render"]["use_render"]:  # train, not render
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
        # set the title of the process
        setproctitle.setproctitle(
            str(args["algo"]) + "-" + str(args["env"]) + "-" + str(args["exp_name"])
        )

        # # set the config of env
        # if self.algo_args["render"]["use_render"]:  # make envs for rendering
        #     (
        #         self.envs,
        #         self.manual_render,
        #         self.manual_expand_dims,
        #         self.manual_delay,
        #         self.env_num,
        #     ) = make_render_env(args["env"], algo_args["seed"]["seed"], env_args)
        # else:  # make envs for training and evaluation
        #     self.envs = make_train_env(
        #         args["env"],
        #         algo_args["seed"]["seed"],
        #         algo_args["train"]["n_rollout_threads"],
        #         env_args,
        #     )
        #     self.eval_envs = (
        #         make_eval_env(
        #             args["env"],
        #             algo_args["seed"]["seed"],
        #             algo_args["eval"]["n_eval_rollout_threads"],
        #             env_args,
        #         )
        #         if algo_args["eval"]["use_eval"]
        #         else None
        #     )
                # set the config of env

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
        
        if self.algo_args["render"]["use_render"]:  # make envs for rendering
            (
                self.render_env,
                self.manual_render,
                self.manual_expand_dims,
                self.manual_delay,
                self.env_num,
            ) = make_render_env(args["env"], algo_args["seed"]["seed"], env_args)
            
        self.num_agents = get_num_agents(args["env"], env_args, self.envs)

        print("share_observation_space: ", self.envs.share_observation_space)
        print("observation_space: ", self.envs.observation_space)
        print("action_space: ", self.envs.action_space)

        # train.init_actors starts the listed agents from saved weights
        initial_entries = initial_actor_entries(algo_args, self.num_agents)

        # actor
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
                    agent = build_initial_actor(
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

        # if self.algo_args["render"]["use_render"] is False:  # train, not render
        self.actor_buffer = []
        for agent_id in range(self.num_agents):
            ac_bu = OnPolicyActorBuffer(
                {**algo_args["train"], **algo_args["model"]},
                self.envs.observation_space[agent_id],
                self.envs.action_space[agent_id],
            )
            self.actor_buffer.append(ac_bu)

        share_observation_space = self.envs.share_observation_space[0]
        self.critic = VCritic(
            {**algo_args["model"], **algo_args["algo"]},
            share_observation_space,
            device=self.device,
        )
        if self.state_type == "EP":
            # EP stands for Environment Provided, as phrased by MAPPO paper.
            # In EP, the global states for all agents are the same.
            self.critic_buffer = OnPolicyCriticBufferEP(
                {**algo_args["train"], **algo_args["model"], **algo_args["algo"]},
                share_observation_space,
            )
        elif self.state_type == "FP":
            # FP stands for Feature Pruned, as phrased by MAPPO paper.
            # In FP, the global states for all agents are different, and thus needs the dimension of the number of agents.
            self.critic_buffer = OnPolicyCriticBufferFP(
                {**algo_args["train"], **algo_args["model"], **algo_args["algo"]},
                share_observation_space,
                self.num_agents,
            )
        else:
            raise NotImplementedError

        if self.algo_args["train"]["use_valuenorm"] is True:
            self.value_normalizer = ValueNorm(1, device=self.device)
        else:
            self.value_normalizer = None

        self.logger = LOGGER_REGISTRY[args["env"]](
            args, algo_args, env_args, self.num_agents, self.writter, self.run_dir
        )
        if self.algo_args["train"]["model_dir"] is not None:  # restore model
            self.restore()

    def run(self):
        """Run the training (or rendering) pipeline."""
        # if self.algo_args["render"]["use_render"] is True:
            # self.render()
            # return
        print("Start Training")
        self.warmup()

        episodes = (
            int(self.algo_args["train"]["num_env_steps"])
            // self.algo_args["train"]["episode_length"]
            // self.algo_args["train"]["n_rollout_threads"]
        )

        self.logger.init(episodes)  # logger callback at the beginning of training

        for episode in range(1, episodes + 1):
            if self.algo_args["train"][
                "use_linear_lr_decay"
            ]:  # linear decay of learning rate
                if self.share_param:
                    self.actor[0].lr_decay(episode, episodes)
                else:
                    for agent_id in range(self.num_agents):
                        self.actor[agent_id].lr_decay(episode, episodes)
                self.critic.lr_decay(episode, episodes)

            self.logger.episode_init(
                episode
            )  # logger callback at the beginning of each episode

            self.prep_rollout()  # change to eval mode
            for step in range(self.algo_args["train"]["episode_length"]):
                # Sample actions from actors and values from critics
                (
                    values,
                    actions,
                    action_log_probs,
                    rnn_states,
                    rnn_states_critic,
                ) = self.collect(step)
                # actions: (n_threads, n_agents, action_dim)
                (
                    obs,
                    share_obs,
                    rewards,
                    dones,
                    infos,
                    available_actions,
                ) = self.envs.step(actions)
                # obs: (n_threads, n_agents, obs_dim)
                # share_obs: (n_threads, n_agents, share_obs_dim)
                # rewards: (n_threads, n_agents, 1)
                # dones: (n_threads, n_agents)
                # infos: (n_threads)
                # available_actions: (n_threads, ) of None or (n_threads, n_agents, action_number)
                data = (
                    obs,
                    share_obs,
                    rewards,
                    dones,
                    infos,
                    available_actions,
                    values,
                    actions,
                    action_log_probs,
                    rnn_states,
                    rnn_states_critic,
                )

                self.logger.per_step(data)  # logger callback at each step

                self.insert(data)  # insert data into buffer

            # compute return and update network
            self.compute()
            self.prep_training()  # change to train mode

            self.update_index = episode
            actor_train_infos, critic_train_info = self.train()

            # Facility metrics for every episode. This is deliberately
            # outside the log_interval gate below: episode_log only runs
            # every log_interval episodes, so gating this too would discard
            # the facility metrics of the other episodes.
            if hasattr(self.logger, "episode_metrics_log"):
                self.logger.episode_metrics_log()

            # log information
            if episode % self.algo_args["train"]["log_interval"] == 0:
                if hasattr(self.logger, "flush_interval_metrics"):
                    self.logger.flush_interval_metrics()
                self.logger.episode_log(
                    actor_train_infos,
                    critic_train_info,
                    self.actor_buffer,
                    self.critic_buffer,
                )

            # Evaluation either retains legacy reward-ranked vector behavior or
            # uses explicit fixed-month objective validation when enabled.
            if episode % self.algo_args["train"]["eval_interval"] == 0:
                if self.fixed_validation_enabled:
                    self.prep_rollout()
                    if self.in_actor_warmup():
                        self._run_warmup_validation()
                    else:
                        self._run_fixed_month_validation()
                else:
                    if self.algo_args["eval"]["use_eval"]:
                        self.prep_rollout()
                        self.update_chkpoints = self.eval()
                    if self.update_chkpoints:
                        self.save()
                        self.update_chkpoints = False
                    
            if episode % self.algo_args["train"].get("render_interval",1) == 0 and self.algo_args["render"]["use_render"] is True:
                self.render()

            self.after_update()

    def warmup(self):
        """Warm up the replay buffer."""
        # reset env
        obs, share_obs, available_actions = self.envs.reset()
        # replay buffer
        for agent_id in range(self.num_agents):
            self.actor_buffer[agent_id].obs[0] = np.stack(obs[:, agent_id], axis=0) # obs[:, agent_id].copy()
            if self.actor_buffer[agent_id].available_actions is not None:
                self.actor_buffer[agent_id].available_actions[0] = available_actions[
                    :, agent_id
                ].copy()
        if self.state_type == "EP":
            self.critic_buffer.share_obs[0] = share_obs[:, 0].copy()
        elif self.state_type == "FP":
            self.critic_buffer.share_obs[0] = share_obs.copy()

    @torch.no_grad()
    def collect(self, step):
        """Collect actions and values from actors and critics.
        Args:
            step: step in the episode.
        Returns:
            values, actions, action_log_probs, rnn_states, rnn_states_critic
        """
        # collect actions, action_log_probs, rnn_states from n actors
        action_collector = []
        action_log_prob_collector = []
        rnn_state_collector = []
        battery_index = getattr(self, "sequential_battery_index", None)
        for agent_id in range(self.num_agents):
            if agent_id == battery_index:
                # Store the decision observation so training replays what the
                # battery policy actually conditioned on. With the battery as the
                # only agent no one has acted yet: each thread gets an empty row.
                if action_collector:
                    earlier_actions = np.array(action_collector).transpose(1, 0, 2)
                else:
                    earlier_actions = np.zeros(
                        (self.algo_args["train"]["n_rollout_threads"], 0, 1), dtype=np.int64
                    )
                self.actor_buffer[agent_id].obs[step] = self.envs.begin_step(earlier_actions)
            action, action_log_prob, rnn_state = self.actor[agent_id].get_actions(
                self.actor_buffer[agent_id].obs[step],
                self.actor_buffer[agent_id].rnn_states[step],
                self.actor_buffer[agent_id].masks[step],
                self.actor_buffer[agent_id].available_actions[step]
                if self.actor_buffer[agent_id].available_actions is not None
                else None,
            )
            action_collector.append(_t2n(action))
            action_log_prob_collector.append(_t2n(action_log_prob))
            rnn_state_collector.append(_t2n(rnn_state))
        # (n_agents, n_threads, dim) -> (n_threads, n_agents, dim)
        actions = np.array(action_collector).transpose(1, 0, 2)
        action_log_probs = np.array(action_log_prob_collector).transpose(1, 0, 2)
        rnn_states = np.array(rnn_state_collector).transpose(1, 0, 2, 3)

        # collect values, rnn_states_critic from 1 critic
        if self.state_type == "EP":
            value, rnn_state_critic = self.critic.get_values(
                self.critic_buffer.share_obs[step],
                self.critic_buffer.rnn_states_critic[step],
                self.critic_buffer.masks[step],
            )
            # (n_threads, dim)
            values = _t2n(value)
            rnn_states_critic = _t2n(rnn_state_critic)
        elif self.state_type == "FP":
            value, rnn_state_critic = self.critic.get_values(
                np.concatenate(self.critic_buffer.share_obs[step]),
                np.concatenate(self.critic_buffer.rnn_states_critic[step]),
                np.concatenate(self.critic_buffer.masks[step]),
            )  # concatenate (n_threads, n_agents, dim) into (n_threads * n_agents, dim)
            # split (n_threads * n_agents, dim) into (n_threads, n_agents, dim)
            values = np.array(
                np.split(_t2n(value), self.algo_args["train"]["n_rollout_threads"])
            )
            rnn_states_critic = np.array(
                np.split(
                    _t2n(rnn_state_critic), self.algo_args["train"]["n_rollout_threads"]
                )
            )

        return values, actions, action_log_probs, rnn_states, rnn_states_critic

    def insert(self, data):
        """Insert data into buffer."""
        (
            obs,  # (n_threads, n_agents, obs_dim)
            share_obs,  # (n_threads, n_agents, share_obs_dim)
            rewards,  # (n_threads, n_agents, 1)
            dones,  # (n_threads, n_agents)
            infos,  # type: list, shape: (n_threads, n_agents)
            available_actions,  # (n_threads, ) of None or (n_threads, n_agents, action_number)
            values,  # EP: (n_threads, dim), FP: (n_threads, n_agents, dim)
            actions,  # (n_threads, n_agents, action_dim)
            action_log_probs,  # (n_threads, n_agents, action_dim)
            rnn_states,  # (n_threads, n_agents, dim)
            rnn_states_critic,  # EP: (n_threads, dim), FP: (n_threads, n_agents, dim)
        ) = data

        dones_env = np.all(dones, axis=1)  # if all agents are done, then env is done
        rnn_states[
            dones_env == True
        ] = np.zeros(  # if env is done, then reset rnn_state to all zero
            (
                (dones_env == True).sum(),
                self.num_agents,
                self.recurrent_n,
                self.rnn_hidden_size,
            ),
            dtype=np.float32,
        )

        # If env is done, then reset rnn_state_critic to all zero
        if self.state_type == "EP":
            rnn_states_critic[dones_env == True] = np.zeros(
                ((dones_env == True).sum(), self.recurrent_n, self.rnn_hidden_size),
                dtype=np.float32,
            )
        elif self.state_type == "FP":
            rnn_states_critic[dones_env == True] = np.zeros(
                (
                    (dones_env == True).sum(),
                    self.num_agents,
                    self.recurrent_n,
                    self.rnn_hidden_size,
                ),
                dtype=np.float32,
            )

        # masks use 0 to mask out threads that just finish.
        # this is used for denoting at which point should rnn state be reset
        masks = np.ones(
            (self.algo_args["train"]["n_rollout_threads"], self.num_agents, 1),
            dtype=np.float32,
        )
        masks[dones_env == True] = np.zeros(
            ((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32
        )

        # active_masks use 0 to mask out agents that have died
        active_masks = np.ones(
            (self.algo_args["train"]["n_rollout_threads"], self.num_agents, 1),
            dtype=np.float32,
        )
        active_masks[dones == True] = np.zeros(
            ((dones == True).sum(), 1), dtype=np.float32
        )
        active_masks[dones_env == True] = np.ones(
            ((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32
        )

        # bad_masks use 0 to denote truncation and 1 to denote termination
        if self.state_type == "EP":
            bad_masks = np.array(
                [
                    [0.0]
                    if "bad_transition" in info[0].keys()
                    and info[0]["bad_transition"] == True
                    else [1.0]
                    for info in infos
                ]
            )
        elif self.state_type == "FP":
            bad_masks = np.array(
                [
                    [
                        [0.0]
                        if "bad_transition" in info[agent_id].keys()
                        and info[agent_id]["bad_transition"] == True
                        else [1.0]
                        for agent_id in range(self.num_agents)
                    ]
                    for info in infos
                ]
            )
        for agent_id in range(self.num_agents):
            self.actor_buffer[agent_id].insert(
                np.stack(obs[:, agent_id], axis=0),
                rnn_states[:, agent_id],
                actions[:, agent_id],
                action_log_probs[:, agent_id],
                masks[:, agent_id],
                active_masks[:, agent_id],
                available_actions[:, agent_id]
                if available_actions[0] is not None
                else None,
            )

        if self.state_type == "EP":
            self.critic_buffer.insert(
                share_obs[:, 0],
                rnn_states_critic,
                values,
                select_ep_team_rewards(rewards),
                masks[:, 0],
                bad_masks,
            )
        elif self.state_type == "FP":
            self.critic_buffer.insert(
                share_obs, rnn_states_critic, values, rewards, masks, bad_masks
            )

    @torch.no_grad()
    def compute(self):
        """Compute returns and advantages.
        Compute critic evaluation of the last state,
        and then let buffer compute returns, which will be used during training.
        """
        if self.state_type == "EP":
            next_value, _ = self.critic.get_values(
                self.critic_buffer.share_obs[-1],
                self.critic_buffer.rnn_states_critic[-1],
                self.critic_buffer.masks[-1],
            )
            next_value = _t2n(next_value)
        elif self.state_type == "FP":
            next_value, _ = self.critic.get_values(
                np.concatenate(self.critic_buffer.share_obs[-1]),
                np.concatenate(self.critic_buffer.rnn_states_critic[-1]),
                np.concatenate(self.critic_buffer.masks[-1]),
            )
            next_value = np.array(
                np.split(_t2n(next_value), self.algo_args["train"]["n_rollout_threads"])
            )
        self.critic_buffer.compute_returns(next_value, self.value_normalizer)

    def train(self):
        """Train the model."""
        raise NotImplementedError

    def after_update(self):
        """Do the necessary data operations after an update.
        After an update, copy the data at the last step to the first position of the buffer.
        This will be used for then generating new actions.
        """
        for agent_id in range(self.num_agents):
            self.actor_buffer[agent_id].after_update()
        self.critic_buffer.after_update()

    @torch.no_grad()
    def eval(self):
        """Evaluate the model."""
        self.logger.eval_init()  # logger callback at the beginning of evaluation
        self.eval_event += 1
        eval_episode = 0
        trace_rows = []
        trace_steps = np.zeros(
            self.algo_args["eval"]["n_eval_rollout_threads"], dtype=int
        )
        trace_episode_ids = np.zeros(
            self.algo_args["eval"]["n_eval_rollout_threads"], dtype=int
        )

        update_chkpoints = False
        # Dictionary to store metrics for each agent across all episodes
        metrics = {
            'agent_1': [],
            'agent_2': [],
            'agent_3': []
        }
    
        eval_obs, eval_share_obs, eval_available_actions = self.eval_envs.reset()

        eval_rnn_states = np.zeros(
            (
                self.algo_args["eval"]["n_eval_rollout_threads"],
                self.num_agents,
                self.recurrent_n,
                self.rnn_hidden_size,
            ),
            dtype=np.float32,
        )
        eval_masks = np.ones(
            (self.algo_args["eval"]["n_eval_rollout_threads"], self.num_agents, 1),
            dtype=np.float32,
        )

        battery_index = getattr(self, "sequential_battery_index", None)
        while True:
            eval_actions_collector = []
            for agent_id in range(self.num_agents):
                actor_obs = np.stack(eval_obs[:, agent_id], axis=0)
                if agent_id == battery_index:
                    actor_obs = self.eval_envs.begin_step(
                        np.array(eval_actions_collector).transpose(1, 0, 2)
                    )
                eval_actions, temp_rnn_state = self.actor[agent_id].act(
                    actor_obs,
                    eval_rnn_states[:, agent_id],
                    eval_masks[:, agent_id],
                    eval_available_actions[:, agent_id]
                    if eval_available_actions[0] is not None
                    else None,
                    deterministic=True,
                )
                eval_rnn_states[:, agent_id] = _t2n(temp_rnn_state)
                eval_actions_collector.append(_t2n(eval_actions))

            eval_actions = np.array(eval_actions_collector).transpose(1, 0, 2)

            (
                eval_obs,
                eval_share_obs,
                eval_rewards,
                eval_dones,
                eval_infos,
                eval_available_actions,
            ) = self.eval_envs.step(eval_actions)
            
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
            for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
                terminal = bool(np.all(eval_dones[eval_i]))
                trace_rows.append(build_trace_row(
                    info=eval_infos[eval_i][0],
                    actions=eval_actions[eval_i],
                    run_metadata={
                        "phase": "eval",
                        "eval_event": self.eval_event,
                        "physical_episode_id": int(trace_episode_ids[eval_i]),
                        "env_thread": eval_i,
                        "step_in_episode": int(trace_steps[eval_i]),
                    },
                    terminal=terminal,
                    truncated=terminal,
                ))
                trace_steps[eval_i] += 1

            if self.dump_info:
                for i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
                    for j in range(self.num_agents):
                        # Example extraction and storing of metrics for agent 1
                        if j == 0:  # Assuming agent_1 corresponds to index 0
                            metrics[f'agent_{j+1}'].append({
                                key: eval_infos[i][j].get(key, None) for key in [
                                    'ls_original_workload', 'ls_shifted_workload', 'ls_action', 'ls_norm_load_left',
                                    'ls_unasigned_day_load_left', 'ls_penalty_flag', 'ls_tasks_in_queue',
                                    'ls_tasks_dropped', 'ls_current_hour'
                                ]
                            })
                        elif j == 1:  # Assuming agent_1 corresponds to index 0
                            metrics[f'agent_{j+1}'].append({
                                key: eval_infos[i][j].get(key, None) for key in [
                                    'dc_ITE_total_power_kW', 'dc_HVAC_total_power_kW', 'dc_total_power_kW', 'dc_power_lb_kW', 
                                    'dc_power_ub_kW', 'dc_crac_setpoint_delta', 'dc_crac_setpoint', 'dc_cpu_workload_fraction', 
                                    'dc_int_temperature', 'dc_CW_pump_power_kW', 'dc_CT_pump_power_kW', 'dc_water_usage', 'dc_exterior_ambient_temp',
                                    'outside_temp', 'day', 'hour'
                                ]
                            })
                        elif j == 2:
                            metrics[f'agent_{j+1}'].append({
                                key: eval_infos[i][j].get(key, None) for key in [
                                    'bat_action', 'bat_SOC', 'bat_CO2_footprint', 'bat_avg_CI', 'bat_total_energy_without_battery_KWh',
                                    'bat_total_energy_with_battery_KWh', 'bat_max_bat_cap',
                                    'pv_ac_kwh', 'pv_self_consumed_kwh', 'pv_curtailed_kwh',
                                    'bat_grid_import_kwh', 'bat_dc_load_kwh',
                                    'bat_charge_bus_KWh', 'bat_discharge_bus_KWh',
                                    'bat_charge_cell_KWh', 'bat_discharge_cell_KWh',
                                    'bat_cell_throughput_KWh', 'bat_cumulative_cell_throughput_KWh',
                                    'bat_degradation_cost_c', 'bat_cumulative_degradation_cost_c',
                                    'bat_round_trip_efficiency', 'bat_charge_efficiency',
                                    'bat_discharge_efficiency',
                                    'bat_dcload_min', 'bat_dcload_max',
                                ]
                            })
                        else:
                            print(f'There is an error while saving the evaluation metrics')

            eval_dones_env = np.all(eval_dones, axis=1)

            eval_rnn_states[
                eval_dones_env == True
            ] = np.zeros(  # if env is done, then reset rnn_state to all zero
                (
                    (eval_dones_env == True).sum(),
                    self.num_agents,
                    self.recurrent_n,
                    self.rnn_hidden_size,
                ),
                dtype=np.float32,
            )

            eval_masks = np.ones(
                (self.algo_args["eval"]["n_eval_rollout_threads"], self.num_agents, 1),
                dtype=np.float32,
            )
            eval_masks[eval_dones_env == True] = np.zeros(
                ((eval_dones_env == True).sum(), self.num_agents, 1), dtype=np.float32
            )

            for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
                if eval_dones_env[eval_i]:
                    eval_episode += 1
                    self.logger.eval_thread_done(
                        eval_i
                    )  # logger callback when an episode is done
                    trace_episode_ids[eval_i] += 1
                    trace_steps[eval_i] = 0

            if eval_episode >= self.algo_args["eval"]["eval_episodes"]:
                self.logger.eval_log(
                    eval_episode
                )  # logger callback at the end of evaluation
                if self.logger.avg_eval_episode_reward >= self.current_best_avg_eval_episode_reward:
                    self.current_best_avg_eval_episode_reward = self.logger.avg_eval_episode_reward
                    update_chkpoints = True
                break
            
        # Calculate and print evaluation summary statistics
        # for agent_key, agent_data in metrics.items():
        #     # Assuming metric data is numeric and can be directly converted to numpy arrays
        #     for metric_key in agent_data[0].keys():
        #         metric_values = [data[metric_key] for data in agent_data if data[metric_key] is not None]
        #         mean_metric = np.mean(metric_values)
        #         std_metric = np.std(metric_values)
        #         print(f"{agent_key} {metric_key} - Mean: {mean_metric}, Std: {std_metric}")

        if self.dump_info:
            # Preserve the legacy rounded compatibility export and add a full trace.
            self.dump_metrics_to_csv(metrics, eval_episode)
            trace_path = write_trace_csv(
                trace_rows,
                os.path.join(
                    self.run_dir,
                    "evaluation_data",
                    f"eval_event-{self.eval_event}-trace.csv",
                ),
            )
            self.completed_eval_trace_paths.append(trace_path)
            self.writter.log_artifact(
                f"{os.path.basename(self.run_dir)}-evaluation-{self.eval_event}",
                "sustaindc-evaluation",
                [trace_path, os.path.join(self.run_dir, "config.json"),
                 os.path.join(self.run_dir, "tracking_status.json")],
                aliases=("latest",),
            )
            print("Data saved to evaluation_data.csv.")

        return update_chkpoints


    # def dump_metrics_to_csv(self, metrics, eval_episode):
    #     """Dump collected metrics to a CSV file for each agent."""
    #     base_dir = os.path.join(self.run_dir, 'evaluation_data')
    #     os.makedirs(base_dir, exist_ok=True)
        
    #     for agent_key, data in metrics.items():
    #         filename = os.path.join(base_dir, f"{agent_key}_episode_{eval_episode}.csv")
    #         with open(filename, 'w', newline='') as file:
    #             writer = csv.DictWriter(file, fieldnames=data[0].keys())
    #             writer.writeheader()
    #             writer.writerows(data)
        
    #     print(f"Metrics for all agents have been saved to {base_dir}.")
    
    def dump_metrics_to_csv(self, metrics, eval_episode):
        """Dump collected metrics to a CSV file for all agents in one go."""
        base_dir = os.path.join(self.run_dir, 'evaluation_data')
        os.makedirs(base_dir, exist_ok=True)
        filename = os.path.join(base_dir, f"all_agents_episode_{eval_episode}.csv")
        
        # Assuming each agent's data list is of the same length
        num_steps = len(metrics['agent_1'])
        
        # Prepare combined data for each timestep
        combined_data = []
        for i in range(num_steps):
            combined_row = {}
            for agent_key, data in metrics.items():
                for key, value in data[i].items():
                    combined_row[f"{key}"] = round(float(value), 4)
            combined_data.append(combined_row)

        # Sort the combined data by day and then by hour
        # Assuming the keys for day and hour are 'day' and 'hour' respectively
        sorted_combined_data = sorted(combined_data, key=lambda x: (x['day'], x['hour']))

        # Determine fieldnames from the keys of the first combined row
        if sorted_combined_data:
            fieldnames = sorted_combined_data[0].keys()

            with open(filename, 'w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(sorted_combined_data)
        
        print(f"Metrics for all agents have been saved to {filename}")
    
    @torch.no_grad()
    def render(self):
        """Render the model."""
        print("start rendering")
        # last_render_time = time.time()

        # Initialize the metrics dictionary
        metrics = {
            'agent_1': [],
            'agent_2': [],
            'agent_3': []
        }
        eval_episode =  self.render_env.render_episode

        # this env needs manual expansion of the num_of_parallel_envs dimension
        for _ in range(self.algo_args["render"]["render_episodes"]):
            eval_obs, _, eval_available_actions = self.render_env.reset()
            eval_obs = np.expand_dims(np.array(eval_obs), axis=0)
            eval_available_actions = (
                np.expand_dims(np.array(eval_available_actions), axis=0)
                if eval_available_actions is not None
                else None
            )
            eval_rnn_states = np.zeros(
                (
                    self.env_num,
                    self.num_agents,
                    self.recurrent_n,
                    self.rnn_hidden_size,
                ),
                dtype=np.float32,
            )
            eval_masks = np.ones(
                (self.env_num, self.num_agents, 1), dtype=np.float32
            )
            rewards = 0
            battery_index = getattr(self, "sequential_battery_index", None)
            while True:
                eval_actions_collector = []
                for agent_id in range(self.num_agents):
                    actor_obs = np.stack(eval_obs[:, agent_id], axis=0)
                    if agent_id == battery_index:
                        actor_obs = self.render_env.begin_step(
                            np.array(eval_actions_collector).transpose(1, 0, 2)[0]
                        )[None]
                    eval_actions, temp_rnn_state = self.actor[agent_id].act(
                        actor_obs,
                        eval_rnn_states[:, agent_id],
                        eval_masks[:, agent_id],
                        eval_available_actions[:, agent_id]
                        if eval_available_actions is not None
                        else None,
                        deterministic=True,
                    )
                    eval_rnn_states[:, agent_id] = _t2n(temp_rnn_state)
                    eval_actions_collector.append(_t2n(eval_actions))
                eval_actions = np.array(eval_actions_collector).transpose(1, 0, 2)
                (
                    eval_obs,
                    _,
                    eval_rewards,
                    eval_dones,
                    eval_infos,
                    eval_available_actions,
                ) = self.render_env.step(eval_actions[0])
                rewards += eval_rewards[0][0]
                eval_obs = np.expand_dims(np.array(eval_obs), axis=0)
                eval_available_actions = (
                    np.expand_dims(np.array(eval_available_actions), axis=0)
                    if eval_available_actions is not None
                    else None
                )

                if self.dump_render_info:
                # Collect metrics from eval_infos
                    for j in range(self.num_agents):
                        if j == 0:  # Agent 1
                            metrics[f'agent_{j+1}'].append({
                                key: eval_infos[j].get(key, None) for key in [
                                    'ls_original_workload', 'ls_shifted_workload', 'ls_action', 'ls_norm_load_left',
                                    'ls_unasigned_day_load_left', 'ls_penalty_flag', 'ls_tasks_in_queue',
                                    'ls_tasks_dropped', 'ls_current_hour'
                                ]
                            })
                        elif j == 1:  # Agent 2
                            metrics[f'agent_{j+1}'].append({
                                key: eval_infos[j].get(key, None) for key in [
                                    'dc_ITE_total_power_kW', 'dc_HVAC_total_power_kW', 'dc_total_power_kW', 'dc_power_lb_kW', 
                                    'dc_power_ub_kW', 'dc_crac_setpoint_delta', 'dc_crac_setpoint', 'dc_cpu_workload_fraction', 
                                    'dc_int_temperature', 'dc_CW_pump_power_kW', 'dc_CT_pump_power_kW', 'dc_water_usage', 'dc_exterior_ambient_temp',
                                    'outside_temp', 'day', 'hour'
                                ]
                            })
                        elif j == 2:  # Agent 3
                            metrics[f'agent_{j+1}'].append({
                                key: eval_infos[j].get(key, None) for key in [
                                    'bat_action', 'bat_SOC', 'bat_CO2_footprint', 'bat_avg_CI', 'bat_total_energy_without_battery_KWh',
                                    'bat_total_energy_with_battery_KWh', 'bat_max_bat_cap',
                                    'pv_ac_kwh', 'pv_self_consumed_kwh', 'pv_curtailed_kwh',
                                    'bat_grid_import_kwh', 'bat_dc_load_kwh',
                                    'bat_charge_bus_KWh', 'bat_discharge_bus_KWh',
                                    'bat_charge_cell_KWh', 'bat_discharge_cell_KWh',
                                    'bat_cell_throughput_KWh', 'bat_cumulative_cell_throughput_KWh',
                                    'bat_degradation_cost_c', 'bat_cumulative_degradation_cost_c',
                                    'bat_round_trip_efficiency', 'bat_charge_efficiency',
                                    'bat_discharge_efficiency',
                                    'bat_dcload_min', 'bat_dcload_max',
                                ]
                            })
                        else:
                            print(f'There is an error while saving the evaluation metrics')

                if eval_dones[0]:
                    print(f"total reward of this episode: {rewards}")
                    break


        # After rendering, save the collected metrics
        if self.dump_render_info:
            if metrics['agent_1']:  # Check if metrics were collected
                self.dump_metrics_render_to_csv(metrics, eval_episode)
                print("Data saved to render_data.csv.")

    def dump_metrics_render_to_csv(self, metrics, eval_episode):
        """Dump collected metrics to a CSV file for all agents in one go."""
        # Get the current date and time
        current_datetime = self.render_env.experiment_datetime
        
        # Construct the base directory path
        base_dir = os.path.join('./results/', 'evaluation_render', current_datetime, f'episode_{eval_episode}')
        os.makedirs(base_dir, exist_ok=True)
        
        # Define the filename
        filename = os.path.join(base_dir, f"all_agents_episode_{eval_episode}.csv")
        
        # Assuming each agent's data list is of the same length
        num_steps = len(metrics['agent_1'])
        
        # Prepare combined data for each timestep
        combined_data = []
        for i in range(num_steps):
            combined_row = {}
            for agent_key, data in metrics.items():
                agent_prefix = f"{agent_key}_"
                if i < len(data):
                    for key, value in data[i].items():
                        combined_key = f"{key}"
                        combined_row[combined_key] = round(float(value), 4) if value is not None else None
                else:
                    # Handle missing data for this timestep
                    pass  # Or set default values if necessary
            combined_data.append(combined_row)
        
        # Determine fieldnames from the keys of the combined data
        fieldnames = set()
        for row in combined_data:
            fieldnames.update(row.keys())
        fieldnames = sorted(fieldnames)
        
        # Write to the CSV file
        with open(filename, 'w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(combined_data)
        
        print(f"Metrics for all agents have been saved to {filename}")

    def prep_rollout(self):
        """Prepare for rollout."""
        for agent_id in range(self.num_agents):
            self.actor[agent_id].prep_rollout()
        self.critic.prep_rollout()

    def prep_training(self):
        """Prepare for training."""
        for agent_id in range(self.num_agents):
            self.actor[agent_id].prep_training()
        self.critic.prep_training()

    def in_actor_warmup(self):
        """True while the update in progress is a critic-only warm-up update."""
        return 0 < self.update_index <= self.actor_warmup_updates

    def _run_warmup_validation(self):
        """Report the unchanged starting policies during warm-up, as a record only.

        A warm-up report is never a candidate: it saves no checkpoint, joins no
        manifest and exports no winner, and it does not advance the candidate
        event counter.
        """
        self.warmup_event += 1
        warmup_dir = Path(self.save_dir) / "warmup"
        report = validate_fixed_months(
            env_args=self.env_args,
            actors=self.actor,
            recurrent_n=self.recurrent_n,
            rnn_hidden_size=self.rnn_hidden_size,
            seed=int(self.fixed_validation.get("seed", self.algo_args["seed"]["seed"])),
            event=self.warmup_event,
            output_dir=warmup_dir / "traces",
        )
        event_dir = warmup_dir / f"event-{report.event}"
        event_dir.mkdir(parents=True, exist_ok=False)
        report_json = report.to_json()
        report_json["eligible"] = validation_eligible(report, self.fixed_validation)
        (event_dir / "validation.json").write_text(json.dumps(report_json, indent=2, allow_nan=False))

    def _run_fixed_month_validation(self):
        """Validate and retain objective-ranked complete-month candidates."""
        self.validation_event += 1
        self._save_last_snapshot()
        validation_dir = Path(self.save_dir) / "candidates"
        report = validate_fixed_months(
            env_args=self.env_args,
            actors=self.actor,
            recurrent_n=self.recurrent_n,
            rnn_hidden_size=self.rnn_hidden_size,
            seed=int(self.fixed_validation.get("seed", self.algo_args["seed"]["seed"])),
            event=self.validation_event,
            output_dir=validation_dir / "traces",
        )
        event_dir = validation_dir / f"event-{report.event}"
        event_dir.mkdir(parents=True, exist_ok=False)
        report_json = report.to_json()
        report_json["eligible"] = validation_eligible(report, self.fixed_validation)
        (event_dir / "validation.json").write_text(json.dumps(report_json, indent=2, allow_nan=False))
        if report_json["eligible"]:
            self._save_checkpoint_directory(event_dir)
        candidates = self._load_validation_candidates(validation_dir)
        candidates.append(report_json)
        retained = self._retain_validation_candidates(validation_dir, candidates)
        winner = select_validation_best(
            [ValidationResult(event=item["event"], cases=tuple(item["cases"]), aggregate=item["aggregate"])
             for item in retained], self.fixed_validation,
        )
        if winner is not None:
            self._export_validation_winner(validation_dir / f"event-{winner.event}")

    def _load_validation_candidates(self, validation_dir):
        manifest = validation_dir / "manifest.json"
        if not manifest.is_file():
            return []
        return list(json.loads(manifest.read_text())["candidates"])

    def _retain_validation_candidates(self, validation_dir, candidates):
        results = [ValidationResult(event=item["event"], cases=tuple(item["cases"]), aggregate=item["aggregate"])
                   for item in candidates]
        ranked = sorted(
            (result for result in results if validation_eligible(result, self.fixed_validation)),
            key=validation_ranking_key,
        )
        retain_top_k = int(self.fixed_validation.get("retain_top_k", 5))
        if retain_top_k <= 0:
            raise ValueError("fixed_month_validation.retain_top_k must be positive")
        retained_events = {result.event for result in ranked[:retain_top_k]}
        # Every validation report remains auditable; the retention limit applies
        # only to eligible tensor snapshots, never to ineligible evidence.
        retained = [
            item for item in candidates
            if not item["eligible"] or item["event"] in retained_events
        ]
        preserved_events = {item["event"] for item in retained}
        for candidate in validation_dir.glob("event-*"):
            if candidate.is_dir() and int(candidate.name.removeprefix("event-")) not in preserved_events:
                shutil.rmtree(candidate)
        manifest = {
            "ranking": "eligible candidates: restoration-adjusted bill (aggregate tariff total "
                       "plus battery refill energy cost), then maximum monthly grid peak, then earlier event",
            "candidates": retained,
        }
        (validation_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
        return retained

    def _save_last_snapshot(self):
        """Keep the weights under validation, whatever the validation outcome.

        Written before validation runs, so an ineligible result or a validator
        failure never leaves the run without saved weights. This is not a
        selected model; selected weights are exported to the parent directory.
        """
        last_dir = Path(self.save_dir) / "last"
        partial_dir = Path(self.save_dir) / "last.partial"
        if partial_dir.exists():
            shutil.rmtree(partial_dir)
        partial_dir.mkdir(parents=True)
        self._save_checkpoint_directory(partial_dir)
        (partial_dir / "last.json").write_text(json.dumps({
            "validation_event": self.validation_event,
            "note": "weights evaluated at this validation event, saved before "
                    "validation and kept regardless of eligibility; not a selected model",
        }, indent=2))
        if last_dir.exists():
            shutil.rmtree(last_dir)
        partial_dir.rename(last_dir)

    def _save_checkpoint_directory(self, directory):
        for agent_id in range(self.num_agents):
            torch.save(self.actor[agent_id].actor.state_dict(), directory / f"actor_agent{agent_id}.pt")
        torch.save(self.critic.critic.state_dict(), directory / "critic_agent.pt")
        if self.value_normalizer is not None:
            torch.save(self.value_normalizer.state_dict(), directory / "value_normalizer.pt")

    def _export_validation_winner(self, winner_dir):
        for checkpoint in winner_dir.glob("*.pt"):
            shutil.copy2(checkpoint, Path(self.save_dir) / checkpoint.name)

    def save(self):
        """Save model parameters."""
        for agent_id in range(self.num_agents):
            policy_actor = self.actor[agent_id].actor
            torch.save(
                policy_actor.state_dict(),
                str(self.save_dir) + "/actor_agent" + str(agent_id) + ".pt",
            )
        policy_critic = self.critic.critic
        torch.save(
            policy_critic.state_dict(), str(self.save_dir) + "/critic_agent" + ".pt"
        )
        if self.value_normalizer is not None:
            torch.save(
                self.value_normalizer.state_dict(),
                str(self.save_dir) + "/value_normalizer" + ".pt",
            )
        self.logger.save_weights_log()
        artifact_paths = [
            os.path.join(self.run_dir, "config.json"),
            os.path.join(self.run_dir, "tracking_status.json"),
            os.path.join(self.log_dir, "summary.json"),
            *self.completed_eval_trace_paths,
        ]
        artifact_paths.extend(
            os.path.join(self.save_dir, filename)
            for filename in os.listdir(self.save_dir)
            if filename.endswith(".pt")
        )
        aliases = ["latest"]
        if self.update_chkpoints:
            aliases.append("best")
        self.writter.log_artifact(
            f"{os.path.basename(self.run_dir)}-checkpoint",
            "sustaindc-checkpoint",
            artifact_paths,
            aliases=aliases,
        )

    def _load_checkpoint(self, filename):
        """Load a local checkpoint onto the runner's selected device."""
        path = os.path.join(self.algo_args["train"]["model_dir"], filename)
        return torch.load(path, map_location=self.device, weights_only=True)

    def _restore_value_normalizer(self):
        state = self._load_checkpoint("value_normalizer.pt")
        expected = set(self.value_normalizer.state_dict())
        if set(state) != expected:
            missing = sorted(expected - set(state))
            extra = sorted(set(state) - expected)
            raise ValueError(
                f"ValueNorm checkpoint is incomplete or incompatible: "
                f"missing={missing}, unexpected={extra}. "
                "A fresh normalizer is not a faithful checkpoint resume."
            )
        self.value_normalizer.load_state_dict(state)

    def restore(self):
        """Restore model parameters."""
        for agent_id in range(self.num_agents):
            state = self._load_checkpoint(f"actor_agent{agent_id}.pt")
            self.actor[agent_id].actor.load_state_dict(state)
        if not self.algo_args["render"]["use_render"]:
            state = self._load_checkpoint("critic_agent.pt")
            self.critic.critic.load_state_dict(state)
            if self.value_normalizer is not None:
                self._restore_value_normalizer()

    def close(self):
        """Close environment, writter, and logger exactly once."""
        if self._closed:
            return
        self._closed = True
        if self.algo_args["render"]["use_render"]:
            self.envs.close()
        else:
            self.envs.close()
            if self.algo_args["eval"]["use_eval"] and self.eval_envs is not self.envs:
                self.eval_envs.close()
            if hasattr(self.logger, "flush_interval_metrics"):
                self.logger.flush_interval_metrics()
            self.writter.export_scalars_to_json(str(self.log_dir + "/summary.json"))
            self.writter.close()
            self.logger.close()
