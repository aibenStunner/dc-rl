"""Runner for off-policy MA algorithms: maddpg and matd3.

As the HA runner does for hasac, haddpg and hatd3 (Tasks 20, 21 and 23), the pipeline's port
lives in the base runner: current battery timing, fixed-month validation with ``ThreeBinActor``,
warm start from ``train.init_actors``. Here are the two parts that sit in ``train``:

- D7 warm-up: while ``in_actor_warmup()`` holds, the critic and its target train and the actors
  and their target policies stay, bit for bit.
- FP: the joint actions are repeated once per critic view (``_fp_joint_actions``,
  ``_fp_policy_actions``), so the continuous critic joins each view with its sample's actions.
"""
import copy
import torch
from harl.runners.off_policy_base_runner import OffPolicyBaseRunner


class OffPolicyMARunner(OffPolicyBaseRunner):
    """Runner for off-policy MA algorithms."""

    def train(self):
        """Train the model"""
        self.total_it += 1
        data = self.buffer.sample()
        (
            sp_share_obs,  # EP: (batch_size, dim), FP: (n_agents * batch_size, dim)
            sp_obs,  # (n_agents, batch_size, dim)
            sp_actions,  # (n_agents, batch_size, dim)
            sp_available_actions,  # (n_agents, batch_size, dim)
            sp_reward,  # EP: (batch_size, 1), FP: (n_agents * batch_size, 1)
            sp_done,  # EP: (batch_size, 1), FP: (n_agents * batch_size, 1)
            sp_valid_transition,  # (n_agents, batch_size, 1)
            sp_term,  # EP: (batch_size, 1), FP: (n_agents * batch_size, 1)
            sp_next_share_obs,  # EP: (batch_size, dim), FP: (n_agents * batch_size, dim)
            sp_next_obs,  # (n_agents, batch_size, dim)
            sp_next_available_actions,  # (n_agents, batch_size, dim)
            sp_gamma,  # EP: (batch_size, 1), FP: (n_agents * batch_size, 1)
        ) = data
        # train critic
        self.critic.turn_on_grad()
        next_actions = []
        for agent_id in range(self.num_agents):
            next_actions.append(
                self.actor[agent_id].get_target_actions(sp_next_obs[agent_id])
            )
        critic_actions, next_actions = self._fp_joint_actions(sp_actions, next_actions)
        self.critic.train(
            sp_share_obs,
            critic_actions,
            sp_reward,
            sp_done,
            sp_term,
            sp_next_share_obs,
            next_actions,
            sp_gamma,
        )
        self.critic.turn_off_grad()
        if self.total_it % self.policy_freq == 0:
            if self.in_actor_warmup():
                # D7 warm-up: only the critic and its target train; the actors and
                # their target policies stay.
                pass
            else:
                # train actors
                # actions shape: (n_agents, batch_size, dim)
                for agent_id in range(self.num_agents):
                    actions = copy.deepcopy(torch.tensor(sp_actions)).to(self.device)
                    self.actor[agent_id].turn_on_grad()
                    # train this agent
                    actions[agent_id] = self.actor[agent_id].get_actions(
                        sp_obs[agent_id], False
                    )
                    actions_list = [a for a in actions]
                    actions_t = self._fp_policy_actions(torch.cat(actions_list, dim=-1))
                    value_pred = self.critic.get_values(sp_share_obs, actions_t)
                    actor_loss = -torch.mean(value_pred)
                    self.actor[agent_id].actor_optimizer.zero_grad()
                    actor_loss.backward()
                    self.actor[agent_id].actor_optimizer.step()
                    self.actor[agent_id].turn_off_grad()
                # soft update
                for agent_id in range(self.num_agents):
                    self.actor[agent_id].soft_update()
            self.critic.soft_update()
