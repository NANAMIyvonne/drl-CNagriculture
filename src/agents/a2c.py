"""
A2C (Advantage Actor-Critic) agent per paper §3.2c + Table 1.

Key design:
- Continuous action [-1, 1] via Gaussian policy (Tanh-bounded mean)
- One-step TD advantage: δ = R_t + γV(s_{t+1}) - V(s_t)
- Actor update: ∇log π(a|s) · δ
- Critic update: MSE(V(s), R_t + γV(s_{t+1}))
- critic lr=1e-3 (10× actor lr=1e-4): critic tracks value fast, actor moves slow
- batch_size=128: synchronous parallel envs (multiple contracts)
- γ=0.3
- Entropy bonus for exploration (small, prevents premature collapse)
"""

import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass
from torch.distributions import Normal, TransformedDistribution
from torch.distributions.transforms import TanhTransform


@dataclass
class A2CConfig:
    n_features: int = 9
    hidden1: int = 64
    hidden2: int = 32
    actor_lr: float = 1e-4
    critic_lr: float = 1e-3
    gamma: float = 0.3
    batch_size: int = 128
    entropy_coef: float = 0.001
    grad_clip: float = 1.0
    device: str = 'cpu'


class A2CAgent:
    """
    Synchronous A2C with Gaussian continuous policy.
    Collects batch_size transitions from parallel envs (contracts), then updates.
    """

    def __init__(self, cfg: A2CConfig = None):
        self.cfg = cfg or A2CConfig()
        self.device = torch.device(self.cfg.device)

        from networks import GaussianActorCritic
        self.net = GaussianActorCritic(
            self.cfg.n_features, self.cfg.hidden1, self.cfg.hidden2
        ).to(self.device)

        self.actor_params = list(self.net.encoder.parameters()) + \
                            list(self.net.actor_mean.parameters()) + \
                            [self.net.actor_log_std]
        self.critic_params = list(self.net.critic.parameters())

        self.actor_opt = torch.optim.Adam(self.actor_params, lr=self.cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic_params, lr=self.cfg.critic_lr)

        self.train_step_count = 0
        self.losses = []

    def select_action(self, state: np.ndarray, training: bool = True) -> float:
        """
        Sample continuous action from Gaussian. state: (60, n_features).
        Returns action in [-1, 1].
        """
        s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        mean, std, value = self.net(s)

        if training:
            base = Normal(mean, std)
            dist = TransformedDistribution(base, TanhTransform(cache_size=1))
            action = dist.sample()
            log_prob = dist.log_prob(action)
            # tanh-squashed entropy has no closed form; use base Gaussian entropy
            entropy = base.entropy()
        else:
            action = torch.tanh(mean)
            log_prob = torch.zeros_like(mean)
            entropy = torch.zeros_like(mean)

        return float(action.item()), {
            'log_prob': log_prob,
            'value': value,
            'entropy': entropy,
        }

    def update(self, states: np.ndarray, actions: np.ndarray,
               rewards: np.ndarray, next_states: np.ndarray,
               dones: np.ndarray) -> dict:
        """
        One A2C update on a batch of transitions.
        states: (batch, 60, n_features)
        """
        s = torch.tensor(states, dtype=torch.float32, device=self.device)
        a = torch.tensor(actions, dtype=torch.float32, device=self.device)
        r = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        s_next = torch.tensor(next_states, dtype=torch.float32, device=self.device)
        d = torch.tensor(dones, dtype=torch.float32, device=self.device)

        mean, std, value = self.net(s)
        _, _, next_value = self.net(s_next)

        # one-step TD target
        td_target = r + self.cfg.gamma * next_value.detach() * (1.0 - d)
        advantage = td_target - value

        # actor loss: -log_prob * advantage - entropy_bonus
        base = Normal(mean, std)
        dist = TransformedDistribution(base, TanhTransform(cache_size=1))
        # stored actions are tanh samples in (-1,1); clamp for atanh numerical safety
        a_safe = torch.clamp(a, -1.0 + 1e-6, 1.0 - 1e-6)
        log_prob = dist.log_prob(a_safe)
        entropy = base.entropy()
        actor_loss = -(log_prob * advantage.detach()).mean() - \
                     self.cfg.entropy_coef * entropy.mean()

        # critic loss: MSE on TD error
        critic_loss = nn.functional.mse_loss(value, td_target)

        # single backward through shared encoder, then step both optimizers
        total_loss = actor_loss + critic_loss
        self.actor_opt.zero_grad()
        self.critic_opt.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.actor_params, self.cfg.grad_clip)
        nn.utils.clip_grad_norm_(self.critic_params, self.cfg.grad_clip)
        self.actor_opt.step()
        self.critic_opt.step()

        self.train_step_count += 1
        info = {
            'actor_loss': float(actor_loss.item()),
            'critic_loss': float(critic_loss.item()),
            'mean_advantage': float(advantage.mean().item()),
            'mean_std': float(std.mean().item()),
        }
        self.losses.append(info)
        return info

    def save(self, path: str):
        torch.save({
            'net': self.net.state_dict(),
            'actor_opt': self.actor_opt.state_dict(),
            'critic_opt': self.critic_opt.state_dict(),
            'train_step_count': self.train_step_count,
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.net.load_state_dict(ckpt['net'])
        self.actor_opt.load_state_dict(ckpt['actor_opt'])
        self.critic_opt.load_state_dict(ckpt['critic_opt'])
        self.train_step_count = ckpt['train_step_count']
