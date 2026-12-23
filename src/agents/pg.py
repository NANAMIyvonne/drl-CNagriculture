"""
Policy Gradient (REINFORCE) agent per paper §3.2b + Table 1.

Key design:
- Softmax policy over 3 discrete actions {-1, 0, +1}
- Monte Carlo return: G_t = sum_{k=0}^{T-t} γ^k R_{t+k} (episode-end update)
- No baseline (paper uses raw REINFORCE, high variance acknowledged)
- γ=0.3: short-sighted, same as DQN
- lr=1e-4, Adam
- One episode = one contract's training-period traversal
- Update at episode end using full trajectory
"""

import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass


@dataclass
class PGConfig:
    n_features: int = 9
    n_actions: int = 3
    hidden1: int = 64
    hidden2: int = 32
    lr: float = 1e-4
    gamma: float = 0.3
    grad_clip: float = 1.0
    device: str = 'cpu'


class PGAgent:
    """REINFORCE with softmax policy, episode-end MC update."""

    def __init__(self, cfg: PGConfig = None):
        self.cfg = cfg or PGConfig()
        self.device = torch.device(self.cfg.device)

        from networks import SoftmaxPolicyNet
        self.policy = SoftmaxPolicyNet(
            self.cfg.n_features, self.cfg.n_actions,
            self.cfg.hidden1, self.cfg.hidden2
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.cfg.lr)

        # trajectory buffer (reset each episode)
        self.log_probs = []
        self.rewards = []
        self.episode_count = 0
        self.losses = []

    def select_action(self, state: np.ndarray) -> int:
        """Sample action from softmax policy. state: (60, n_features)."""
        s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        probs = self.policy(s)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        self.log_probs.append(dist.log_prob(action))
        return int(action.item())

    def store_reward(self, reward: float):
        self.rewards.append(reward)

    def finish_episode(self) -> float:
        """
        Compute MC returns and update policy.
        G_t = R_t + γR_{t+1} + γ²R_{t+2} + ...
        Loss = -sum_t log_prob(a_t) * G_t
        """
        if len(self.rewards) == 0:
            return 0.0

        # compute discounted returns (backward pass)
        returns = []
        G = 0.0
        for r in reversed(self.rewards):
            G = r + self.cfg.gamma * G
            returns.insert(0, G)

        returns = torch.tensor(returns, dtype=torch.float32, device=self.device)
        # normalize returns for stability (reduces variance without changing gradient direction)
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        # squeeze batch dim: select_action uses unsqueeze(0), so each log_prob is [1];
        # stack gives [T,1], which would broadcast against returns [T] into [T,T].
        log_probs = torch.stack(self.log_probs).squeeze(-1)
        loss = -(log_probs * returns).sum()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.grad_clip)
        self.optimizer.step()

        loss_val = float(loss.item())
        self.losses.append(loss_val)
        self.episode_count += 1

        # reset trajectory
        self.log_probs = []
        self.rewards = []
        return loss_val

    def save(self, path: str):
        torch.save({
            'policy': self.policy.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'episode_count': self.episode_count,
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.policy.load_state_dict(ckpt['policy'])
        self.optimizer.load_state_dict(ckpt['optimizer'])
        self.episode_count = ckpt['episode_count']
