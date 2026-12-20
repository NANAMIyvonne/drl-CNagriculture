"""
DQN agent per paper §3.2a + Table 1.

Design decisions grounded in paper:
- LSTM encodes 60-day window independently per sample (no cross-day hidden state)
- Dueling: Q = V + A - mean(A) — stabilizes when actions have similar value
- Double: online net SELECTS action, target net EVALUATES — reduces overestimation
- Replay 5000: breaks temporal correlation, reuses experience
- Target sync τ=1000: stable TD targets
- γ=0.3: deliberately short-sighted; trend info already in features/LSTM
- Huber loss: robust to reward outliers (financial data is heavy-tailed)
- Gradient clip 1.0: prevents LSTM exploding gradients
- ε-greedy 1.0→0.05 over 20k steps (D6 default, paper unspecified)
"""

import numpy as np
import torch
import torch.nn as nn
from collections import deque
from dataclasses import dataclass, field


@dataclass
class DQNConfig:
    n_features: int = 9
    n_actions: int = 3
    hidden1: int = 64
    hidden2: int = 32
    lr: float = 1e-4
    gamma: float = 0.3
    batch_size: int = 64
    replay_size: int = 5000
    target_sync: int = 1000
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 20000
    grad_clip: float = 1.0
    warmup_steps: int = 1000
    device: str = 'cpu'


class ReplayBuffer:
    """Fixed-size circular buffer storing (s, a, r, s', done) transitions."""

    def __init__(self, capacity: int, window: int = 60, n_features: int = 9):
        self.capacity = capacity
        self.states = np.zeros((capacity, window, n_features), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, window, n_features), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def push(self, state, action, reward, next_state, done):
        self.states[self.pos] = state
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.next_states[self.pos] = next_state
        self.dones[self.pos] = float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: str = 'cpu'):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.tensor(self.states[idx], device=device),
            torch.tensor(self.actions[idx], device=device),
            torch.tensor(self.rewards[idx], device=device),
            torch.tensor(self.next_states[idx], device=device),
            torch.tensor(self.dones[idx], device=device),
        )

    def __len__(self):
        return self.size


class DQNAgent:
    """
    DQN with Double + Dueling + target network + replay.
    One agent shared across all contracts in an asset class.
    """

    def __init__(self, cfg: DQNConfig = None):
        self.cfg = cfg or DQNConfig()
        self.device = torch.device(self.cfg.device)

        from networks import DuelingQNet
        self.online = DuelingQNet(
            self.cfg.n_features, self.cfg.n_actions,
            self.cfg.hidden1, self.cfg.hidden2
        ).to(self.device)
        self.target = DuelingQNet(
            self.cfg.n_features, self.cfg.n_actions,
            self.cfg.hidden1, self.cfg.hidden2
        ).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=self.cfg.lr)
        self.loss_fn = nn.SmoothL1Loss()  # Huber: robust to outliers
        self.replay = ReplayBuffer(self.cfg.replay_size, n_features=self.cfg.n_features)

        self.train_step_count = 0
        self.epsilon = self.cfg.eps_start
        self.losses = []
        self.q_values_log = []

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """ε-greedy action selection. state: (60, n_features)."""
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.cfg.n_actions)

        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q = self.online(s)
            return int(q.argmax(dim=1).item())

    def update_epsilon(self):
        """Linear decay from eps_start to eps_end over decay_steps."""
        frac = min(1.0, self.train_step_count / self.cfg.eps_decay_steps)
        self.epsilon = self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)

    def store(self, state, action, reward, next_state, done):
        self.replay.push(state, action, reward, next_state, done)

    def train_step(self) -> float | None:
        """One gradient step on a random batch. Returns loss or None if warmup."""
        if len(self.replay) < self.cfg.warmup_steps:
            return None

        s, a, r, s_next, done = self.replay.sample(self.cfg.batch_size, self.cfg.device)

        # current Q values for taken actions
        q_all = self.online(s)
        q_taken = q_all.gather(1, a.unsqueeze(1)).squeeze(1)

        # Double DQN: online selects, target evaluates
        with torch.no_grad():
            next_q_online = self.online(s_next)
            best_actions = next_q_online.argmax(dim=1)
            next_q_target = self.target(s_next)
            next_q = next_q_target.gather(1, best_actions.unsqueeze(1)).squeeze(1)
            td_target = r + self.cfg.gamma * next_q * (1.0 - done)

        loss = self.loss_fn(q_taken, td_target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.grad_clip)
        self.optimizer.step()

        self.train_step_count += 1
        self.update_epsilon()

        # target network sync
        if self.train_step_count % self.cfg.target_sync == 0:
            self.target.load_state_dict(self.online.state_dict())

        loss_val = float(loss.item())
        self.losses.append(loss_val)
        return loss_val

    def save(self, path: str):
        torch.save({
            'online': self.online.state_dict(),
            'target': self.target.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'train_step_count': self.train_step_count,
            'epsilon': self.epsilon,
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.online.load_state_dict(ckpt['online'])
        self.target.load_state_dict(ckpt['target'])
        self.optimizer.load_state_dict(ckpt['optimizer'])
        self.train_step_count = ckpt['train_step_count']
        self.epsilon = ckpt['epsilon']
