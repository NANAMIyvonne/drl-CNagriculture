"""Neural networks: LSTM encoder + Dueling Q / Softmax / Gaussian+V heads."""

import torch
import torch.nn as nn
import numpy as np


class LSTMEncoder(nn.Module):
    """
    Two-layer LSTM (64→32) per paper §4.3.
    Input: (batch, 60, n_features) — each day's state is a 60-step feature window.
    Output: (batch, 32) — last time step of second LSTM.

    The LSTM encodes the 60-day window independently per sample.
    No hidden state carries across trading days (the window IS the memory).
    """

    def __init__(self, n_features: int = 9, hidden1: int = 64, hidden2: int = 32):
        super().__init__()
        self.lstm1 = nn.LSTM(n_features, hidden1, batch_first=True)
        self.lstm2 = nn.LSTM(hidden1, hidden2, batch_first=True)
        self.act = nn.LeakyReLU(negative_slope=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len=60, n_features)
        out1, _ = self.lstm1(x)
        out1 = self.act(out1)
        out2, _ = self.lstm2(out1)
        h = out2[:, -1, :]  # last time step: (batch, 32)
        return self.act(h)


class DuelingQNet(nn.Module):
    """
    Dueling DQN head (paper §3.2a):
      Q(s,a) = V(s) + A(s,a) - mean_a A(s,a)

    Separates "how good is this state" from "how much better is each action".
    Stabilizes learning when many actions have similar value (e.g. hold vs hold).
    """

    def __init__(self, n_features: int = 9, n_actions: int = 3,
                 hidden1: int = 64, hidden2: int = 32):
        super().__init__()
        self.encoder = LSTMEncoder(n_features, hidden1, hidden2)
        self.n_actions = n_actions

        self.value_stream = nn.Sequential(
            nn.Linear(hidden2, 16),
            nn.LeakyReLU(0.01),
            nn.Linear(16, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden2, 16),
            nn.LeakyReLU(0.01),
            nn.Linear(16, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        v = self.value_stream(h)          # (batch, 1)
        a = self.advantage_stream(h)      # (batch, n_actions)
        q = v + a - a.mean(dim=1, keepdim=True)
        return q


class SoftmaxPolicyNet(nn.Module):
    """PG head: LSTM → softmax over 3 actions (paper §3.2b)."""

    def __init__(self, n_features: int = 9, n_actions: int = 3,
                 hidden1: int = 64, hidden2: int = 32):
        super().__init__()
        self.encoder = LSTMEncoder(n_features, hidden1, hidden2)
        self.head = nn.Sequential(
            nn.Linear(hidden2, 16),
            nn.LeakyReLU(0.01),
            nn.Linear(16, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        logits = self.head(h)
        return torch.softmax(logits, dim=-1)


class GaussianActorCritic(nn.Module):
    """A2C: shared LSTM encoder, Gaussian actor + scalar critic (paper §3.2c)."""

    def __init__(self, n_features: int = 9, hidden1: int = 64, hidden2: int = 32):
        super().__init__()
        self.encoder = LSTMEncoder(n_features, hidden1, hidden2)
        # raw (pre-tanh) mean; squashing is done by TanhTransformedDistribution
        # in the agent so the action density includes the tanh Jacobian.
        self.actor_mean = nn.Sequential(
            nn.Linear(hidden2, 16),
            nn.LeakyReLU(0.01),
            nn.Linear(16, 1),
        )
        self.actor_log_std = nn.Parameter(torch.zeros(1) - 0.5)
        self.critic = nn.Sequential(
            nn.Linear(hidden2, 16),
            nn.LeakyReLU(0.01),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor):
        h = self.encoder(x)
        mean = self.actor_mean(h).squeeze(-1)
        std = self.actor_log_std.exp().expand_as(mean)
        value = self.critic(h).squeeze(-1)
        return mean, std, value
