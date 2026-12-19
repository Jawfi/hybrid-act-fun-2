"""Hybrid activation phi(x) = sigmoid(x) * (1 + alpha * eps * W_N(x)) and the recursive baseline."""

import math

import torch
import torch.nn as nn


class HybridActivation(nn.Module):
    def __init__(
        self,
        alpha=0.25,
        epsilon=0.1,
        a=0.5,
        b=2.0,
        N=4,
        learnable=False,
        single_frequency=False,
    ):
        super().__init__()

        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must belong to [0, 1].")
        if not 0.0 < epsilon < 1.0:
            raise ValueError("epsilon must belong to (0, 1).")
        if not 0.0 < a < 1.0:
            raise ValueError("a must belong to (0, 1).")
        if b < 2.0:
            raise ValueError("b must be at least 2.")
        if isinstance(N, bool) or not isinstance(N, int) or N < 1:
            raise ValueError("N must be a positive integer.")
        if learnable and not 0.0 < alpha < 1.0:
            raise ValueError("Learnable mixing requires initial alpha in (0, 1).")

        self.a = float(a)
        self.b = float(b)
        self.N = N
        self.learnable = bool(learnable)
        self.single_frequency = bool(single_frequency)

        self.register_buffer(
            "epsilon_value",
            torch.tensor(float(epsilon), dtype=torch.float64),
        )

        if self.learnable:
            self.beta = nn.Parameter(
                torch.tensor(math.log(alpha / (1.0 - alpha)), dtype=torch.float64)
            )
        else:
            self.register_buffer(
                "fixed_alpha",
                torch.tensor(float(alpha), dtype=torch.float64),
            )

        component_count = 1 if self.single_frequency else N + 1
        n = torch.arange(component_count, dtype=torch.float64)
        weights = self.a ** n

        self.register_buffer("coefficients", weights / weights.sum())
        self.register_buffer("frequencies", math.pi * (self.b ** n))

    @property
    def alpha(self):
        if self.learnable:
            return torch.sigmoid(self.beta)
        return self.fixed_alpha

    def perturbation(self, x):
        terms = torch.cos(x.unsqueeze(-1) * self.frequencies)
        return (terms * self.coefficients).sum(dim=-1)

    def perturbation_derivative(self, x):
        terms = torch.sin(x.unsqueeze(-1) * self.frequencies)
        return -(terms * self.coefficients * self.frequencies).sum(dim=-1)

    def forward(self, x):
        w = self.perturbation(x)
        return torch.sigmoid(x) * (1.0 + self.alpha * self.epsilon_value * w)

    def analytical_input_derivative(self, x):
        sigmoid = torch.sigmoid(x)
        w = self.perturbation(x)
        w_prime = self.perturbation_derivative(x)
        rho = self.alpha * self.epsilon_value

        return (
            sigmoid * (1.0 - sigmoid) * (1.0 + rho * w)
            + rho * sigmoid * w_prime
        )

    def extra_repr(self):
        return (
            f"N={self.N}, a={self.a}, b={self.b}, "
            f"learnable={self.learnable}, "
            f"single_frequency={self.single_frequency}"
        )


class RecursiveBaseline(nn.Module):
    """Explicit depth-3 expansion of the recursive example of Al-Jawfi (2026)."""

    def __init__(self):
        super().__init__()

    def forward(self, x):
        x1 = 0.9 * x + 0.1
        x2 = 0.9 * x1 + 0.1
        x3 = 0.9 * x2 + 0.1

        return (
            torch.sin(x)
            + 0.5 * torch.sin(x1)
            + 0.25 * torch.sin(x2)
            + 0.125 * torch.tanh(x3)
        )

    def analytical_input_derivative(self, x):
        x1 = 0.9 * x + 0.1
        x2 = 0.9 * x1 + 0.1
        x3 = 0.9 * x2 + 0.1

        return (
            torch.cos(x)
            + 0.5 * 0.9 * torch.cos(x1)
            + 0.25 * (0.9 ** 2) * torch.cos(x2)
            + 0.125 * (0.9 ** 3) * (1.0 - torch.tanh(x3).square())
        )
