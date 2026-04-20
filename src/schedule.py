"""Learning-rate schedule from §5.3, Eq. 5.

    lrate = d_model^-0.5 · min(step_num^-0.5, step_num · warmup_steps^-1.5)

"This corresponds to increasing the learning rate linearly for the first
warmup_steps training steps, and decreasing it thereafter proportionally to
the inverse square root of the step number." (§5.3)

"warmup_steps = 4000" (§5.3).
"""

from __future__ import annotations

import torch
from torch.optim import Optimizer


class NoamLR:
    """Inverse-square-root LR schedule with linear warmup (§5.3, Eq. 5).

    Not a `torch.optim.lr_scheduler` subclass to keep things transparent —
    call `.step()` after each optimizer step and it will update the LR on
    every parameter group in place.

    The base LR is set to 1.0 on the optimizer; the multiplier from Eq. 5
    IS the LR. Convenient because it removes the need to pick a "base_lr"
    separately.
    """

    def __init__(self, optimizer: Optimizer, d_model: int, warmup_steps: int) -> None:
        if warmup_steps <= 0:
            raise ValueError(f"warmup_steps must be > 0, got {warmup_steps}")
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self._step_num = 0
        # Initialize LR at step 0 (step=1 is the first optimizer step).
        self._set_lr(self._compute_lr(step=1))

    def _compute_lr(self, step: int) -> float:
        # Eq. 5 — step_num^-0.5 vs step_num · warmup_steps^-1.5, take min.
        arg1 = step ** -0.5
        arg2 = step * (self.warmup_steps ** -1.5)
        return (self.d_model ** -0.5) * min(arg1, arg2)

    def _set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def step(self) -> float:
        """Advance one step; return the LR that will be used next."""
        self._step_num += 1
        lr = self._compute_lr(self._step_num + 1)
        self._set_lr(lr)
        return lr

    @property
    def current_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]


def build_adam(model: torch.nn.Module, betas=(0.9, 0.98), eps: float = 1.0e-9) -> torch.optim.Adam:
    """§5.3 — Adam with (β_1, β_2, ε) = (0.9, 0.98, 10^-9).

    Initial LR is set to 1.0 — NoamLR scales it by the Eq. 5 multiplier.
    """
    return torch.optim.Adam(model.parameters(), lr=1.0, betas=betas, eps=eps)
