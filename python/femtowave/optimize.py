"""Host-side L-BFGS-B design loop with a hard forward/adjoint pair budget.

SciPy is imported only when a loop starts. Repeated points use cached values
and gradients without consuming pairs. The legacy result fields report the
best evaluated point, including line-search trials.

Accepted iterates are recorded separately through SciPy's callback. They
retain the original objective sign and do not consume evaluations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

FTOL = 1e-12
GTOL = 1e-10

# (one-based accepted iteration, original J, independent x copy,
#  zero-based index into Result.history)
Accepted = Tuple[int, float, np.ndarray, int]


class BudgetExceeded(Exception):
    pass


@dataclass
class Budget:
    """One forward + adjoint pair per uncached fun_grad(x) call."""
    fun_grad: Callable[[np.ndarray], Tuple[float, np.ndarray]]
    max_pairs: int
    pairs: int = 0
    history: List[Tuple[np.ndarray, float, np.ndarray]] = field(default_factory=list)

    def __call__(self, x: np.ndarray) -> Tuple[float, np.ndarray]:
        x = np.array(x, dtype=float)
        for xh, J, g in self.history:
            if np.array_equal(xh, x):
                return J, g.copy()
        if self.pairs >= self.max_pairs:
            raise BudgetExceeded()
        J, g = self.fun_grad(x.copy())
        self.pairs += 1
        g = np.atleast_1d(np.asarray(g, dtype=float))
        self.history.append((x.copy(), float(J), g.copy()))
        return float(J), g


@dataclass
class Result:
    x: np.ndarray
    J: float
    pairs: int
    status: str
    history: List[Tuple[np.ndarray, float, np.ndarray]]
    # Defaults preserve construction with the original five arguments.
    accepted: List[Accepted] = field(default_factory=list)
    x_accepted: Optional[np.ndarray] = None
    J_accepted: Optional[float] = None


def lbfgsb(
    fun_grad: Callable[[np.ndarray], Tuple[float, np.ndarray]],
    x0: Sequence[float],
    bounds: Sequence[Tuple[float, float]],
    max_pairs: int,
    maximize: bool = True,
) -> Result:
    """Run L-BFGS-B with at most max_pairs forward + adjoint evaluations.

    x/J remain the best evaluated point. accepted records only SciPy callback
    events, excluding the initial evaluation and rejected line-search trials.
    An interrupted line search leaves the last accepted endpoint unchanged.
    With no callback events, x_accepted and J_accepted are None.
    """
    from scipy.optimize import minimize

    sgn = -1.0 if maximize else 1.0
    B = Budget(fun_grad, max_pairs)
    accepted: List[Accepted] = []

    def f(x):
        J, g = B(x)
        return sgn * J, sgn * g

    def callback(xk):
        # Lookup only: never call B or fun_grad here, even on a cache miss.
        # Use exactly the cache's point-equivalence rule.
        for evaluation_index, (xh, J, _g) in enumerate(B.history):
            if np.array_equal(xh, xk):
                accepted.append(
                    (len(accepted) + 1, J, xh.copy(), evaluation_index)
                )
                return
        raise RuntimeError("L-BFGS-B accepted a point absent from the evaluation cache")

    x0 = np.clip(
        np.asarray(x0, dtype=float),
        [b[0] for b in bounds],
        [b[1] for b in bounds],
    )
    try:
        r = minimize(
            f,
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=list(bounds),
            callback=callback,
            options={
                "ftol": FTOL,
                "gtol": GTOL,
                "maxfun": max_pairs + 1,
                "maxiter": max_pairs + 1,
            },
        )
        status = "converged" if r.success else str(r.message)
    except BudgetExceeded:
        status = "budget"

    if not B.history:
        raise RuntimeError("the loop made no evaluation")

    best = (
        max(B.history, key=lambda h: h[1])
        if maximize
        else min(B.history, key=lambda h: h[1])
    )
    x_accepted = accepted[-1][2].copy() if accepted else None
    J_accepted = accepted[-1][1] if accepted else None
    return Result(
        best[0], best[1], B.pairs, status, B.history,
        accepted, x_accepted, J_accepted,
    )
