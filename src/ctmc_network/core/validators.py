"""
Validation utilities for generator matrices and network parameters.
"""

import numpy as np
from typing import Optional


def validate_generator(Q: np.ndarray,
                       component_id: Optional[str] = None,
                       atol: float = 1e-10) -> None:
    """
    Validate that Q is a proper generator matrix.

    Checks:
      1. Q is square
      2. Off-diagonal entries >= 0
      3. Row sums == 0 (up to atol)

    Parameters
    ----------
    Q : np.ndarray
    component_id : str, optional
        Used in error messages.
    atol : float
        Absolute tolerance for row-sum check.

    Raises
    ------
    ValueError
        If any check fails, with a descriptive message.
    """
    prefix = f"Component '{component_id}': " if component_id else ""

    try:
        Q = np.asarray(Q, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"{prefix}Q could not be interpreted as a numeric array: {exc}"
        ) from exc

    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError(f"{prefix}Q must be square, got shape {Q.shape}.")

    n = Q.shape[0]
    if n < 2:
        raise ValueError(f"{prefix}Q must be at least 2×2.")

    # Off-diagonal non-negative
    for i in range(n):
        for j in range(n):
            if i != j and Q[i, j] < -atol:
                raise ValueError(
                    f"{prefix}Off-diagonal Q[{i},{j}] = {Q[i,j]:.6e} < 0. "
                    "All off-diagonal entries must be non-negative."
                )

    # Row sums zero
    row_sums = Q.sum(axis=1)
    if not np.allclose(row_sums, 0.0, atol=atol):
        raise ValueError(
            f"{prefix}Row sums are not zero: {row_sums}. "
            "Generator matrix rows must sum to zero."
        )


def check_ergodicity_2state(Q: np.ndarray) -> bool:
    """
    For a 2-state CTMC, check ergodicity (both off-diagonal rates > 0).

    Parameters
    ----------
    Q : np.ndarray, shape (2, 2)

    Returns
    -------
    bool
        True if ergodic (unique stationary distribution exists).
    """
    return Q[0, 1] > 0 and Q[1, 0] > 0


def steady_state_availability_2state(Q: np.ndarray) -> float:
    """
    Compute steady-state availability for a 2-state ergodic CTMC.

    Formula: A = lambda_10 / (lambda_01 + lambda_10)
    where lambda_01 = Q[0,1], lambda_10 = Q[1,0].

    Parameters
    ----------
    Q : np.ndarray, shape (2, 2)
        Must be ergodic (Q[0,1] > 0 and Q[1,0] > 0).

    Returns
    -------
    float
        Steady-state probability of being in state 0 (working).

    Raises
    ------
    ValueError
        If Q is not ergodic.
    """
    if not check_ergodicity_2state(Q):
        raise ValueError("Chain is not ergodic (zero repair or failure rate).")
    lam_01 = Q[0, 1]
    lam_10 = Q[1, 0]
    return lam_10 / (lam_01 + lam_10)
