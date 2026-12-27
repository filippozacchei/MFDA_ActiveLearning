from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.utils.extmath import randomized_svd

"""Proper Orthogonal Decomposition (POD).

This module provides a compact, scikit-learn style implementation of Proper Orthogonal
Decomposition (POD), often used to compress trajectory-valued outputs into a small set of
coefficients.

Data model
----------
Snapshots are represented as a 2D array ``Y`` with shape ``(n_snapshots, n_obs)``:

- each row is one snapshot (e.g. a trajectory sampled on a time grid),
- each column is an observation component.

The POD basis is computed from the **mean-centered** snapshot matrix.

scikit-learn conventions
------------------------
- fitted attributes end with an underscore (e.g. ``mean_``),
- ``components_`` has shape ``(rank, n_obs)`` (rows are POD modes),
- ``transform`` returns coefficients with shape ``(n_snapshots, rank)``,
- ``inverse_transform`` reconstructs snapshots with shape ``(n_snapshots, n_obs)``.

In this library, POD is typically used to compress high-dimensional model outputs before
training a surrogate model (e.g. a GP) on POD coefficients.
"""

FloatArray = NDArray[np.float64]


def _as_2d_float_array(x: ArrayLike, *, name: str) -> FloatArray:
    """Convert an array-like to a 2D float array.

    Parameters
    ----------
    x
        Input array-like.
    name
        Name used in error messages.

    Returns
    -------
    x_2d
        2D float array.

    Raises
    ------
    ValueError
        If `x` is not two-dimensional.
    """
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array. Got shape {arr.shape}.")
    return arr


def _require_fitted(is_fitted: bool) -> None:
    """Raise if the POD instance has not been fitted."""
    if not is_fitted:
        raise RuntimeError("POD is not fitted yet. Call 'fit(Y)' before using this method.")


def _randomized_svd_float(
    Yc: FloatArray,
    *,
    n_components: int,
    n_oversamples: int,
    n_iter: int,
    random_state: int | None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """
    Typed wrapper around sklearn.randomized_svd.

    We cast because sklearn is treated as untyped (ignore_missing_imports),
    so randomized_svd returns Any to mypy.
    """
    U_any, S_any, Vt_any = randomized_svd(
        Yc,
        n_components=n_components,
        n_oversamples=n_oversamples,
        n_iter=n_iter,
        random_state=random_state,
    )

    U: FloatArray = np.asarray(U_any, dtype=np.float64)
    S: FloatArray = np.asarray(S_any, dtype=np.float64)
    Vt: FloatArray = np.asarray(Vt_any, dtype=np.float64)
    return U, S, Vt


@dataclass(slots=True)
class POD:
    """Proper Orthogonal Decomposition (POD) estimator.

    The POD basis is computed via an SVD of the mean-centered snapshot matrix:

    - compute the column-wise mean `mean`,
    - form the centered matrix `Yc = Y - mean`,
    - take the first `rank` right singular vectors as POD modes.

    Parameters
    ----------
    rank
        Number of modes to retain. The effective rank is clipped to
        ``min(n_snapshots, n_obs)``.
    randomized
        If True, use randomized SVD (often faster for large snapshot matrices).
        If False, use a deterministic full SVD (`numpy.linalg.svd`).
    n_oversamples, n_iter, random_state
        Randomized SVD parameters passed to `sklearn.utils.extmath.randomized_svd`.

    Attributes
    ----------
    mean_
        Mean snapshot over the training set, shape ``(n_obs,)``.
    components_
        POD modes, shape ``(rank, n_obs)`` (rows are modes).
    singular_values_
        Retained singular values, shape ``(rank,)``.
    explained_energy_
        Cumulative explained energy, shape ``(rank,)`` in `[0, 1]`.

    Notes
    -----
    The explained energy is based on squared singular values. If `S` denotes the singular
    values of `Yc`, then the cumulative explained energy is

    .. math::

        E(k) = \\frac{\\sum_{i=1}^{k} S_i^2}{\\sum_{i} S_i^2}.

    This is commonly used to choose a rank by thresholding `E(k)` (e.g. 0.99).
    """

    rank: int
    randomized: bool = True
    n_oversamples: int = 10
    n_iter: int = 2
    random_state: int | None = 0

    mean_: FloatArray | None = None
    components_: FloatArray | None = None
    singular_values_: FloatArray | None = None
    explained_energy_: FloatArray | None = None

    @property
    def is_fitted(self) -> bool:
        """Whether `fit` has been called and fitted attributes are available."""
        return (
            self.mean_ is not None
            and self.components_ is not None
            and self.singular_values_ is not None
        )

    @property
    def n_time_(self) -> int:
        """Observation dimension of the fitted snapshots.

        The name `n_time_` is kept for compatibility with trajectory use cases, but it
        should be interpreted as the number of observation components (`n_obs`).
        """
        _require_fitted(self.is_fitted)
        assert self.mean_ is not None  # guarded
        return int(self.mean_.shape[0])

    @property
    def rank_(self) -> int:
        """Effective retained rank after fitting."""
        _require_fitted(self.is_fitted)
        assert self.components_ is not None  # guarded
        return int(self.components_.shape[0])

    def fit(self, Y: ArrayLike) -> POD:
        """Fit a POD basis from snapshots.

        Parameters
        ----------
        Y
            Snapshot matrix with shape ``(n_snapshots, n_obs)``.

        Returns
        -------
        self
            Fitted instance.

        Raises
        ------
        ValueError
            If `rank` is not positive or if `Y` is not 2D.
        """
        Y_arr = _as_2d_float_array(Y, name="Y")

        r = int(self.rank)
        if r <= 0:
            raise ValueError(f"rank must be positive. Got {r}.")
        r = min(r, min(Y_arr.shape))

        mean = Y_arr.mean(axis=0)
        Yc = Y_arr - mean

        if self.randomized:
            _, S, Vt = _randomized_svd_float(
                Yc,
                n_components=r,
                n_oversamples=self.n_oversamples,
                n_iter=self.n_iter,
                random_state=self.random_state,
            )
        else:
            _, S_full, Vt_full = np.linalg.svd(Yc, full_matrices=False)
            S = np.asarray(S_full[:r], dtype=np.float64)
            Vt = np.asarray(Vt_full[:r], dtype=np.float64)

        self.mean_ = np.asarray(mean, dtype=np.float64)
        self.singular_values_ = np.asarray(S, dtype=np.float64)
        self.components_ = np.asarray(Vt, dtype=np.float64)

        total = float(np.sum(self.singular_values_**2))
        if total == 0.0:
            self.explained_energy_ = np.zeros_like(self.singular_values_)
        else:
            self.explained_energy_ = np.cumsum(self.singular_values_**2) / total

        return self

    def transform(self, Y: ArrayLike) -> FloatArray:
        """Project snapshots onto the POD basis.

        Parameters
        ----------
        Y
            Snapshot matrix of shape ``(n_snapshots, n_obs)``.

        Returns
        -------
        A
            POD coefficients of shape ``(n_snapshots, rank)``.

        Raises
        ------
        RuntimeError
            If the POD instance is not fitted.
        ValueError
            If `Y` has an incompatible observation dimension.
        """
        _require_fitted(self.is_fitted)
        Y_arr = _as_2d_float_array(Y, name="Y")

        assert self.mean_ is not None and self.components_ is not None  # guarded

        if Y_arr.shape[1] != self.mean_.shape[0]:
            raise ValueError(
                f"Y has incompatible time dimension: got {Y_arr.shape[1]}, expected {self.mean_.shape[0]}."
            )

        return (Y_arr - self.mean_) @ self.components_.T  # (n, r)

    def inverse_transform(self, A: ArrayLike) -> FloatArray:
        """Reconstruct snapshots from POD coefficients.

        Parameters
        ----------
        A
            POD coefficient matrix of shape ``(n_snapshots, rank)``.

        Returns
        -------
        Y_hat
            Reconstructed snapshots of shape ``(n_snapshots, n_obs)``.

        Raises
        ------
        RuntimeError
            If the POD instance is not fitted.
        ValueError
            If `A` has an incompatible coefficient dimension.
        """
        _require_fitted(self.is_fitted)
        A_arr = _as_2d_float_array(A, name="A")

        assert self.mean_ is not None and self.components_ is not None  # guarded

        if A_arr.shape[1] != self.rank_:
            raise ValueError(
                "A has incompatible coefficient dimension: "
                f"got {A_arr.shape[1]}, expected {self.rank_}."
            )

        return self.mean_ + A_arr @ self.components_  # (n, n_obs)

    def fit_transform(self, Y: ArrayLike) -> FloatArray:
        """Fit POD and return coefficients for the same snapshots.

        Parameters
        ----------
        Y
            Snapshot matrix of shape ``(n_snapshots, n_obs)``.

        Returns
        -------
        A
            POD coefficients of shape ``(n_snapshots, rank)``.
        """
        return self.fit(Y).transform(Y)


def pod_energy(
    Y: ArrayLike,
    *,
    r_max: int | None = None,
    randomized: bool = True,
    n_oversamples: int = 10,
    n_iter: int = 2,
    random_state: int | None = 0,
) -> FloatArray:
    """Compute the cumulative POD energy curve for a snapshot matrix.

    This is a lightweight helper for choosing a POD rank without instantiating a
    [`POD`][gp_active_mcmc.surrogates.POD] object.

    Parameters
    ----------
    Y
        Snapshot matrix with shape ``(n_snapshots, n_obs)``.
    r_max
        Maximum rank to compute. If None, uses `min(n_snapshots, n_obs)`. This only
        shortens the curve: energies are always relative to the energy of all modes.
    randomized
        If True, use randomized SVD. If False, use deterministic SVD.
    n_oversamples, n_iter, random_state
        Randomized SVD parameters.

    Returns
    -------
    explained_energy
        1D array of length `r` (the computed rank). Entry `k` is the cumulative explained
        energy up to mode `k` (0-indexed). Values are in `[0, 1]`.

    Raises
    ------
    ValueError
        If `Y` is not 2D or if `r_max` is not positive when provided.
    """
    Y_arr = _as_2d_float_array(Y, name="Y")
    Yc = Y_arr - Y_arr.mean(axis=0)

    max_rank = min(Yc.shape)
    if r_max is None:
        r = max_rank
    else:
        r = int(r_max)
        if r <= 0:
            raise ValueError("r_max must be positive when provided.")
        r = min(r, max_rank)

    if randomized:
        _U, S, _Vt = _randomized_svd_float(
            Yc,
            n_components=r,
            n_oversamples=n_oversamples,
            n_iter=n_iter,
            random_state=random_state,
        )
    else:
        _U, S_full, _Vt = np.linalg.svd(Yc, full_matrices=False)
        S = np.asarray(S_full[:r], dtype=np.float64)

    total = float(np.sum(Yc**2))  # energy of all modes, not only the r computed ones
    if total == 0.0:
        return np.zeros_like(S)
    res: FloatArray = np.cumsum(S**2) / total
    return res


def select_pod_rank(
    Y: ArrayLike,
    *,
    energy_threshold: float,
    error_tol: float | None = None,
    r_max: int | None = None,
    randomized: bool = False,
    n_oversamples: int = 10,
    n_iter: int = 2,
    random_state: int | None = 0,
) -> int:
    """Smallest POD rank that represents the snapshots `Y` accurately enough.

    Parameters
    ----------
    Y
        Snapshot matrix with shape ``(n_snapshots, n_obs)``.
    energy_threshold
        Cumulative energy the retained modes must reach. Ignored if `error_tol` is given.
    error_tol
        Absolute alternative to `energy_threshold`: the discarded part of a snapshot must
        have Euclidean norm at most `error_tol`, in root mean square over the snapshots.
        Equivalently, the discarded squared singular values sum to at most
        ``n_snapshots * error_tol**2``.
    r_max
        Optional upper bound on the rank. The rank never exceeds
        ``min(n_snapshots - 1, n_obs)``, the most that centred snapshots can support.
    randomized, n_oversamples, n_iter, random_state
        SVD parameters, as in [`pod_energy`][gp_active_mcmc.surrogates.pod.pod_energy].
    """
    Y_arr = _as_2d_float_array(Y, name="Y")
    limit = min(Y_arr.shape[0] - 1, Y_arr.shape[1])
    limit = max(1, limit if r_max is None else min(limit, r_max))
    if error_tol is not None:
        total = float(np.sum((Y_arr - Y_arr.mean(axis=0)) ** 2))
        if total == 0.0:
            return 1
        energy_threshold = 1.0 - Y_arr.shape[0] * error_tol**2 / total
    curve = pod_energy(
        Y_arr, r_max=limit, randomized=randomized, n_oversamples=n_oversamples, n_iter=n_iter, random_state=random_state
    )
    return min(int(np.searchsorted(curve, energy_threshold) + 1), limit)
