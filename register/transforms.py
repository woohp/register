from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Self, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from .sampling import get_random_samples

f32Array = NDArray[np.float32]
u8Array = NDArray[np.uint8]

# Tiny ridge for numerical conditioning that keeps degenerate RANSAC samples solvable
# (e.g. repeated points). It is separate from the distortion penalty weighted by `reg`.
_CONDITIONING_RIDGE = 1e-6


@dataclass(kw_only=True)
class Transform(ABC):
    """Base class for geometric transforms with RANSAC + IRLS fitting.

    Coordinates are (x, y) pixel centers divided by each image's longest side.
    `sigma` is the squared distance at which the robust loss reaches 0.5.
    Where supported, `reg` penalizes distortion beyond a similarity, never
    translation, rotation or uniform scale.

    Follows scikit-learn conventions: the constructor only stores settings,
    and `fit` returns self and sets the learned attributes `matrix_` (transform
    parameters) and `loss_`, which do not exist before fitting.
    """

    sigma: float = 0.00003
    n_iters_ransac: int = 4_000
    n_iters_irls: int = 50
    matrix_: f32Array = field(init=False, repr=False, compare=False)
    loss_: float = field(init=False, repr=False, compare=False)

    @property
    @abstractmethod
    def min_samples(self) -> int:
        """Minimum number of points needed to estimate the transform."""
        ...

    def transform_points(self, X: f32Array) -> f32Array:
        """Map normalized template points (..., N, 2) to normalized image points."""
        return self._apply(self._expand(X), self.matrix_)

    @abstractmethod
    def warp(self, image: u8Array, template_shape: tuple[int, int]) -> u8Array:
        """Warp `image` into the frame of a template of shape `template_shape`."""
        ...

    def fit(self, X: f32Array, Y: f32Array, weights: f32Array) -> Self:
        """Fit the transform from points X to Y with per-point weights.

        Fewer than `min_samples` correspondences raise `ValueError`.
        Correspondences must be sorted by decreasing match quality: RANSAC draws its
        early hypotheses from a growing prefix of the points (PROSAC-style),
        so unsorted input silently degrades the fit.

        `loss_` is the robust loss plus penalty, for callers to threshold.
        It is inf when every RANSAC hypothesis is degenerate, or when the fitted warp is
        not a valid page mapping over the bounding box of X: it folds, mirrors,
        or places a horizon inside that box. The orientation check is exact for
        affine-family and perspective transforms; for Bernstein it samples a grid,
        so folds smaller than its spacing can slip through. `matrix_` is set regardless.
        """
        self._check_enough("matches", len(X))
        A = self._expand(X)
        T, loss = self._ransac(A, Y, weights)

        if math.isfinite(loss):  # otherwise every hypothesis was degenerate
            T, loss = self._irls(A, Y, weights, T, loss)
            if not self._preserves_orientation(X, T):
                loss = math.inf

        self.matrix_ = T
        self.loss_ = loss
        return self

    def _check_enough(self, what: str, count: int) -> None:
        if count < self.min_samples:
            raise ValueError(
                f"Found {count} {what}, but {type(self).__name__} needs at least "
                f"{self.min_samples}"
            )

    @abstractmethod
    def _expand(self, X: f32Array) -> f32Array:
        """Build design matrix A from source points X."""
        ...

    @abstractmethod
    def _estimate(self, A: f32Array, Y: f32Array, weights: f32Array) -> f32Array:
        """Estimate transform parameters by weighted least squares.

        A is the design matrix and Y the target points. `weights` has shape Y.shape[:-1]
        and scales each point's squared residual.
        """
        ...

    def _estimate_sample(self, A: f32Array, Y: f32Array) -> f32Array:
        """Estimate RANSAC hypotheses from (batched) minimal samples.

        Their penalty is applied when scoring them.
        """
        return self._estimate(A, Y, np.ones(Y.shape[:-1], dtype=np.float32))

    @staticmethod
    @abstractmethod
    def _apply(A: f32Array, T: f32Array) -> f32Array:
        """Apply transform T to points in design matrix A."""
        ...

    @staticmethod
    @abstractmethod
    def _squared_residuals(A: f32Array, T: f32Array, Y: f32Array) -> f32Array:
        """Squared residual of each point of A, transformed by T, against its target Y.

        Equals ((_apply(A, T) - Y) ** 2).sum(-1) for an unbatched A, computed
        with one matrix product so RANSAC can score thousands of hypotheses quickly.
        """
        ...

    def _penalty(self, T: f32Array) -> f32Array:
        """Contribution to the loss, including the model's regularization weight."""
        return np.zeros(T.shape[:-2], dtype=T.dtype)

    def _preserves_orientation(self, X: f32Array, T: f32Array) -> bool:
        """Whether the warp's Jacobian determinant is positive over X's bounding box.

        This also rejects mirrored warps, which several models can represent. A mirrored
        fit is never genuine: the descriptors do not match under reflection, so a truly
        mirrored page yields mostly wrong matches. Callers expecting mirrored inputs
        should flip the image.

        This generic version samples a grid with finite differences,
        so it can miss folds between grid points. Models with an exact test override it.
        """
        steps = np.linspace(0, 1, 16, dtype=np.float32)
        unit_grid = np.stack(np.meshgrid(steps, steps), axis=-1).reshape(-1, 2)
        grid = unit_grid * np.ptp(X, axis=0) + X.min(axis=0)
        h = np.float32(1e-3)
        points = np.concatenate([grid, grid + [h, 0], grid + [0, h]]).astype(np.float32)
        mapped = self._apply(self._expand(points), T)
        origin, dx, dy = np.split(mapped, 3)
        dx, dy = dx - origin, dy - origin
        return bool(np.all(dx[:, 0] * dy[:, 1] - dx[:, 1] * dy[:, 0] > 0))

    def _geman_mcclure_loss(self, d: f32Array) -> f32Array:
        return (d / (d + self.sigma)).astype(np.float32)

    def _ransac(
        self, A: f32Array, Y: f32Array, weights: f32Array
    ) -> tuple[f32Array, float]:
        samples = get_random_samples(
            Y.shape[0], self.min_samples, self.n_iters_ransac, random.Random(4321)
        )

        Ts = self._estimate_sample(A[samples], Y[samples])

        squared_residuals = self._squared_residuals(A, Ts, Y)
        losses = self._loss(squared_residuals, weights, Ts)
        # Degenerate samples (e.g. collinear points for a homography) can give
        # non-finite hypotheses, and argmin would pick a NaN.
        losses = np.where(np.isfinite(losses), losses, np.inf)

        best_idx = np.argmin(losses)
        return Ts[best_idx], losses[best_idx].item()

    def _irls(
        self, A: f32Array, Y: f32Array, weights: f32Array, T: f32Array, loss: float
    ) -> tuple[f32Array, float]:
        normalized_weights = weights / weights.sum()
        squared_residuals = self._squared_residuals(A, T, Y)

        for _ in range(self.n_iters_irls):
            # Weighting each squared residual by the derivative of the Geman-McClure
            # loss gives a quadratic majorizer of the robust objective,
            # so the weighted least-squares fit is the next iterate.
            irls_weights = (
                normalized_weights * self.sigma / (squared_residuals + self.sigma) ** 2
            )
            new_T = self._refine(A, Y, irls_weights, T)
            new_squared_residuals = self._squared_residuals(A, new_T, Y)
            new_loss = self._loss(new_squared_residuals, weights, new_T).item()

            if not new_loss < loss:  # also rejects a non-finite step
                break

            converged = loss - new_loss < 1e-6
            T, loss, squared_residuals = new_T, new_loss, new_squared_residuals
            if converged:
                break

        return T, loss

    def _refine(
        self, A: f32Array, Y: f32Array, weights: f32Array, T: f32Array
    ) -> f32Array:
        """One IRLS step. Nonlinear models may linearize around the current T."""
        return self._estimate(A, Y, weights)

    def _loss(
        self, squared_residuals: f32Array, weights: f32Array, T: f32Array
    ) -> NDArray[np.floating]:
        objective = np.average(
            self._geman_mcclure_loss(squared_residuals), axis=-1, weights=weights
        )
        return objective + self._penalty(T)


class _LinearTransform(Transform):
    """Representation shared by models of the form Y = A @ T."""

    @staticmethod
    def _apply(A: f32Array, T: f32Array) -> f32Array:
        return A @ T

    @staticmethod
    def _squared_residuals(A: f32Array, T: f32Array, Y: f32Array) -> f32Array:
        # |a T - y|² = a T Tᵀ aᵀ - 2 a T yᵀ + |y|² is a dot product between per-point
        # features (a ⊗ a, a ⊗ y, |y|²) and per-hypothesis ones (T Tᵀ, -2 T, 1),
        # so one matrix product scores every hypothesis on every point.
        # The terms are ~1 while inlier residuals are ~1e-5, and float32 would cancel
        # them away, so build both sides from float64 inputs.
        A, T, Y = A.astype(np.float64), T.astype(np.float64), Y.astype(np.float64)
        n_points, batch_shape = A.shape[0], T.shape[:-2]
        point_features = np.concatenate(
            [
                (A[:, :, None] * A[:, None, :]).reshape(n_points, -1),
                (A[:, :, None] * Y[:, None, :]).reshape(n_points, -1),
                (Y**2).sum(axis=-1, keepdims=True),
            ],
            axis=-1,
        )
        hypothesis_features = np.concatenate(
            [
                (T @ T.swapaxes(-2, -1)).reshape(*batch_shape, -1),
                -2 * T.reshape(*batch_shape, -1),
                np.ones((*batch_shape, 1)),
            ],
            axis=-1,
        )
        return (hypothesis_features @ point_features.T).astype(np.float32)


class _AffineFamily(_LinearTransform):
    """Affine maps store translation in T[0] and the linear part in T[1:]."""

    @property
    def min_samples(self) -> int:
        return 3

    def _expand(self, X: f32Array) -> f32Array:
        return np.pad(X, [(0, 0)] * (X.ndim - 1) + [(1, 0)], constant_values=1)

    def _preserves_orientation(self, X: f32Array, T: f32Array) -> bool:
        return bool(np.linalg.det(T[1:]) > 0)

    def warp(self, image: u8Array, template_shape: tuple[int, int]) -> u8Array:
        T = self.matrix_.copy()
        image_max_size = max(image.shape[:2])
        template_max_size = max(template_shape)
        T[0] *= image_max_size
        T[1:] *= image_max_size / template_max_size
        M = np.roll(T, -1, axis=0).T
        return cast(
            u8Array,
            cv2.warpAffine(
                image,
                M,
                dsize=template_shape[::-1],
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            ),
        )


@dataclass(kw_only=True)
class AffineTransform(_AffineFamily):
    """6-DOF affine transform: translation, rotation, scale, shear."""

    reg: float = 0.005

    def _estimate(self, A: f32Array, Y: f32Array, weights: f32Array) -> f32Array:
        return _regularized_lstsq(A, Y, weights, self.reg, self._projector())

    def _estimate_sample(self, A: f32Array, Y: f32Array) -> f32Array:
        return _sample_lstsq(A, Y)

    def _penalty(self, T: f32Array) -> f32Array:
        return self.reg * _quadratic_penalty(T, self._projector())

    def _projector(self) -> f32Array:
        return _non_similarity_projector(
            identity=np.array([[0, 0], [1, 0], [0, 1]]), translation=np.array([1, 0, 0])
        )


def _regularized_lstsq(
    A: f32Array, Y: f32Array, weights: f32Array, reg: float, projector: f32Array
) -> f32Array:
    """Minimize weighted squared error + reg * squared distance from similarity."""
    n_params = A.shape[-1]
    A_T_W = A.swapaxes(-2, -1) * weights[..., None, :]

    # Solve for vec(T) (row-major): squared error treats output columns separately,
    # the penalty couples them.
    gram = (
        (A_T_W @ A)[..., :, None, :, None] * np.eye(2, dtype=A.dtype)[:, None, :]
    ).reshape(*A.shape[:-2], 2 * n_params, 2 * n_params)
    lhs = gram + reg * projector + _CONDITIONING_RIDGE * np.eye(2 * n_params)

    rhs = (A_T_W @ Y).reshape(*A.shape[:-2], 2 * n_params, 1)
    vec_T = np.linalg.solve(lhs, rhs)
    return vec_T.reshape(*A.shape[:-2], n_params, 2).astype(np.float32)


def _sample_lstsq(A: f32Array, Y: f32Array) -> f32Array:
    # Fit without the similarity penalty so extreme hypotheses remain extreme
    # and can be rejected by scoring. The conditioning ridge keeps degenerate
    # samples solvable; output columns can be fitted independently.
    A_T = A.swapaxes(-2, -1)
    lhs = A_T @ A + _CONDITIONING_RIDGE * np.eye(A.shape[-1], dtype=A.dtype)
    return cast(f32Array, np.linalg.solve(lhs, A_T @ Y))


def _quadratic_penalty(T: f32Array, projector: f32Array) -> f32Array:
    vec_T = T.reshape(*T.shape[:-2], -1)
    return np.einsum("...i,ij,...j->...", vec_T, projector, vec_T)


def _non_similarity_projector(
    identity: NDArray[np.floating], translation: NDArray[np.floating]
) -> f32Array:
    """Project off the translations, identity and 90° rotation in parameter space."""
    zeros = np.zeros_like(translation)
    x_shift = np.stack([translation, zeros], axis=-1)
    y_shift = np.stack([zeros, translation], axis=-1)
    rotated = identity @ np.array([[0, 1], [-1, 0]])
    # Match the float32 model parameters before computing the projector in float64.
    maps = np.stack([x_shift, y_shift, identity, rotated]).astype(np.float32)
    basis = maps.reshape(4, -1).T.astype(np.float64)
    projector = np.eye(basis.shape[0]) - basis @ np.linalg.pinv(basis)
    return projector.astype(np.float32)


def _centered_fit(
    A: f32Array,
    Y: f32Array,
    weights: f32Array,
    estimate_linear: Callable[[f32Array, f32Array], f32Array],
) -> f32Array:
    """Fit about weighted centroids, then recover translation."""
    src_xy = A[..., 1:]
    w = weights[..., None]

    w_sum = w.sum(axis=-2, keepdims=True)
    src_center = (w * src_xy).sum(axis=-2, keepdims=True) / w_sum
    dst_center = (w * Y).sum(axis=-2, keepdims=True) / w_sum

    # Scaling centered points by sqrt(w) turns every unweighted moment below into
    # its weighted counterpart.
    sqrt_w = np.sqrt(w)
    M = estimate_linear(sqrt_w * (src_xy - src_center), sqrt_w * (Y - dst_center))
    t = dst_center - src_center @ M

    return np.concatenate([t, M], axis=-2)


class RigidTransform(_AffineFamily):
    """3-DOF rigid transform: translation and rotation only (no scale)."""

    def _estimate(self, A: f32Array, Y: f32Array, weights: f32Array) -> f32Array:
        return _centered_fit(A, Y, weights, _estimate_rigid_matrix)


class SimilarityTransform(_AffineFamily):
    """4-DOF similarity transform: translation, rotation, uniform scale."""

    def _estimate(self, A: f32Array, Y: f32Array, weights: f32Array) -> f32Array:
        return _centered_fit(A, Y, weights, _similarity_matrix)


class AnisotropicSimilarityTransform(_AffineFamily):
    """5-DOF transform: translation, rotation, and two independent axis scales.

    The scales run along either the template's or the image's axes.
    """

    def _estimate(self, A: f32Array, Y: f32Array, weights: f32Array) -> f32Array:
        return _centered_fit(A, Y, weights, _anisotropic_matrix)


def _similarity_matrix(src_centered: f32Array, dst_centered: f32Array) -> f32Array:
    R = _estimate_rigid_matrix(src_centered, dst_centered)
    numerator = np.sum((src_centered @ R) * dst_centered, axis=(-2, -1), keepdims=True)
    denominator = np.sum(src_centered**2, axis=(-2, -1), keepdims=True)
    scale = numerator / np.maximum(denominator, 1e-8)
    return cast(f32Array, scale * R)


def _estimate_rigid_matrix(src_centered: f32Array, dst_centered: f32Array) -> f32Array:
    return _nearest_rotation(src_centered.swapaxes(-2, -1) @ dst_centered)


def _nearest_rotation(M: NDArray[np.floating]) -> f32Array:
    """Closest proper rotation (det = +1) to each matrix in M (Frobenius norm)."""
    U, _, Vt = np.linalg.svd(M)
    U[..., :, -1] *= np.sign(np.linalg.det(U @ Vt))[..., None]
    return U @ Vt


def _anisotropic_matrix(src_centered: f32Array, dst_centered: f32Array) -> f32Array:
    # Solve both ridge-regularized least-squares problems exactly: scales along the
    # template's axes then rotation (M = D R), or rotation then scales along the
    # image's axes (M = R D). With row vectors the objective is
    # tr(M^T S M) - 2 tr(M^T B) + const. Both solvers allow negative scales, so
    # either candidate may be mirrored. Prefer an orientation-preserving candidate,
    # then the lower objective; if both are mirrored, `fit` reports an infinite
    # loss. Neither solver looks for a proper alternative to a mirrored optimum.
    src, dst = src_centered.astype(np.float64), dst_centered.astype(np.float64)
    S = src.swapaxes(-2, -1) @ src + _CONDITIONING_RIDGE * np.eye(2)
    B = src.swapaxes(-2, -1) @ dst

    candidates = np.stack([_scale_then_rotate(S, B), _rotate_then_scale(S, B)])
    quadratic = np.einsum("...ji,...jk,...ki->...", candidates, S, candidates)
    errors = quadratic - 2 * np.einsum("...ji,...ji->...", candidates, B)
    proper = np.linalg.det(candidates) > 0

    tie = proper[0] == proper[1]
    use_first = (proper[0] > proper[1]) | (tie & (errors[0] <= errors[1]))
    best = np.where(use_first[..., None, None], candidates[0], candidates[1])
    return best.astype(np.float32)


def _scale_then_rotate(
    S: NDArray[np.float64], B: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Least-squares M = D R (orthogonal rows), in closed form.

    Rotations preserve length, so |x D R - y| = |x D - y R^T|. For a fixed R each scale
    is a 1-D least-squares fit, which leaves a quadratic form in (cos, sin) to maximize:
    the top eigenvector of a 2x2 matrix.
    """
    variances = np.diagonal(S, axis1=-2, axis2=-1)
    # Row i holds the (cos, sin) coefficients of axis i's covariance with y R^T.
    rows = np.stack(
        [B[..., 0, :], np.stack([B[..., 1, 1], -B[..., 1, 0]], axis=-1)], axis=-2
    )
    Q = rows.swapaxes(-2, -1) @ (rows / variances[..., None])

    cos_sin = np.linalg.eigh(Q)[1][..., :, -1]
    c, s = np.unstack(cos_sin, axis=-1)
    R = np.stack([np.stack([c, s], axis=-1), np.stack([-s, c], axis=-1)], axis=-2)
    scales = (rows @ cos_sin[..., None]) / variances[..., None]
    return scales * R


def _rotate_then_scale(
    S: NDArray[np.float64], B: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Least-squares M = R D (orthogonal columns m1, m2), by bisection.

    With Lagrange multiplier mu for m1 . m2 = 0, define p = m1 + m2 and q = m1 - m2.
    Stationarity gives (S + mu I) p = b1 + b2 and (S - mu I) q = b1 - b2,
    and the constraint becomes |p| = |q|. For |mu| <= the smallest eigenvalue of S the
    Lagrangian is convex and the constraint gap |p|^2 - |q|^2 decreases in mu,
    so its root there is the global optimum.
    """
    eigenvalues, U = np.linalg.eigh(S)

    def solve(
        rhs: NDArray[np.float64], shift: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        # (S + shift I)^-1 rhs in S's eigenbasis. A singular component is left at 0 and
        # set from the constraint below.
        diagonal = eigenvalues + shift[..., None]
        return np.divide(rhs, diagonal, out=np.zeros_like(rhs), where=diagonal != 0)

    a = (U.swapaxes(-2, -1) @ (B[..., :, 0] + B[..., :, 1])[..., None])[..., 0]
    c = (U.swapaxes(-2, -1) @ (B[..., :, 0] - B[..., :, 1])[..., None])[..., 0]

    lo, hi = -eigenvalues[..., 0], eigenvalues[..., 0]
    # float64 bisection reaches machine precision well within 64 halvings.
    for _ in range(64):
        mu = (lo + hi) / 2
        positive = (solve(a, mu) ** 2 - solve(c, -mu) ** 2).sum(axis=-1) > 0
        lo, hi = np.where(positive, mu, lo), np.where(positive, hi, mu)

    # Along S's weakest axis, the solve for q (mu >= 0) or p (mu < 0) divides by nearly
    # zero, and in the hard case (no right-hand side along that axis) that component is
    # undetermined. Take it from |p| = |q| instead: at an interior root this gives the
    # same value, and in the hard case the right one. Evaluate at the bracket end where
    # the other vector is longer, lo (|p| > |q|) for q and hi (|q| >= |p|) for p,
    # so the component's squared length stays nonnegative despite rounding in mu.
    upper = lo + hi >= 0
    mu = np.where(upper, lo, hi)
    p, q = solve(a, mu), solve(c, -mu)
    q0 = np.copysign(
        np.sqrt(np.maximum((p**2).sum(axis=-1) - q[..., 1] ** 2, 0)), c[..., 0]
    )
    p0 = np.copysign(
        np.sqrt(np.maximum((q**2).sum(axis=-1) - p[..., 1] ** 2, 0)), a[..., 0]
    )
    q[..., 0] = np.where(upper, q0, q[..., 0])
    p[..., 0] = np.where(upper, p[..., 0], p0)

    p, q = (U @ p[..., None])[..., 0], (U @ q[..., None])[..., 0]
    return np.stack([p + q, p - q], axis=-1) / 2


@dataclass(kw_only=True)
class BernsteinTransform(_LinearTransform):
    """Bernstein polynomial transform of degree 1 or higher, stable on [0,1]^2."""

    degrees: int = 2
    reg: float = 0.005

    @property
    def min_samples(self) -> int:
        if self.degrees < 1:
            raise ValueError("Bernstein degrees must be at least 1")
        return (self.degrees + 1) ** 2

    def _expand(self, X: f32Array) -> f32Array:
        return _tensor_design(X, self.degrees, _bernstein_basis)

    def _estimate(self, A: f32Array, Y: f32Array, weights: f32Array) -> f32Array:
        return _regularized_lstsq(A, Y, weights, self.reg, self._projector())

    def _estimate_sample(self, A: f32Array, Y: f32Array) -> f32Array:
        return _sample_lstsq(A, Y)

    def _penalty(self, T: f32Array) -> f32Array:
        return self.reg * _quadratic_penalty(T, self._projector())

    def _projector(self) -> f32Array:
        # Bernstein bases reproduce linear maps: the identity's control points are the
        # uniform grid (i/d, j/d).
        grid = _bernstein_grid(self.degrees)
        return _non_similarity_projector(identity=grid, translation=np.ones(len(grid)))

    def warp(self, image: u8Array, template_shape: tuple[int, int]) -> u8Array:
        return _remap(
            image,
            _tensor_maps(self.matrix_, self.degrees, template_shape, _bernstein_basis),
        )


@dataclass(kw_only=True)
class _RationalPolynomialTransform(Transform):
    """Tensor-product polynomial numerator divided by an affine depth.

    `matrix_[:-1]` holds numerator coefficients in y-major order; the final
    row holds p,q for depth 1 + px + qy. `reg` penalizes non-affine terms
    and the two depth slopes. Depth must be positive over the unit square.
    """

    degrees: int = 2
    reg: float = 0.005

    @property
    def min_samples(self) -> int:
        if self.degrees < 1:
            raise ValueError("Polynomial degrees must be at least 1")
        return (self.degrees + 1) ** 2 + 1

    @staticmethod
    @abstractmethod
    def _basis(t: f32Array, degrees: int) -> f32Array: ...

    @abstractmethod
    def _identity(self) -> NDArray[np.float64]: ...

    @abstractmethod
    def _projector(self) -> NDArray[np.float64]: ...

    def _expand(self, X: f32Array) -> f32Array:
        return np.concatenate(
            [_tensor_design(X, self.degrees, self._basis), X], axis=-1
        )

    def _estimate_sample(self, A: f32Array, Y: f32Array) -> f32Array:
        return self._solve(A, Y, np.ones(Y.shape[:-1], dtype=np.float32), reg=0.0)

    def _estimate(self, A: f32Array, Y: f32Array, weights: f32Array) -> f32Array:
        return self._solve(A, Y, weights, reg=self.reg)

    def _refine(
        self, A: f32Array, Y: f32Array, weights: f32Array, T: f32Array
    ) -> f32Array:
        # Gauss-Newton for geometric residuals. With f = current predictions,
        # w = current depths, the linearized equation for new C,d is
        # B C - f (X d) = f + w (Y - f), with both sides divided by w.
        depth = 1 + A[:, -2:] @ T[-1]
        pred = self._apply(A, T)
        return self._solve(
            A,
            pred + depth[:, None] * (Y - pred),
            weights / depth**2,
            reg=self.reg,
            predicted=pred,
        )

    def _solve(
        self,
        A: f32Array,
        target: f32Array,
        weights: f32Array,
        *,
        reg: float,
        predicted: f32Array | None = None,
    ) -> f32Array:
        # Cross-multiply B C / (1 + X d) = Y. Both output coordinates share
        # the last two unknowns d, so stack their equations in point order.
        if predicted is None:
            predicted = target
        B, X = A[..., :-2].astype(np.float64), A[..., -2:].astype(np.float64)
        n = B.shape[-1]
        rows = np.zeros((*X.shape, 2 * n + 2))
        rows[..., 0, :-2:2] = rows[..., 1, 1:-2:2] = B
        rows[..., -2:] = -predicted[..., None] * X[..., None, :]
        design = rows.reshape(*A.shape[:-2], -1, 2 * n + 2)
        AtW = design.swapaxes(-1, -2) * weights.repeat(2, axis=-1)[..., None, :]
        lhs = AtW @ design

        # Center the conditioning ridge on the identity. Minimizing the norm
        # of the raw control points instead can give identity a spurious pole.
        lhs += _CONDITIONING_RIDGE * np.eye(2 * n + 2)
        if reg:
            lhs[..., :-2, :-2] += reg * np.kron(self._projector(), np.eye(2))
            lhs[..., -2:, -2:] += reg * np.eye(2)
        rhs = AtW @ target.reshape(*target.shape[:-2], -1, 1)
        rhs[..., :-2, 0] += _CONDITIONING_RIDGE * self._identity().ravel()
        sol = np.linalg.solve(lhs, rhs)
        return sol.reshape(*A.shape[:-2], n + 1, 2).astype(np.float32)

    def _penalty(self, T: f32Array) -> f32Array:
        bend = self._projector() @ T[..., :-1, :]
        depth = T[..., -1, :]
        penalty = self.reg * ((bend**2).sum(axis=(-2, -1)) + (depth**2).sum(axis=-1))
        # Minimum of the affine depth over [0,1]². Reject poles during scoring,
        # before a bad candidate can displace a valid one.
        return np.where(
            1 + np.minimum(depth, 0).sum(axis=-1) > 0, penalty, np.inf
        ).astype(np.float32)

    @staticmethod
    def _apply(A: f32Array, T: f32Array) -> f32Array:
        depth = 1 + A[..., -2:] @ T[..., -1, :, None]
        return (A[..., :-2] @ T[..., :-1, :]) / depth

    @staticmethod
    def _squared_residuals(A: f32Array, T: f32Array, Y: f32Array) -> f32Array:
        # Pack the x, y and depth coefficients for a single product over all samples.
        coeff = np.zeros((*T.shape[:-2], A.shape[-1], 3), dtype=np.float32)
        coeff[..., :-2, :2] = T[..., :-1, :]
        coeff[..., -2:, 2] = T[..., -1, :]
        x, y, z = np.einsum("nj,...jc->c...n", A, coeff, optimize=True)
        w = 1 + z
        w = np.where(w == 0, np.finfo(w.dtype).eps, w)
        return cast(f32Array, (x / w - Y[:, 0]) ** 2 + (y / w - Y[:, 1]) ** 2)

    def warp(self, image: u8Array, template_shape: tuple[int, int]) -> u8Array:
        maps = _tensor_maps(
            self.matrix_[:-1], self.degrees, template_shape, self._basis
        )
        p, q = self.matrix_[-1] / max(template_shape)
        height, width = template_shape
        depth = (
            1
            + p * np.arange(width, dtype=np.float32)
            + q * np.arange(height, dtype=np.float32)[:, None]
        )
        return _remap(image, maps / depth)


def _bernstein_grid(degrees: int) -> NDArray[np.float64]:
    steps = np.linspace(0, 1, degrees + 1)
    return np.stack(np.meshgrid(steps, steps), axis=-1).reshape(-1, 2)


def _tensor_design(
    X: f32Array, degrees: int, basis: Callable[[f32Array, int], f32Array]
) -> f32Array:
    Bx = basis(X[..., 0], degrees)
    By = basis(X[..., 1], degrees)
    return (By[..., :, None] * Bx[..., None, :]).reshape(*X.shape[:-1], -1)


def _tensor_maps(
    coefficients: f32Array,
    degrees: int,
    template_shape: tuple[int, int],
    basis: Callable[[f32Array, int], f32Array],
) -> f32Array:
    height, width = template_shape
    template_max_size = np.float32(max(template_shape))
    By = basis(np.arange(height, dtype=np.float32) / template_max_size, degrees)
    Bx = basis(np.arange(width, dtype=np.float32) / template_max_size, degrees)
    # The basis is a tensor product (rows of T ordered y-major), so each coordinate
    # map is By @ T_c @ Bx.T.
    n = degrees + 1
    T = coefficients.reshape(n, n, 2).transpose(2, 0, 1)
    return cast(f32Array, By @ T @ Bx.T)


def _bernstein_basis(t: f32Array, degrees: int) -> f32Array:
    """Evaluate the `degrees + 1` Bernstein basis polynomials at t, on a new axis."""
    k = np.arange(degrees + 1)
    binomials = np.array([math.comb(degrees, i) for i in k], dtype=np.float32)
    t = t[..., None]
    return (binomials * t**k * (1 - t) ** (degrees - k)).astype(np.float32)


class RationalBernsteinTransform(_RationalPolynomialTransform):
    """Bernstein control points divided by a jointly fitted affine depth."""

    _basis = staticmethod(_bernstein_basis)

    def _identity(self) -> NDArray[np.float64]:
        return _bernstein_grid(self.degrees)

    def _projector(self) -> NDArray[np.float64]:
        grid = self._identity()
        affine = np.column_stack([grid, np.ones(len(grid))])
        return np.eye(len(grid)) - affine @ np.linalg.pinv(affine)


class RationalLegendreTransform(_RationalPolynomialTransform):
    """Orthonormal shifted Legendre numerator with jointly fitted affine depth."""

    @staticmethod
    def _basis(t: f32Array, degrees: int) -> f32Array:
        # sqrt(2k+1) gives P_k(2t-1) unit L2 norm on [0, 1].
        values = np.polynomial.legendre.legvander(2 * t - 1, degrees)
        return (values * np.sqrt(2 * np.arange(degrees + 1) + 1)).astype(np.float32)

    def _identity(self) -> NDArray[np.float64]:
        # t = 1/2 + P₁(t)/(2√3) in this basis. Rows 1 and n are x and y.
        n = self.degrees + 1
        coefficients = np.zeros((n * n, 2))
        coefficients[0] = 0.5
        coefficients[1, 0] = coefficients[n, 1] = 0.5 / math.sqrt(3)
        return coefficients

    def _projector(self) -> NDArray[np.float64]:
        # Only the constant and the two first-order terms are affine.
        n = self.degrees + 1
        mask = np.ones(n * n)
        mask[[0, 1, n]] = 0
        return np.diag(mask)


def _remap(image: u8Array, maps: NDArray[np.floating]) -> u8Array:
    """Sample `image` at `maps`: (x, y) coordinates normalized by its longest side."""
    maps = maps * np.float32(max(image.shape[:2]))
    return cast(
        u8Array, cv2.remap(image, maps[0], maps[1], interpolation=cv2.INTER_LINEAR)
    )


@dataclass(kw_only=True)
class PerspectiveTransform(Transform):
    """8-DOF homography. `matrix_` is the transposed, normalized homography.

    `reg` affects hypothesis scoring and IRLS step acceptance, not the DLT solve.
    """

    reg: float = 0.005

    @property
    def min_samples(self) -> int:
        return 4

    def _expand(self, X: f32Array) -> f32Array:
        return np.pad(X, [(0, 0)] * (X.ndim - 1) + [(0, 1)], constant_values=1)

    def _estimate(self, A: f32Array, Y: f32Array, weights: f32Array) -> f32Array:
        # Only the DLT solve needs target-dependent rows. Sampling and scoring
        # work directly with homogeneous source points.
        rows = np.zeros((*A.shape[:-1], 2, 9), dtype=A.dtype)
        rows[..., 0, :3] = rows[..., 1, 3:6] = A
        rows[..., 6:] = -Y[..., None] * A[..., None, :]
        WA = (rows * np.sqrt(weights)[..., None, None]).reshape(*A.shape[:-2], -1, 9)
        # The reduced SVD skips the large unused U, but a 4-point sample's 8 rows only
        # give its null vector in full.
        _, _, Vh = np.linalg.svd(WA, full_matrices=WA.shape[-2] < 9)
        H = Vh[..., -1, :].reshape(*A.shape[:-2], 3, 3)
        H /= H[..., -1:, -1:]
        return H.swapaxes(-2, -1)

    def _estimate_sample(self, A: f32Array, Y: f32Array) -> f32Array:
        # A 4-point sample determines H exactly, so skip the per-sample SVD (numpy's
        # batched SVD is slow for tiny matrices): map the projective basis onto each
        # point set in closed form and compose. Degenerate samples come out non-finite.
        with np.errstate(divide="ignore", invalid="ignore"):
            H = _from_basis(Y) @ _adjugate(_from_basis(A[..., :2]))
            H /= H[..., -1:, -1:]
        return H.swapaxes(-2, -1).astype(np.float32)

    @staticmethod
    def _apply(A: f32Array, T: f32Array) -> f32Array:
        Y_hat = A @ T
        w = Y_hat[..., -1:]
        w = np.where(w == 0, np.finfo(w.dtype).eps, w)
        return (Y_hat[..., :-1] / w).astype(np.float32)

    @staticmethod
    def _squared_residuals(A: f32Array, T: f32Array, Y: f32Array) -> f32Array:
        # One matrix product for every hypothesis, unpacked into separate x/y/w planes
        # (faster than batched matmul with interleaved output).
        x, y, w = np.einsum("nj,...jc->c...n", A, T, optimize=True)
        w = np.where(w == 0, np.finfo(w.dtype).eps, w)
        return cast(f32Array, (x / w - Y[:, 0]) ** 2 + (y / w - Y[:, 1]) ** 2)

    def _preserves_orientation(self, X: f32Array, T: f32Array) -> bool:
        # The Jacobian determinant is det(H) / w**3 for projective depth w,
        # which is affine in the point. So it is positive over the bounding box exactly
        # when w has the sign of det(H) at the box's corners.
        (x0, y0), (x1, y1) = X.min(axis=0), X.max(axis=0)
        corners = np.array(
            [[x0, y0, 1], [x1, y0, 1], [x0, y1, 1], [x1, y1, 1]], dtype=np.float32
        )
        return bool(np.all(corners @ T[:, 2] * np.linalg.det(T) > 0))

    def _penalty(self, T: f32Array) -> f32Array:
        # T is H transposed (normalized so H[2, 2] = 1): T[:2, :2] is the linear part,
        # T[:2, 2] the perspective terms.
        M = T[..., :2, :2]
        shear_and_stretch = (
            (M[..., 0, 0] - M[..., 1, 1]) ** 2 + (M[..., 0, 1] + M[..., 1, 0]) ** 2
        ) / 2
        return cast(
            f32Array, self.reg * (shear_and_stretch + (T[..., :2, 2] ** 2).sum(axis=-1))
        )

    def warp(self, image: u8Array, template_shape: tuple[int, int]) -> u8Array:
        T = self.matrix_.copy()
        image_max_size = max(image.shape[:2])
        template_max_size = max(template_shape)
        T[:2, :2] *= image_max_size / template_max_size
        T[2, :2] *= image_max_size
        T[:2, 2] /= template_max_size
        return cast(
            u8Array,
            cv2.warpPerspective(
                image,
                T.T,
                dsize=template_shape[::-1],
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            ),
        )


def _from_basis(P: f32Array) -> NDArray[np.float64]:
    """Homography mapping e1, e2, e3 and (1, 1, 1) onto the four points P[..., 4, 2].

    Its columns are p1, p2, p3 (homogeneous), scaled to sum to p4. The scales solve a
    3x3 system; the adjugate gives them up to a common factor, which H can absorb.
    """
    points = np.concatenate([P, np.ones_like(P[..., :1])], axis=-1).astype(np.float64)
    M = points[..., :3, :].swapaxes(-2, -1)
    scales = _adjugate(M) @ points[..., 3, :, None]
    return M * scales.swapaxes(-2, -1)


def _adjugate(M: NDArray[np.float64]) -> NDArray[np.float64]:
    """Adjugate of each 3x3 matrix: its inverse times its determinant."""
    c0, c1, c2 = np.unstack(M, axis=-1)
    return np.stack([np.cross(c1, c2), np.cross(c2, c0), np.cross(c0, c1)], axis=-2)
