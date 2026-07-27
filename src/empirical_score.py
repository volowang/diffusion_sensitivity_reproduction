"""Closed form Gaussian-smoothed empirical score and sensitivities.

This module intentionally avoids third-party numerical packages so the project
can run in a fresh Python environment.
"""

import math
from typing import Iterable, List, Sequence, Tuple

Vector = List[float]


def add(a: Sequence[float], b: Sequence[float]) -> Vector:
    return [x + y for x, y in zip(a, b)]


def sub(a: Sequence[float], b: Sequence[float]) -> Vector:
    return [x - y for x, y in zip(a, b)]


def scale(a: Sequence[float], c: float) -> Vector:
    return [c * x for x in a]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def norm(a: Sequence[float]) -> float:
    return math.sqrt(dot(a, a))


def squared_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def mean_vector(vectors: Iterable[Sequence[float]]) -> Vector:
    vectors = list(vectors)
    if not vectors:
        raise ValueError("mean_vector needs at least one vector")
    dim = len(vectors[0])
    out = [0.0] * dim
    for vec in vectors:
        for j, value in enumerate(vec):
            out[j] += value
    return [value / len(vectors) for value in out]


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) != len(y) or not x:
        return 0.0
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    vx = sum((v - mx) ** 2 for v in x)
    vy = sum((v - my) ** 2 for v in y)
    if vx <= 1e-15 or vy <= 1e-15:
        return 0.0
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return cov / math.sqrt(vx * vy)


class EmpiricalGaussianScore:
    """Score of a Gaussian-smoothed empirical distribution."""

    def __init__(
        self,
        points: Sequence[Sequence[float]],
        weights: Sequence[float] = None,
        sigma: float = 0.45,
    ) -> None:
        if not points:
            raise ValueError("points cannot be empty")
        self.points = [list(p) for p in points]
        self.dim = len(self.points[0])
        self.sigma = float(sigma)
        if weights is None:
            weights = [1.0 / len(points)] * len(points)
        total = sum(weights)
        if total <= 0.0:
            raise ValueError("weights must have positive sum")
        self.weights = [float(w) / total for w in weights]

    def kernel(self, y: Sequence[float], idx: int) -> float:
        d2 = squared_distance(y, self.points[idx])
        return math.exp(-0.5 * d2 / (self.sigma ** 2))

    def responsibilities(self, y: Sequence[float]) -> Vector:
        raw = [w * self.kernel(y, i) for i, w in enumerate(self.weights)]
        total = sum(raw)
        if total <= 1e-300:
            # If y is very far from all points, fall back to nearest point.
            nearest = min(range(len(self.points)), key=lambda i: squared_distance(y, self.points[i]))
            out = [0.0] * len(self.points)
            out[nearest] = 1.0
            return out
        return [v / total for v in raw]

    def score(self, y: Sequence[float]) -> Vector:
        resp = self.responsibilities(y)
        inv_var = 1.0 / (self.sigma ** 2)
        out = [0.0] * self.dim
        for r, x in zip(resp, self.points):
            for j in range(self.dim):
                out[j] += r * (x[j] - y[j]) * inv_var
        return out

    def weight_sensitivity(self, y: Sequence[float], idx: int) -> Vector:
        """Derivative of score with respect to the unnormalized weight w_idx."""
        kernels = [self.kernel(y, i) for i in range(len(self.points))]
        denom = sum(w * k for w, k in zip(self.weights, kernels))
        if denom <= 1e-300:
            return [0.0] * self.dim
        coeff = kernels[idx] / denom
        component_score = scale(sub(self.points[idx], y), 1.0 / (self.sigma ** 2))
        return scale(sub(component_score, self.score(y)), coeff)

    def with_reweighted_point(self, idx: int, multiplier: float) -> "EmpiricalGaussianScore":
        weights = list(self.weights)
        weights[idx] *= multiplier
        return EmpiricalGaussianScore(self.points, weights, self.sigma)

    def with_perturbed_point(self, idx: int, delta: Sequence[float]) -> "EmpiricalGaussianScore":
        points = [list(p) for p in self.points]
        points[idx] = add(points[idx], delta)
        return EmpiricalGaussianScore(points, self.weights, self.sigma)


def predict_reweighted_score(
    model: EmpiricalGaussianScore,
    y: Sequence[float],
    idx: int,
    multiplier: float,
) -> Vector:
    """First order prediction for a normalized reweighting intervention."""
    old_weight = model.weights[idx]
    unnormalized_delta = old_weight * (multiplier - 1.0)
    return add(model.score(y), scale(model.weight_sensitivity(y, idx), unnormalized_delta))


def denoise_path(
    model: EmpiricalGaussianScore,
    start: Sequence[float],
    steps: int = 28,
    step_size: float = 0.045,
) -> List[Vector]:
    """A simple deterministic score ascent path used for visualization."""
    y = list(start)
    path = [list(y)]
    for _ in range(steps):
        y = add(y, scale(model.score(y), step_size))
        path.append(list(y))
    return path


def denoise_path_with_sensitivity_prediction(
    model: EmpiricalGaussianScore,
    start: Sequence[float],
    idx: int,
    multiplier: float,
    steps: int = 28,
    step_size: float = 0.045,
) -> List[Vector]:
    y = list(start)
    path = [list(y)]
    for _ in range(steps):
        predicted_score = predict_reweighted_score(model, y, idx, multiplier)
        y = add(y, scale(predicted_score, step_size))
        path.append(list(y))
    return path


def summarize_vector_prediction(actual: Sequence[Vector], predicted: Sequence[Vector]) -> dict:
    actual_norms = [norm(v) for v in actual]
    predicted_norms = [norm(v) for v in predicted]
    residual = [norm(sub(a, p)) for a, p in zip(actual, predicted)]
    denom = sum(actual_norms) + 1e-12
    return {
        "mean_actual_norm": sum(actual_norms) / len(actual_norms),
        "mean_predicted_norm": sum(predicted_norms) / len(predicted_norms),
        "mean_residual_norm": sum(residual) / len(residual),
        "relative_l1_error": sum(residual) / denom,
        "norm_correlation": pearson(actual_norms, predicted_norms),
    }
