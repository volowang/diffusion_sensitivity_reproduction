import json
import math
import os
import random
from typing import List, Sequence, Tuple

from empirical_score import (
    EmpiricalGaussianScore,
    denoise_path,
    denoise_path_with_sensitivity_prediction,
    norm,
    predict_reweighted_score,
    squared_distance,
    sub,
    summarize_vector_prediction,
)
from svg_utils import circle, gray, heat_color, line, polyline, rect, text, write_svg


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "outputs")


def make_toy_points(seed: int = 7) -> List[List[float]]:
    rng = random.Random(seed)
    centers = [(-1.4, -0.8), (0.9, -0.4), (0.25, 1.25)]
    points: List[List[float]] = []
    for cx, cy in centers:
        for _ in range(12):
            points.append([rng.gauss(cx, 0.22), rng.gauss(cy, 0.22)])
    # Add one intentionally influential outlier.
    points.append([1.9, 1.45])
    return points


def to_canvas(p: Sequence[float], width: int = 720, height: int = 520) -> Tuple[float, float]:
    x = 65 + (p[0] + 2.4) / 5.0 * (width - 130)
    y = height - (55 + (p[1] + 1.75) / 4.0 * (height - 110))
    return x, y


def toy_experiment() -> dict:
    points = make_toy_points()
    idx = len(points) - 1
    multiplier = 0.35
    model = EmpiricalGaussianScore(points, sigma=0.48)
    actual_model = model.with_reweighted_point(idx, multiplier)

    grid = []
    for ix in range(22):
        for iy in range(18):
            grid.append([-2.1 + ix * 0.21, -1.45 + iy * 0.19])

    actual_delta = []
    predicted_delta = []
    for y in grid:
        actual_delta.append(sub(actual_model.score(y), model.score(y)))
        predicted_delta.append(sub(predict_reweighted_score(model, y, idx, multiplier), model.score(y)))

    metrics = summarize_vector_prediction(actual_delta, predicted_delta)

    starts = [[1.9, -1.55], [-2.0, 1.55], [1.65, 1.75], [-1.9, -1.55]]
    path_errors = []
    body = [text(24, 28, "Toy 2D score change after downweighting one training point", 16)]
    body.append(text(24, 50, "blue: predicted score change, red: actual score change", 12, "#555"))

    for p in points:
        x, y = to_canvas(p)
        body.append(circle(x, y, 3.4, "#222"))
    tx, ty = to_canvas(points[idx])
    body.append(circle(tx, ty, 6.4, "#f39c12", "#111"))

    for y, a, p in zip(grid[::5], actual_delta[::5], predicted_delta[::5]):
        x0, y0 = to_canvas(y)
        scale = 10.0
        body.append(line(x0, y0, x0 + p[0] * scale, y0 - p[1] * scale, "#2b6cb0", 1.2))
        body.append(line(x0, y0, x0 + a[0] * scale, y0 - a[1] * scale, "#c53030", 1.2))

    write_svg(os.path.join(OUT, "toy_score_change.svg"), 720, 520, body)

    body = [text(24, 28, "Denoising paths from the same starts", 16)]
    body.append(text(24, 50, "black: original, red: actual reweighted, blue: sensitivity predicted", 12, "#555"))
    for p in points:
        x, y = to_canvas(p)
        body.append(circle(x, y, 3.0, "#555"))
    body.append(circle(tx, ty, 6.4, "#f39c12", "#111"))

    for start in starts:
        base_path = denoise_path(model, start)
        actual_path = denoise_path(actual_model, start)
        pred_path = denoise_path_with_sensitivity_prediction(model, start, idx, multiplier)
        path_errors.append(math.sqrt(squared_distance(actual_path[-1], pred_path[-1])))
        body.append(polyline([to_canvas(p) for p in base_path], "#111", 2.0))
        body.append(polyline([to_canvas(p) for p in actual_path], "#c53030", 2.0))
        body.append(polyline([to_canvas(p) for p in pred_path], "#2b6cb0", 2.0))

    write_svg(os.path.join(OUT, "toy_paths.svg"), 720, 520, body)
    metrics["mean_final_path_error"] = sum(path_errors) / len(path_errors)
    return metrics


def blank_image() -> List[float]:
    return [0.0] * 64


def set_pixel(img: List[float], r: int, c: int, value: float = 1.0) -> None:
    if 0 <= r < 8 and 0 <= c < 8:
        img[r * 8 + c] = value


def make_shape(kind: str) -> List[float]:
    img = blank_image()
    if kind == "vertical":
        for r in range(8):
            set_pixel(img, r, 3)
            set_pixel(img, r, 4, 0.65)
    elif kind == "horizontal":
        for c in range(8):
            set_pixel(img, 3, c)
            set_pixel(img, 4, c, 0.65)
    elif kind == "cross":
        for r in range(8):
            set_pixel(img, r, 3)
        for c in range(8):
            set_pixel(img, 3, c)
    elif kind == "diag":
        for i in range(8):
            set_pixel(img, i, i)
            set_pixel(img, i, min(7, i + 1), 0.45)
    elif kind == "box":
        for i in range(1, 7):
            set_pixel(img, 1, i)
            set_pixel(img, 6, i)
            set_pixel(img, i, 1)
            set_pixel(img, i, 6)
    elif kind == "corner":
        for i in range(5):
            set_pixel(img, 1 + i, 1)
            set_pixel(img, 5, 1 + i)
    return img


def noisy(img: Sequence[float], rng: random.Random, noise: float) -> List[float]:
    return [min(1.0, max(0.0, v + rng.gauss(0.0, noise))) for v in img]


def draw_image(body: List[str], img: Sequence[float], x: float, y: float, cell: float, label: str) -> None:
    body.append(text(x, y - 8, label, 12))
    for r in range(8):
        for c in range(8):
            body.append(rect(x + c * cell, y + r * cell, cell, cell, gray(img[r * 8 + c]), "#ddd"))


def draw_heat(body: List[str], values: Sequence[float], x: float, y: float, cell: float, label: str) -> None:
    max_abs = max(max(abs(v) for v in values), 1e-9)
    body.append(text(x, y - 8, label, 12))
    for r in range(8):
        for c in range(8):
            body.append(rect(x + c * cell, y + r * cell, cell, cell, heat_color(values[r * 8 + c] / max_abs), "#ddd"))


def image_experiment() -> dict:
    rng = random.Random(12)
    kinds = ["vertical", "horizontal", "cross", "diag", "box", "corner"]
    clean = [make_shape(k) for k in kinds]
    points = []
    for img in clean:
        points.append(noisy(img, rng, 0.06))
        points.append(noisy(img, rng, 0.08))
    idx = 3
    multiplier = 0.25

    model = EmpiricalGaussianScore(points, sigma=1.15)
    actual_model = model.with_reweighted_point(idx, multiplier)

    queries = []
    for img in clean:
        for _ in range(4):
            queries.append(noisy(img, rng, 0.25))

    actual_delta = []
    predicted_delta = []
    for y in queries:
        actual_delta.append(sub(actual_model.score(y), model.score(y)))
        predicted_delta.append(sub(predict_reweighted_score(model, y, idx, multiplier), model.score(y)))

    metrics = summarize_vector_prediction(actual_delta, predicted_delta)

    # Pick the query whose actual change is largest for visualization.
    best = max(range(len(queries)), key=lambda i: norm(actual_delta[i]))
    body: List[str] = [text(24, 28, "8x8 image-like sensitivity experiment", 16)]
    body.append(text(24, 50, "red means positive score change, blue means negative score change", 12, "#555"))
    draw_image(body, points[idx], 36, 86, 18, "downweighted training image")
    draw_image(body, queries[best], 230, 86, 18, "noisy query")
    draw_heat(body, actual_delta[best], 424, 86, 18, "actual score change")
    draw_heat(body, predicted_delta[best], 618, 86, 18, "predicted score change")
    body.append(text(36, 272, f"norm correlation across queries: {metrics['norm_correlation']:.3f}", 13, "#333"))
    body.append(text(36, 294, f"relative L1 error across queries: {metrics['relative_l1_error']:.3f}", 13, "#333"))
    write_svg(os.path.join(OUT, "image_sensitivity.svg"), 800, 340, body)
    return metrics


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    metrics = {
        "toy": toy_experiment(),
        "image_like": image_experiment(),
    }
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
