"""Bayesian optimization of training settings: the reference for the phone's model/optimize.js.

A Gaussian process is fitted to the trials so far and the next trial is the candidate with the largest
expected improvement. Everything is fixed by the trials themselves, so a stopped search repeats itself.
"""

from __future__ import annotations

from itertools import product
import math

LENGTHS = (0.15, 0.3, 0.6, 1.2)
# Of the spread of the trials' errors. Small: a trial repeated gives the same answer, but neighbours jump a little.
NOISES = (0.01, 0.1, 0.4)
TIE = 1e-9


def places(dims: list[dict]) -> list[list[float]]:
    """Each setting's values on a scale from 0 to 1. ``log``: doubling counts the same everywhere."""
    out = []
    for dim in dims:
        at = [math.log(value) if dim["log"] else float(value) for value in dim["values"]]
        span = at[-1] - at[0]
        out.append([(value - at[0]) / span if span else 0.0 for value in at])
    return out


def halton(index: int, base: int) -> float:
    found, part = 0.0, 1.0
    while index:
        part /= base
        found += part * (index % base)
        index //= base
    return found


def start(dims: list[dict], given: list[list[int]], count: int) -> list[list[int]]:
    """The given points, then others spread over the whole range. A point is an index into each setting's values."""
    points = []
    for point in given:
        if point not in points:
            points.append(list(point))
    total, index = math.prod(len(dim["values"]) for dim in dims), 0
    while len(points) < min(count, total) and index < 1000:
        index += 1
        point = []
        for base, place in zip((2, 3, 5, 7), places(dims)):
            wanted = halton(index, base)
            point.append(min(range(len(place)), key=lambda i: (abs(place[i] - wanted), i)))
        if point not in points:
            points.append(point)
    return points


def _kernel(a, b, lengths) -> float:
    """Matern 5/2."""
    far = math.sqrt(5 * sum(((x - y) / length) ** 2 for x, y, length in zip(a, b, lengths)))
    return (1 + far + far * far / 3) * math.exp(-far)


def _triangle(matrix: list[list[float]]) -> list[list[float]]:
    size = len(matrix)
    low = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(i + 1):
            left = matrix[i][j] - sum(low[i][k] * low[j][k] for k in range(j))
            low[i][j] = math.sqrt(left) if i == j else left / low[j][j]
    return low


def _forward(low, values) -> list[float]:
    out = []
    for i, value in enumerate(values):
        out.append((value - sum(low[i][k] * out[k] for k in range(i))) / low[i][i])
    return out


def normal_below(z: float) -> float:
    """Abramowitz and Stegun 26.2.17, the same on the phone."""
    t = 1 / (1 + 0.2316419 * abs(z))
    tail = math.exp(-z * z / 2) / math.sqrt(2 * math.pi) * t * (
        0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))
    )
    return 1 - tail if z >= 0 else tail


def fit(x: list[list[float]], y: list[float]) -> dict:
    """The lengths and noise under which the trials are likeliest."""
    centre = sum(y) / len(y)
    spread = math.sqrt(sum((value - centre) ** 2 for value in y) / len(y)) or 1.0
    scaled, best = [(value - centre) / spread for value in y], None
    for lengths in product(LENGTHS, repeat=len(x[0])):
        for noise in NOISES:
            low = _triangle([[_kernel(a, b, lengths) + (noise if i == j else 0.0) for j, b in enumerate(x)] for i, a in enumerate(x)])
            white = _forward(low, scaled)
            likely = -sum(v * v for v in white) / 2 - sum(math.log(low[i][i]) for i in range(len(x)))
            if best is None or likely > best["likely"] + TIE:
                best = {"likely": likely, "lengths": lengths, "low": low, "white": white}
    return {**best, "centre": centre, "spread": spread, "x": x}


def predict(model: dict, point: list[float]) -> tuple[float, float]:
    """Expected error of a setting, and how unsure that is."""
    across = _forward(model["low"], [_kernel(a, point, model["lengths"]) for a in model["x"]])
    middle = sum(a * b for a, b in zip(across, model["white"]))
    return model["centre"] + model["spread"] * middle, model["spread"] * math.sqrt(max(1 - sum(a * a for a in across), 0.0))


def suggest(dims: list[dict], points: list[list[int]], errors: list[float]) -> list[int] | None:
    """The untried candidate with the largest expected improvement; None when all have been tried."""
    at, tried = places(dims), {tuple(point) for point in points}
    model = fit([[at[d][i] for d, i in enumerate(point)] for point in points], errors)
    # Improvement over the best the process believes in, as a single lucky trial isn't the best.
    lowest = min(predict(model, x)[0] for x in model["x"])
    best, most = None, -math.inf
    for point in product(*(range(len(dim["values"])) for dim in dims)):
        if point in tried:
            continue
        middle, unsure = predict(model, [at[d][i] for d, i in enumerate(point)])
        z = (lowest - middle) / unsure if unsure > 1e-12 else 0.0
        gain = (lowest - middle) * normal_below(z) + unsure * math.exp(-z * z / 2) / math.sqrt(2 * math.pi) if unsure > 1e-12 else 0.0
        if gain > most + TIE:
            best, most = list(point), gain
    return best


def search(dims: list[dict], given: list[list[int]], budget: int, error) -> list[tuple[list[int], float]]:
    """Every trial in order. ``error(point)`` tests one."""
    points = start(dims, given, min(budget, len(dims) * 2 + 2))
    errors = [float(error(point)) for point in points]
    while len(points) < budget:
        point = suggest(dims, points, errors)
        if point is None:
            break
        points.append(point)
        errors.append(float(error(point)))
    return list(zip(points, errors))


if __name__ == "__main__":
    raise SystemExit("Used by the tests: see tests/test_optimize.py.")
