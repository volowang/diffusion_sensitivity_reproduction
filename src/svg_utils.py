"""Tiny SVG helpers used instead of matplotlib."""

from typing import Iterable, List, Sequence, Tuple


def write_svg(path: str, width: int, height: int, body: Iterable[str]) -> None:
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    lines.extend(body)
    lines.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def polyline(points: Sequence[Tuple[float, float]], color: str, width: float = 2.0) -> str:
    pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"/>'


def circle(x: float, y: float, r: float, fill: str, stroke: str = "none") -> str:
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="1"/>'


def line(x1: float, y1: float, x2: float, y2: float, color: str, width: float = 1.0) -> str:
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'


def text(x: float, y: float, value: str, size: int = 12, fill: str = "#222") -> str:
    return f'<text x="{x:.2f}" y="{y:.2f}" font-family="Arial, sans-serif" font-size="{size}" fill="{fill}">{value}</text>'


def rect(x: float, y: float, w: float, h: float, fill: str, stroke: str = "none") -> str:
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="1"/>'


def heat_color(value: float) -> str:
    value = max(-1.0, min(1.0, value))
    if value >= 0:
        r = 255
        g = int(255 * (1.0 - value))
        b = int(255 * (1.0 - value))
    else:
        r = int(255 * (1.0 + value))
        g = int(255 * (1.0 + value))
        b = 255
    return f"rgb({r},{g},{b})"


def gray(value: float) -> str:
    v = int(255 * max(0.0, min(1.0, value)))
    return f"rgb({v},{v},{v})"
