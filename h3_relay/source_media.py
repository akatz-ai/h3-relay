"""CPU-only source conversion shared by the legacy and timeline nodes."""
from fractions import Fraction
import math

from .portable_video import prepare_portable

FPS = 24
MAX_FRAMES = 3592  # largest 17n+5 value within the installed H3 node's 3600 limit
PIXEL_BUDGETS = {"480": 500_000, "768": 1_000_000}


def canvas_dimensions(width, height, resolution, preserve_aligned=False):
    """Nearest shape to the ideal area-scaled canvas, strictly within the cap.

    Squared log distances give each axis equal relative weight. Searching the
    32px grid avoids independently rounding both axes up past the pixel budget.
    """
    budget = PIXEL_BUDGETS[resolution]
    if not all(math.isfinite(x) and x > 0 for x in (width, height)):
        raise ValueError("Video has invalid display dimensions.")
    if preserve_aligned and width * height <= budget and width % 32 == 0 and height % 32 == 0:
        return int(width), int(height)
    ratio = width / height
    ideal_width, ideal_height = math.sqrt(budget * ratio), math.sqrt(budget / ratio)
    candidates = []
    for w in range(32, min(16384, budget // 32) + 1, 32):
        max_h = min(16384, budget // w // 32 * 32)
        for h in {max(32, min(max_h, int(ideal_height // 32) * 32)),
                  max(32, min(max_h, math.ceil(ideal_height / 32) * 32))}:
            score = math.log(w / ideal_width) ** 2 + math.log(h / ideal_height) ** 2
            candidates.append((score, -(w * h), w, h))
    _, _, w, h = min(candidates)
    return w, h


def display_dimensions(stream):
    sar = stream.get("sample_aspect_ratio", "1:1")
    try:
        sar = float(Fraction(sar.replace(":", "/")))
        if sar <= 0:
            sar = 1.0
    except (ValueError, ZeroDivisionError):
        sar = 1.0
    width, height = stream["width"] * sar, stream["height"]
    rotation = next((s["rotation"] for s in stream.get("side_data_list", []) if "rotation" in s), 0)
    if round(rotation) % 180 == 90:
        width, height = height, width
    return width, height


def prepare_source(source, output, resolution, requested, source_exact):
    return prepare_portable(
        source, output, fps=FPS, frame_limit=requested or MAX_FRAMES + 1,
        source_exact=source_exact,
        canvas=lambda w, h: canvas_dimensions(w, h, resolution, source_exact))
