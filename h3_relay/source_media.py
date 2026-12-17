"""CPU-only source conversion shared by the legacy and timeline nodes."""
from fractions import Fraction
import json
import logging
import math
import subprocess

from .media_tools import find_media_tool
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


def _prepare_cli(source, output, resolution, requested, source_exact, ffprobe, ffmpeg):
    probe = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0",
        "-show_streams",
        "-of", "json", source], check=True, capture_output=True, timeout=30)
    streams = json.loads(probe.stdout).get("streams", [])
    if not streams:
        raise ValueError("The upload does not contain a video stream.")
    target_width, target_height = canvas_dimensions(*display_dimensions(streams[0]), resolution,
                                                    preserve_aligned=source_exact)
    # FFmpeg handles display rotation; dar includes non-square pixels.
    # Scale before decoding to a float tensor, then crop (never stretch).
    filters = (
        f"setpts=PTS-STARTPTS,fps=fps=24:round=near:eof_action={'round' if source_exact else 'pass'},"
        f"scale=w='ceil(max({target_width},{target_height}*dar)-1e-6)':"
        f"h='ceil(max({target_height},{target_width}/dar)-1e-6)':flags=lanczos,"
        f"setsar=1,crop=w={target_width}:h={target_height}"
    )
    frame_limit = requested if requested is not None else MAX_FRAMES + 1
    audio_filter = "asetpts=PTS-STARTPTS"
    if requested is not None:
        audio_filter += f",atrim=end={requested/FPS:.12f}"
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", source, "-map", "0:v:0", "-map", "0:a:0?", "-vf", filters,
        "-af", audio_filter, "-frames:v", str(frame_limit),
        "-c:v", "ffv1", "-threads", "0", "-c:a", "pcm_s16le", output]
    try:
        subprocess.run(command, check=True, capture_output=True, timeout=180)
    except subprocess.CalledProcessError as error:
        raise ValueError("Could not prepare the uploaded video: " + error.stderr.decode(errors="replace")[-1200:]) from error
    return target_width, target_height


def prepare_source(source, output, resolution, requested, source_exact):
    ffprobe, ffmpeg = find_media_tool("ffprobe"), find_media_tool("ffmpeg")
    if ffprobe and ffmpeg:
        return _prepare_cli(source, output, resolution, requested, source_exact, ffprobe, ffmpeg)

    logging.getLogger(__name__).info("Preparing H3 source with ComfyUI PyAV (media executables unavailable)")
    return prepare_portable(
        source, output, fps=FPS, frame_limit=requested or MAX_FRAMES + 1,
        source_exact=source_exact,
        canvas=lambda w, h: canvas_dimensions(w, h, resolution, source_exact))
