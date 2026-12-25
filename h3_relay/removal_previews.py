"""Small, temporary video previews published before the next removal window."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import re
import secrets
import threading
import uuid

from .local_paths import child_path

_LOCK = threading.RLock()
_RUNS = {}
_REGISTERED = False
_LOG = logging.getLogger(__name__)
EVENT = "h3_relay.removal.preview"


def _root():
    from .removal_cache import root as cache_root
    root = child_path(cache_root(), "previews")
    root.mkdir(parents=True, exist_ok=True)
    return root


def _key(workflow_id, node_id):
    return hashlib.sha256(f"{workflow_id}\0{node_id}".encode()).hexdigest()


def _write_json(path, data):
    temporary = child_path(path.parent, path.stem + ".part")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    temporary.replace(path)


def _run_path(run_id, *parts):
    if not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("Invalid removal preview ID")
    return child_path(_root(), run_id, *parts)


def _preview_payload(run):
    """Send just what the window grid, interruption and reroll controls use."""
    payload = {key: run[key] for key in (
        "run_id", "node_id", "workflow_id", "prompt_id", "window_frames", "window_policy",
        "seed", "total", "status", "config_key", "controls_reset",
    ) if key in run}
    payload["segments"] = []
    for segment in run["segments"]:
        card = {key: segment[key] for key in (
            "index", "start", "frames", "record_id", "seed", "reused",
        ) if key in segment}
        for kind in ("video", "poster"):
            if kind in segment:
                card[kind] = {k: segment[kind][k] for k in ("filename", "subfolder", "type")}
        if segment.get("error"):
            card["error"] = "Preview unavailable"
        payload["segments"].append(card)
    return payload


def _publish(run, client_id, token=None):
    _write_json(_run_path(run["run_id"], "manifest.json"), run)
    # ComfyUI treats a missing destination as a broadcast. API/headless jobs
    # still save their previews without notifying unrelated browser sessions.
    if not client_id:
        return
    from server import PromptServer
    try:
        payload = _preview_payload(run)
        if token:
            payload["access_token"] = token
        PromptServer.instance.send_sync(EVENT, payload, client_id)
    except Exception:
        _LOG.warning("Could not send removal preview; it remains available on disk", exc_info=True)


def begin_run(node_id, extra_pnginfo, starts, window_frames, source_frames, seed,
              config_key=None, controls_reset=False, window_plan=None, window_policy=None):
    from comfy_execution.utils import get_executing_context
    from server import PromptServer
    context = get_executing_context()
    client_id = getattr(PromptServer.instance, "client_id", None) if context else None
    workflow = (extra_pnginfo or {}).get("workflow", {})
    run_id = uuid.uuid4().hex
    run = {"run_id": run_id, "node_id": str(node_id or ""),
           "workflow_id": str(workflow.get("id", "")),
           "prompt_id": str(context.prompt_id if context else ""),
           "window_frames": window_frames, "source_frames": source_frames,
           "seed": str(seed), "total": len(starts), "segments": [], "status": "rendering"}
    # Only the initial targeted event delivers the browser's restore token.
    token = secrets.token_hex(32) if client_id else None
    if token:
        run["token_digest"] = hashlib.sha256(token.encode()).hexdigest()
    if window_plan is not None:
        run.update(window_plan=window_plan, window_policy=window_policy)
    if config_key is not None:
        run.update(config_key=config_key, controls_reset=controls_reset)
    with _LOCK:
        _run_path(run_id).mkdir()
        _RUNS[run_id] = run, client_id
        while len(_RUNS) > 64:
            del _RUNS[next(iter(_RUNS))]
        _write_json(child_path(_root(), _key(run["workflow_id"], run["node_id"]) + ".json"),
                    {"run_id": run_id})
        _publish(run, client_id, token)
    return run_id


def encode_preview(frames, directory, index):
    """Encode at most 512px wide; never keep another full-resolution batch."""
    import av
    import numpy as np
    from PIL import Image
    from fractions import Fraction

    directory = Path(directory)
    name = f"window-{index + 1:03d}"
    video, poster = child_path(directory, name + ".mp4"), child_path(directory, name + ".jpg")
    temporary = child_path(directory, name + ".part.mp4")
    height, width = frames.shape[1:3]
    scale = min(1., 512 / width, 512 / height)
    size = (max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2))
    try:
        with av.open(str(temporary), mode="w") as container:
            stream = container.add_stream("libx264", rate=Fraction(24, 1))
            stream.width, stream.height = size
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "23", "preset": "veryfast"}
            for index, frame in enumerate(frames):
                pixels = (frame.detach().cpu().numpy().clip(0, 1) * 255).astype(np.uint8)
                image = Image.fromarray(pixels).resize(size, Image.Resampling.LANCZOS)
                if index == 0:
                    image.save(poster, quality=85)
                container.mux(stream.encode(av.VideoFrame.from_ndarray(np.asarray(image), format="rgb24")))
            container.mux(stream.encode(None))
        temporary.replace(video)
    finally:
        temporary.unlink(missing_ok=True)
    return video.name, poster.name


def publish_window(run_id, index, frames, start, discarded_overlap, record=None, reused=False):
    if not _run_path(run_id, "manifest.json").is_file():
        raise ValueError("Unknown removal preview run")
    segment = {"index": index, "start": start, "frames": len(frames),
               "discarded_overlap": discarded_overlap, "fps": 24}
    if record:
        segment.update(record_id=record["record_id"], seed=record["seed"],
                       frames_sha256=record["frames_sha256"], reused=reused)
    try:
        video, poster = encode_preview(frames, _run_path(run_id), index)
        subfolder = "__h3_removal_cache/previews/" + run_id
        segment.update(video={"filename": video, "subfolder": subfolder, "type": "output"},
                       poster={"filename": poster, "subfolder": subfolder, "type": "output"})
    except Exception as error:
        # A display/encoder failure must not discard expensive generated frames.
        _LOG.warning("Window preview failed", exc_info=True)
        segment["error"] = f"Preview unavailable: {type(error).__name__}"
    with _LOCK:
        run, client_id = _RUNS.get(run_id, (None, None))
        if run is None:
            run = json.loads((_run_path(run_id, "manifest.json")).read_text())
        if run["run_id"] != run_id:
            raise ValueError("Preview manifest does not match the selected run")
        if run.get("window_plan") is not None:
            segment["window_metadata"] = run["window_plan"][index]
            segment["window_frames"] = run["window_plan"][index]["window_frames"]
        run["segments"] = sorted([s for s in run["segments"] if s["index"] != index] + [segment],
                                 key=lambda s: s["index"])
        if len(run["segments"]) == run["total"]:
            run["status"] = "complete"
        _publish(run, client_id)


def latest_run(workflow_id, node_id, run_id=None):
    with _LOCK:
        if run_id is None:
            pointer = child_path(_root(), _key(workflow_id, node_id) + ".json")
            if not pointer.exists():
                return None
            run_id = json.loads(pointer.read_text())["run_id"]
        if not re.fullmatch(r"[0-9a-f]{32}", run_id):
            return None
        manifest = _run_path(run_id, "manifest.json")
        if not manifest.exists():
            return None
        run = json.loads(manifest.read_text())
        return run if (run["workflow_id"], run["node_id"]) == (workflow_id, node_id) else None


def register_routes():
    global _REGISTERED
    if _REGISTERED:
        return
    from aiohttp import web
    from server import PromptServer
    if PromptServer.instance is None:
        return

    @PromptServer.instance.routes.get("/h3_relay/removal/previews")
    async def previews(request):
        workflow_id = request.query.get("workflow_id", "")
        node_id = request.query.get("node_id", "")
        if len(workflow_id) > 512 or len(node_id) > 128:
            raise web.HTTPBadRequest()
        # The latest pointer is for server-side recovery only. Workflow and
        # node IDs are often identical for everyone using the same template.
        run_id = request.query.get("run_id")
        if not run_id:
            raise web.HTTPBadRequest()
        run = latest_run(workflow_id, node_id, run_id)
        token = request.headers.get("X-H3-Run-Token", "")
        if not run or not token or not secrets.compare_digest(
                hashlib.sha256(token.encode()).hexdigest(), run.get("token_digest", "")):
            raise web.HTTPNotFound(headers={"Cache-Control": "no-store"})
        if run["status"] != "complete":
            running, pending = PromptServer.instance.prompt_queue.get_current_queue()
            if not any(str(item[1]) == run["prompt_id"] for item in running + pending):
                run["status"] = "stopped"
        return web.json_response(_preview_payload(run),
                                 headers={"Cache-Control": "no-store"})

    _REGISTERED = True
