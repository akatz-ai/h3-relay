"""Prepare source clips with ComfyUI's PyAV when CLI binaries are unavailable."""
from itertools import chain
import math


def _probe(av, source):
    with av.open(source) as src:
        if not src.streams.video:
            raise ValueError("The upload does not contain a video stream.")
        video = src.streams.video[0]
        first = next(src.decode(video), None)
        if first is None:
            raise ValueError("The upload contains no decodable video frames.")
        rotation = round(first.rotation) % 360
        width = first.width * float(video.sample_aspect_ratio or 1)
        height = first.height
        if rotation in (90, 270):
            width, height = height, width
        return width, height, rotation


def _video_graph(av, video, rotation, aspect, width, height, fps, source_exact):
    graph = av.filter.Graph()
    # Unlike the CLI, libavfilter does not automatically apply display rotation.
    rotations = {90: [('transpose', 'cclock')], 180: [('hflip',), ('vflip',)],
                 270: [('transpose', 'clock')]}
    scaled_width = math.ceil(max(width, height * aspect) - 1e-6)
    scaled_height = math.ceil(max(height, width / aspect) - 1e-6)
    graph.link_nodes(
        graph.add_buffer(template=video),
        graph.add('setpts', 'PTS-STARTPTS'),
        graph.add('fps', f"fps={fps}:round=near:eof_action={'round' if source_exact else 'pass'}"),
        *(graph.add(*args) for args in rotations.get(rotation, ())),
        graph.add('scale', f'w={scaled_width}:h={scaled_height}:flags=lanczos'),
        graph.add('setsar', '1'),
        graph.add('crop', f'w={width}:h={height}'),
        graph.add('buffersink'),
    )
    graph.configure()
    return graph


def prepare_portable(source, output, *, canvas, fps, frame_limit, source_exact):
    """Stream to the same lossless intermediate used by the CLI path."""
    import av

    display_w, display_h, rotation = _probe(av, source)
    width, height = canvas(display_w, display_h)
    with av.open(source) as src, av.open(output, 'w') as dst:
        video = src.streams.video[0]
        graph = _video_graph(av, video, rotation, display_w / display_h,
                             width, height, fps, source_exact)
        picture = dst.add_stream('ffv1', rate=fps)
        picture.width, picture.height = width, height
        picture.pix_fmt = 'yuv420p'
        streams = [video]
        sound = None
        audio = next((s for s in src.streams.audio if s.codec_context is not None), None)
        if audio is not None:
            streams.append(audio)
            sound = dst.add_stream('pcm_s16le', rate=audio.sample_rate)
            sound.layout = audio.layout.name

        frames = samples = 0
        extra_video_frames = 0
        # Flush delayed fps-filter frames at EOF. Keep enough audio for the
        # last frame even if packet interleaving puts sound after picture.
        for frame in chain(src.decode(*streams), [None]):
            if isinstance(frame, av.AudioFrame):
                if samples * fps < frame_limit * sound.rate:
                    frame.pts = None
                    dst.mux(sound.encode(frame))
                    samples += frame.samples
            elif frames < frame_limit:
                graph.push(frame)
                while frames < frame_limit:
                    try:
                        prepared = graph.pull()
                    except (av.error.BlockingIOError, av.error.EOFError):
                        break
                    dst.mux(picture.encode(prepared))
                    frames += 1
            else:
                # A truncated soundtrack must not force decoding the rest of a long movie.
                extra_video_frames += 1
                if extra_video_frames >= 64:
                    break
            if frames >= frame_limit and (sound is None or samples * fps >= frame_limit * sound.rate):
                break
        if not frames:
            raise ValueError("The upload contains no frames at the requested frame rate.")
        dst.mux(picture.encode())
        if sound is not None:
            dst.mux(sound.encode())
    return width, height
