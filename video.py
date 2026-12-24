"""Reading video files through ffmpeg: the pictures of a clip, ready for the player.

The player holds a whole loop in memory, so a clip is meant to be short. A longer
one plays its first MOST_FRAMES pictures and starts over.
"""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import tempfile
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

import fastpixels

SUFFIXES = {".mp4", ".m4v", ".mov"}
MOST_FRAMES = 300  # 1.2 GB of RGB565 pictures at 1920x1080
FASTEST = 30       # pictures a second; faster clips are thinned out to this


PATIENCE = 180     # seconds a decode may take before it is given up


class MissingTool(ValueError):
    """ffmpeg is not installed."""


def is_video(path: Path) -> bool:
    return path.suffix.lower() in SUFFIXES


def check(path: Path) -> None:
    """Raise ValueError unless this looks like a whole MP4 or MOV file.

    Reads only the headers of its outer boxes, which is quick enough to do between
    two pictures. A file cut short ends inside a box or has no index."""
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise MissingTool("videos need ffmpeg: sudo apt install ffmpeg")
    size, kinds = path.stat().st_size, set()
    with open(path, "rb") as file:
        place = 0
        while place < size:
            file.seek(place)
            header = file.read(16)
            if len(header) < 8:
                raise ValueError("the video is cut short")
            length, kind = struct.unpack(">I4s", header[:8])
            if length == 1 and len(header) == 16:
                length = struct.unpack(">Q", header[8:])[0]
            elif length == 0:  # to the end of the file
                length = size - place
            if length < 8 or place + length > size:
                raise ValueError("not a video, or cut short")
            kinds.add(kind)
            place += length
    if b"moov" not in kinds:
        raise ValueError("not a video, or cut short")


@dataclass(frozen=True)
class Clip:
    count: int       # pictures to show, at most
    rate: Fraction   # pictures a second
    untagged: bool = False  # high definition that does not name its colours: BT.709 by custom


def probe(path: Path, most: int = MOST_FRAMES) -> Clip:
    """How many pictures of a clip will be shown, and how fast."""
    found = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-of", "json",
         "-show_entries", "stream=avg_frame_rate,duration,height,color_space:format=duration", path],
        check=True, capture_output=True, text=True, timeout=30)
    report = json.loads(found.stdout)
    if not report.get("streams"):
        raise ValueError("no picture in the video")
    stream = report["streams"][0]
    top, _, bottom = stream["avg_frame_rate"].partition("/")
    rate = Fraction(int(top), int(bottom or 1)) if int(top) and int(bottom or 1) else Fraction(25)
    rate = min(rate, Fraction(FASTEST))
    seconds = float(stream.get("duration") or report["format"]["duration"])
    untagged = stream.get("color_space", "unknown") == "unknown" and stream["height"] >= 720
    return Clip(max(1, min(most, round(seconds*rate))), rate, untagged)


def _raw(path: Path, size: tuple[int, int], clip: Clip, pixels: str, length: int):
    """The clip's pictures as ffmpeg writes them out, length bytes each, scaled to cover the screen."""
    width, height = size
    # Decoding stays behind the picture on screen: at low priority, and not on every processor.
    command = ["nice", "-n", "10", "ffmpeg", "-nostdin", "-v", "error", "-threads", "3", "-i", str(path),
               "-map", "0:v:0", "-frames:v", str(clip.count), "-vf",
               # Old camcorder and DVD formats have oblong pixels: make them square first.
               f"fps={clip.rate},scale='trunc(iw*sar/2)*2':ih,setsar=1,scale={width}:{height}:force_original_aspect_ratio=increase"
               f":flags=lanczos+accurate_rnd+full_chroma_int:out_color_matrix=bt709:out_range={'tv' if pixels == 'yuv420p' else 'pc'}"
               + (":in_color_matrix=bt709" if clip.untagged else "") + f",crop={width}:{height}",
               "-f", "rawvideo", "-pix_fmt", pixels, "pipe:1"]
    # Its complaints go to a file: a damaged clip has more of them than a pipe holds, and ffmpeg would wait for a reader.
    complaints = tempfile.TemporaryFile()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=complaints)
    limit = threading.Timer(PATIENCE, process.kill)
    limit.daemon = True
    limit.start()
    shown = 0
    try:
        while shown < clip.count:
            picture = np.empty(length, np.uint8)
            view, filled = memoryview(picture), 0
            while filled < length:
                more = process.stdout.readinto(view[filled:])
                if not more:
                    break
                filled += more
            if filled < length:
                break
            yield picture
            shown += 1
    finally:
        process.stdout.close()
        process.kill()  # nothing more is wanted from it
        process.wait()
        late = not limit.is_alive()
        limit.cancel()
        complaints.seek(-min(2000, complaints.seek(0, 2)), 2)
        trouble = complaints.read().decode(errors="replace").strip()
        complaints.close()
    if late:
        raise subprocess.TimeoutExpired(command, PATIENCE)
    if not shown:
        raise ValueError(trouble.splitlines()[-1] if trouble else "no picture in the video")


def pictures(path: Path, size: tuple[int, int], clip: Clip):
    """The clip's pictures as (height, width, 3) RGB. There can be fewer than clip.count."""
    width, height = size
    for picture in _raw(path, size, clip, "rgb24", width*height*3):
        yield picture.reshape(height, width, 3)


def packed(path: Path, size: tuple[int, int], clip: Clip):
    """The same as (height, width) RGB565, several times faster with the C helper."""
    width, height = size
    if fastpixels.pack_video(np.zeros(24, np.uint8), 4, 4) is None or width % 2 or height % 2:
        yield from map(fastpixels.pack, pictures(path, size, clip))
        return
    # Two threads turn pictures into RGB565 while this one reads the next ones.
    with ThreadPoolExecutor(2) as pool:
        waiting = deque()
        for picture in _raw(path, size, clip, "yuv420p", width*height*3//2):
            waiting.append(pool.submit(fastpixels.pack_video, picture, width, height))
            if len(waiting) > 4:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()
