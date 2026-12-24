#!/usr/bin/env python3
"""Make a seamless 1080p loop from each piece of footage named in pictures/videos/clips.json.

    .venv-animation/bin/python build_video_loops.py waterfall harbour

The footage itself is not in the repository: its licences allow using it, not passing
it on. Download a clip from its "page" and keep it as ~/.cache/pixel-frame/footage/<scene>.mp4.

What clips.json can say about a clip, apart from where it came from:
  start, end    the stretch to use, in seconds
  seconds       the longest loop to make of it (default 12)
  fade          seconds over which the end melts into the start (default 1.5)
  crop          "width:height:x:y" of the footage to show, if not all of it
  look          ffmpeg filters for its colours
  slow          2 plays it at half speed, for footage of 48 frames a second or more
  steady        true takes out a small drift of the camera
  back          for motion that cannot melt: plays it forwards, then backwards. "turn" turns round at once, as
                boats on their moorings do; "ease" slows down to it, for light that comes and goes
  night         true if it is a night scene, which the player must not darken
  weather       "own" if the player must not add rain or snow
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

VIDEOS = Path(__file__).resolve().with_name("pictures")/"videos"
CLIPS = VIDEOS/"clips.json"
FOOTAGE = Path.home()/".cache/pixel-frame/footage"
WIDTH, HEIGHT = 1920, 1080
MOST_FRAMES = 300  # as many as the player keeps in memory
SPARE = 1.06       # footage is read this much larger when it is to be steadied


def footage(scene: str, clip: dict) -> Path:
    for path in sorted(FOOTAGE.glob(f"{scene}.*")):
        if path.suffix in (".mp4", ".mov", ".webm", ".ogv", ".m4v"):
            return path
    raise SystemExit(f"No footage for {scene}. Download it from {clip['page']} to {FOOTAGE}/{scene}.mp4")


def pace(path: Path, clip: dict) -> tuple[Fraction, Fraction]:
    """(frames a second to read, frames a second to play)."""
    found = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
                            "-of", "csv=p=0", path], check=True, capture_output=True, text=True).stdout
    rate = Fraction(found.strip().split("\n")[0].strip(","))
    slow = clip.get("slow", 1)
    while rate/slow > 30:
        rate /= 2
    return rate, rate/slow


def read(path: Path, clip: dict, rate: Fraction, size: tuple[int, int], count: int | None = None, skip: int = 0,
         grey: bool = False):
    """Frames of the stretch that fill size: grey arrays, or their (Y, U, V) planes in BT.709."""
    width, height = size
    steps = ([f"crop={clip['crop']}"] if clip.get("crop") else []) + [
        f"fps={rate}", f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=bicubic+accurate_rnd"
        ":in_color_matrix=bt709:out_color_matrix=bt709:out_range=tv",
        f"crop={width}:{height}"] + ([clip["look"]] if clip.get("look") and not grey else [])
    start, end = clip["start"] + skip/float(rate), clip["end"]
    command = ["nice", "-n", "10", "ffmpeg", "-nostdin", "-v", "error", "-threads", "4", "-ss", f"{start:.4f}",
               "-t", f"{end - start:.4f}", "-i", str(path), "-map", "0:v:0", "-vf", ",".join(steps)]
    command += (["-frames:v", str(count)] if count else []) + ["-f", "rawvideo", "-pix_fmt", "gray" if grey else "yuv420p", "pipe:1"]
    area = width*height
    length = area if grey else area*3//2
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        while len(data := process.stdout.read(length)) == length:
            values = np.frombuffer(data, np.uint8)
            if grey:
                yield values.reshape(height, width)
            else:
                chroma = values[area:].reshape(2, height//2, width//2)
                yield values[:area].reshape(height, width), chroma[0], chroma[1]
        process.stdout.close()


def best_loop(small: np.ndarray, most: int, fade: int) -> tuple[int, int, float]:
    """(first frame, length, difference) of the loop whose end looks most like its start.

    Longer loops get a small head start: they repeat less."""
    best = None
    most = min(most, len(small) - fade)
    for length in range(max(2*fade, int(.8*most)), most + 1, 2):
        for first in range(0, len(small) - fade - length + 1, 3):
            middle = first + fade//2
            gap = np.abs(small[middle] - small[middle + length]).mean()
            score = gap*(1 + .35*(1 - length/most))
            if best is None or score < best[0]:
                best = score, first, length, gap
    if best is None:
        raise SystemExit("The stretch is too short for a loop")
    return best[1], best[2], float(best[3])


def drift(frames: np.ndarray) -> list[np.ndarray]:
    """For each grey frame, the 2x3 transform that lays it over the first one, smoothed over time."""
    points = cv2.goodFeaturesToTrack(frames[0], 500, .01, 12)
    moves = [(0., 0., 0., 0.)]
    for frame in frames[1:]:
        found, good, _ = cv2.calcOpticalFlowPyrLK(frames[0], frame, points, None, winSize=(31, 31), maxLevel=4)
        good = good.ravel() == 1
        matrix = cv2.estimateAffinePartial2D(found[good], points[good], ransacReprojThreshold=.7)[0] if good.sum() > 20 else None
        if matrix is None:
            moves.append(moves[-1])
            continue
        moves.append((matrix[0, 2], matrix[1, 2], math.log(math.hypot(matrix[0, 0], matrix[1, 0])),
                      math.atan2(matrix[1, 0], matrix[0, 0])))
    moves = np.array(moves)
    kernel = np.hanning(9)[1:-1]/np.hanning(9).sum()
    moves = np.stack([np.convolve(np.pad(column, 3, "edge"), kernel, "valid") for column in moves.T], 1)
    result = []
    for x, y, scale, angle in moves:
        c, s = math.exp(scale)*math.cos(angle), math.exp(scale)*math.sin(angle)
        result.append(np.array([[c, -s, x], [s, c, y]]))
    return result


def lay(planes, matrix: np.ndarray, size: tuple[int, int]):
    """A frame's planes moved by a transform and cut to size."""
    result = []
    for plane, share in zip(planes, (1, 2, 2)):
        move = matrix.copy()
        move[:, 2] /= share
        result.append(cv2.warpAffine(plane, move, (size[0]//share, size[1]//share), flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REPLICATE))
    return tuple(result)


def melt(old, new, amount: float):
    """A crossfade of two frames that keeps its texture.

    A plain mix of two unrelated pictures of water or leaves is blurred, which shows as
    a soft patch on every pass. Here fine detail is given back the contrast it loses,
    judged by how much the two pictures agree at each place: none where nothing moved."""
    colours = [cv2.addWeighted(a, 1 - amount, b, amount, 0) for a, b in zip(old[1:], new[1:])]
    old, new = old[0].astype(np.float32), new[0].astype(np.float32)
    soft_old, soft_new = cv2.blur(old, (41, 41)), cv2.blur(new, (41, 41))
    old -= soft_old
    new -= soft_new

    def local(values):
        return cv2.blur(cv2.resize(values, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), (15, 15))
    agree = np.clip(local(old*new)/np.sqrt(local(old**2)*local(new**2) + 1), 0, 1)
    kept = np.sqrt((1 - amount)**2 + amount**2 + 2*amount*(1 - amount)*agree)
    fine = cv2.addWeighted(old, 1 - amount, new, amount, 0)*cv2.resize(1/kept, old.shape[::-1])
    mixed = cv2.addWeighted(soft_old, 1 - amount, soft_new, amount, .5) + fine
    return np.clip(mixed, 16, 235).astype(np.uint8), *colours


def encoder(path: Path, rate: Fraction) -> subprocess.Popen:
    # Quick to make and generous with bits: the files stay on this machine.
    return subprocess.Popen(
        ["nice", "-n", "10", "ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p",
         "-s", f"{WIDTH}x{HEIGHT}", "-r", str(rate), "-i", "pipe:0",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-threads", "4", "-g", "300",
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
         "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)


def shown(path: Path, clip: dict, rate: Fraction, count: int, first: int = 0, grey: np.ndarray | None = None):
    """Frames at the size of the screen, without the drift of the camera if the clip asks for that."""
    if not clip.get("steady"):
        yield from read(path, clip, rate, (WIDTH, HEIGHT), count, first)
        return
    size = round(WIDTH*SPARE/2)*2, round(HEIGHT*SPARE/2)*2
    if grey is None:
        grey = np.stack(list(read(path, clip, rate, (480, 270), count, first, grey=True)))
    grow = size[0]/480  # from the small grey frame to the large one, then to the middle of the picture
    for frame, matrix in zip(read(path, clip, rate, size, count, first), drift(grey)):
        matrix[:, 2] = matrix[:, 2]*grow - (size[0] - WIDTH)/2*np.array([1, 0]) - (size[1] - HEIGHT)/2*np.array([0, 1])
        yield lay(frame, matrix, (WIDTH, HEIGHT))


def melted(path: Path, clip: dict, rate: Fraction, playing: Fraction):
    """The frames of a loop whose end melts into the frames before its start."""
    fade = max(2, round(clip.get("fade", 1.5)*playing))
    most = min(MOST_FRAMES, round(clip.get("seconds", 12)*playing))
    grey = np.stack(list(read(path, clip, rate, (480, 270), grey=True)))
    first, length, gap = best_loop(grey[:, ::2, ::2].astype(np.int16), most, fade)
    print(f"  from {clip['start'] + first/float(rate):.1f} s, ends differ by {gap:.1f}", flush=True)
    head = []
    for index, frame in enumerate(shown(path, clip, rate, length + fade, first, grey[first:first + length + fade])):
        if index < fade:
            head.append(frame)
            continue
        if index >= length:
            amount = (index - length + 1)/(fade + 1)
            frame = melt(frame, head[index - length], amount*amount*(3 - 2*amount))
        yield frame


def there_and_back(path: Path, clip: dict, rate: Fraction, playing: Fraction):
    """The frames of a stretch, forwards and then backwards."""
    half = min(MOST_FRAMES, round(clip.get("seconds", 12)*playing))//2
    last = int((clip["end"] - clip["start"])*rate) - 2
    if clip["back"] == "ease":
        places = [(1 - math.cos(math.pi*k/half))/2*last for k in range(half + 1)]
    else:
        places = list(range(min(half, last) + 1))
    made, before = [], None
    for index, frame in enumerate(shown(path, clip, rate, last + 2)):
        while before is not None and len(made) < len(places) and places[len(made)] < index:
            part = places[len(made)] - (index - 1)
            made.append(tuple(cv2.addWeighted(a, 1 - part, b, part, 0) for a, b in zip(before, frame)) if part else before)
            yield made[-1]
        before = frame
    yield from made[-2:0:-1]


def build(scene: str, clip: dict) -> Path:
    path = footage(scene, clip)
    rate, playing = pace(path, clip)
    output = VIDEOS/f"{scene}.mp4"
    part = output.with_name(f".{scene}.part.mp4")
    process, written = encoder(part, playing), 0
    for frame in (there_and_back if clip.get("back") else melted)(path, clip, rate, playing):
        for plane in frame:
            process.stdin.write(plane.tobytes())
        written += 1
    process.stdin.close()
    if process.wait() or written < 2*playing:
        raise SystemExit(f"{scene}: only {written} frames were made")
    part.replace(output)
    print(f"{scene}: {written} frames, {written/float(playing):.1f} s at {float(playing):.4g} a second, "
          f"{output.stat().st_size/1e6:.0f} MB", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Make seamless loops from footage")
    parser.add_argument("scenes", nargs="*", help="default: every filmed scene in clips.json")
    arguments = parser.parse_args()
    clips = json.loads(CLIPS.read_text())
    cv2.setNumThreads(3)
    for scene in arguments.scenes or [scene for scene, clip in clips.items() if "page" in clip]:
        build(scene, clips[scene])
