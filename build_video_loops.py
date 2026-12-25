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
  stretch       1.5 makes it last half as long again, with pictures made between the real ones
  exposure      {"frames": 31, "below": 380} for a time-lapse, in which water flickers: below that row of the screen
                every picture shows the median of so many frames, like the long exposure of a photographer
  dust          true removes the small dark spots of a dirty sensor
  steady        true takes out a small, slow drift of the camera. A number is for a camera held by hand: 1.15 reads
                the footage so much larger, to have that much to spare around the picture
  cut           true changes from the end to the start place by place, each where and when the two look alike.
                For a still camera and animals on the move: a plain fade shows them half there. Give it a long
                fade (3 seconds or so) to choose from
  morph         true moves everything from where it is at the end to where it is at the start, for an animal that
                stays in its place but not quite still
  back          for motion that cannot melt: plays it forwards, then backwards. "turn" turns round at once, as
                boats on their moorings do; "ease" slows down to it, for light that comes and goes
  night         true if it is a night scene, which the player must not darken
  weather       "own" if the player must not add rain or snow
  sky           false if blue in it is never sky (under water, or sea seen from above), so the player adds no stars and no moon
"""

from __future__ import annotations

import argparse
import itertools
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


def decode(path: Path, clip: dict, rate: Fraction, size: tuple[int, int], count: int | None = None, skip: int = 0,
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


def stretched(frames, stretch: float, count: int | None = None, skip: int = 0):
    """count frames from number skip on of a film that lasts stretch times as long, with pictures made in between.
    The frames given, each a tuple of planes, start with number int(skip/stretch) of the film as it is."""
    if stretch == 1:
        yield from itertools.islice(frames, count)
        return
    place, made, before = skip/stretch - int(skip/stretch), 0, None
    for index, frame in enumerate(frames):
        while before is not None and place < index and (count is None or made < count):
            yield between(before, frame, place - (index - 1))
            made += 1
            place = (skip + made)/stretch - int(skip/stretch)
        if made == count:
            return
        before = frame


def read(path: Path, clip: dict, rate: Fraction, size: tuple[int, int], count: int | None = None, skip: int = 0,
         grey: bool = False):
    """As decode, with the pictures between them that a stretched clip needs."""
    stretch = clip.get("stretch", 1)
    need = count if count is None or stretch == 1 else int(count/stretch) + 3
    frames = decode(path, clip, rate, size, need, int(skip/stretch), grey)
    for planes in stretched(((frame,) for frame in frames) if grey else frames, stretch, count, skip):
        yield planes[0] if grey else planes


def between(old, new, part: float):
    """The planes of a picture part of the way from one frame to the next, moved along with what moves."""
    if part < .01:
        return old
    height, width = old[0].shape
    small = [cv2.resize(planes[0], (width//2, height//2), interpolation=cv2.INTER_AREA) for planes in (old, new)]
    there = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flows = there.calc(small[0], small[1], None), there.calc(small[1], small[0], None)
    result = []
    for a, b in zip(old, new):
        rows, columns = a.shape
        y, x = np.mgrid[0:rows, 0:columns].astype(np.float32)
        moved = []
        for plane, flow, share in ((a, flows[0], part), (b, flows[1], 1 - part)):
            flow = cv2.resize(flow, (columns, rows))*(2*columns/width*share)
            moved.append(cv2.remap(plane, x - flow[..., 0], y - flow[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
        result.append(cv2.addWeighted(moved[0], 1 - part, moved[1], part, 0))
    return tuple(result)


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


def drift(frames: np.ndarray, slow: bool = True) -> list[np.ndarray]:
    """For each grey frame, the 2x3 transform that lays it over the first one. A slow drift is smoothed over time."""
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
    if slow:  # the shake of a hand would pass through this
        kernel = np.hanning(9)[1:-1]/np.hanning(9).sum()
        moves = np.stack([np.convolve(np.pad(column, 3, "edge"), kernel, "valid") for column in moves.T], 1)
    result = []
    for x, y, scale, angle in moves:
        c, s = math.exp(scale)*math.cos(angle), math.exp(scale)*math.sin(angle)
        result.append(np.array([[c, -s, x], [s, c, y]]))
    return result


def exposed(frames, clip: dict):
    """The frames with long exposures below a row; every eighth is made, and those between are mixed."""
    length, below, step = clip["exposure"]["frames"], clip["exposure"]["below"], 8
    soft = np.clip((np.arange(HEIGHT) - below)/60 + 1, 0, 1).astype(np.float32)
    soft = soft*soft*(3 - 2*soft)
    top = (below - 60)//2*2
    near, waiting, slow, first = [], [], {}, 0  # near: the frames of the exposure being made, from number first on

    def make(place):
        part = [frame for number, frame in enumerate(near, first) if abs(number - place) <= length//2]
        return [np.median(np.stack([frame[k][top//share:] for frame in part]), 0).astype(np.float32) for k, share in enumerate((1, 2, 2))]

    def mixed(number, frame):
        place = number//step*step
        part = (number - place)/step
        result = []
        for plane, a, b, share in zip(frame, slow[place], slow[place + step], (1, 2, 2)):
            amount = soft[top::share][:, None]
            plane = plane.copy()
            plane[top//share:] = plane[top//share:]*(1 - amount) + (a + (b - a)*part)*amount + .5
            result.append(plane)
        return tuple(result)

    number = -1
    for number, frame in enumerate(frames):
        near.append(frame)
        waiting.append((number, frame))
        place = number - length//2
        if place >= 0 and place % step == 0:
            slow[place] = make(place)
            while waiting and waiting[0][0] < place:
                yield mixed(*waiting.pop(0))
            slow.pop(place - step, None)
            gone = max(0, place + step - length//2 - first)
            near, first = near[gone:], first + gone
    while waiting:
        place = waiting[0][0]//step*step
        for k in (place, place + step):
            if k not in slow:
                slow[k] = make(min(k, number))
        yield mixed(*waiting.pop(0))


def spots(plane: np.ndarray) -> np.ndarray:
    """What to add to a brightness plane to remove small dark spots that stand alone."""
    plane = cv2.GaussianBlur(plane.astype(np.float32), (0, 0), .8)
    filled = cv2.morphologyEx(plane, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    depth = cv2.GaussianBlur(filled, (0, 0), 4) - plane
    _, marks, about, _ = cv2.connectedComponentsWithStats((depth > 2.2).astype(np.uint8))
    small = about[:, 2:4].max(1) <= 16
    large = ~small[marks] & (marks > 0)  # masts, ropes, hills: what stands beside them is no dust
    mask = np.zeros_like(plane)
    for mark in np.flatnonzero(small & (about[:, 4] >= 4)):
        x, y, width, height, _ = about[mark]
        near = slice(max(0, y - 14), y + height + 14), slice(max(0, x - 14), x + width + 14)
        round_one = max(width, height) <= 1.6*min(width, height) + 1  # a dash is a ripple
        if round_one and large[near].mean() < .01 and np.ptp(filled[near]) < 40:
            mask[near][marks[near] == mark] = 1
    print(f"  {int(cv2.connectedComponents(mask.astype(np.uint8))[0]) - 1} spots of dust", flush=True)
    mask = cv2.GaussianBlur(cv2.dilate(mask, np.ones((5, 5))), (0, 0), 1.2)
    return np.maximum(depth, 0)*mask


def lay(planes, matrix: np.ndarray, size: tuple[int, int]):
    """A frame's planes moved by a transform and cut to size."""
    result = []
    for plane, share in zip(planes, (1, 2, 2)):
        move = matrix.copy()
        move[:, 2] /= share
        result.append(cv2.warpAffine(plane, move, (size[0]//share, size[1]//share), flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REPLICATE))
    return tuple(result)


def broad(plane: np.ndarray) -> np.ndarray:
    """The light of a plane without anything smaller than a sixth of its height."""
    rows, columns = plane.shape
    small = cv2.resize(plane, (60, round(60*rows/columns)), interpolation=cv2.INTER_AREA).astype(np.float32)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), 3), (columns, rows), interpolation=cv2.INTER_CUBIC)


def level(old, new, amount: float):
    """Both frames with the same broad light, part of the way from that of the old one to that of the new one."""
    result = [], []
    for a, b in zip(old, new):
        lights = broad(a), broad(b)
        for planes, plane, change in ((result[0], a, (lights[1] - lights[0])*amount), (result[1], b, (lights[0] - lights[1])*(1 - amount))):
            planes.append(np.clip(plane + change + .5, 16, 240).astype(np.uint8))
    return result


def seam(old: np.ndarray, new: np.ndarray, soft: int, cell: int = 4) -> tuple[np.ndarray, float]:
    """For each place, the moment to change from the old frames to the new ones, and how well that goes.

    old and new are the grey frames, 480 wide, that run side by side while the loop closes. The moments
    form a surface in space and time that goes round whatever differs, such as a fish in only one of them.
    The cost is that of "Graphcut Textures" (Kwatra and others, 2003); neighbours agree on it by passing
    messages, which needs nothing but numpy."""
    step = 2
    apart = old.astype(np.float32) - new
    apart = np.stack([np.abs(frame - broad(frame)) for frame in apart])
    count, height, width = apart.shape
    height, width = height//cell, width//cell
    apart = apart[:, :height*cell, :width*cell].reshape(count, height, cell, width, cell).max((2, 4))
    moments = np.arange(soft//2, count - soft//2, step)
    # What the eye sees of a change at that moment: the worst of the frames in which it is under way.
    apart = np.stack([apart[k - soft//2:k + soft//2 + 1].max(0) for k in moments], 2)
    cost = np.maximum(apart - 6, 0)**1.5 + .5  # up to 6 is grain and compression
    total = np.cumsum(cost, 2)
    belief = cost.copy()
    sweeps = []
    for axis, forward in ((0, True), (0, False), (1, True), (1, False)):
        size = cost.shape[axis]
        sweeps.append((axis, forward, np.zeros_like(cost), range(size - 1) if forward else range(size - 1, 0, -1)))
    back = {0: 1, 1: 0, 2: 3, 3: 2}
    for _ in range(12):
        for number, (axis, forward, message, places) in enumerate(sweeps):
            other = sweeps[back[number]][2]
            for place in places:
                here = (place, slice(None)) if axis == 0 else (slice(None), place)
                after = place + (1 if forward else -1)
                there = (after, slice(None)) if axis == 0 else (slice(None), after)
                sent = belief[here] - other[here]
                both = (total[here] + total[there])/2
                found = (sent[:, :, None] + np.abs(both[:, :, None] - both[:, None, :])).min(1)
                found -= found.min(1, keepdims=True)
                found = (found + message[there])/2
                belief[there] += found - message[there]
                message[there] = found
    choice = belief.argmin(2)
    seen = np.take_along_axis(cost, choice[..., None], 2)[..., 0]
    price = seen.mean()
    for axis in (0, 1):
        one, two = (choice[:-1], choice[1:]) if axis == 0 else (choice[:, :-1], choice[:, 1:])
        for sums in ((total[:-1], total[1:]) if axis == 0 else (total[:, :-1], total[:, 1:])):
            price += np.abs(np.take_along_axis(sums, one[..., None], 2) - np.take_along_axis(sums, two[..., None], 2)).sum()/2/choice.size
    return moments[choice].astype(np.float32), float(price)


def best_cut(grey: np.ndarray, most: int, fade: int, soft: int) -> tuple[int, int, np.ndarray]:
    """(first frame, length, moments) of the loop with the best seam."""
    most = min(most, len(grey) - fade)
    best = None
    for length in range(most, max(fade, int(.75*most)), -max(1, most//16)):
        spare = len(grey) - fade - length
        for first in sorted({spare*k//4 for k in range(5)}):
            price = seam(grey[first + length:][:fade], grey[first:][:fade], soft, 10)[1]*(1 + .5*(1 - length/most))
            if best is None or price < best[0]:
                best = price, first, length
    if best is None:
        raise SystemExit("The stretch is too short for a loop")
    price, first, length = best
    moments, price = seam(grey[first + length:][:fade], grey[first:][:fade], soft)
    print(f"  seam at a price of {price:.1f}", flush=True)
    return first, length, moments


def melt(old, new, amount):
    """A crossfade of two frames that keeps its texture. The amount of the new one is a number or a plane of them.

    A plain mix of two unrelated pictures of water or leaves is blurred, which shows as
    a soft patch on every pass. Here fine detail is given back the contrast it loses,
    judged by how much the two pictures agree at each place: none where nothing moved."""
    if isinstance(amount, np.ndarray):
        half = cv2.resize(amount, old[1].shape[::-1], interpolation=cv2.INTER_AREA)
        colours = [(a + (b.astype(np.float32) - a)*half + .5).astype(np.uint8) for a, b in zip(old[1:], new[1:])]
    else:
        colours = [cv2.addWeighted(a, 1 - amount, b, amount, 0) for a, b in zip(old[1:], new[1:])]
    old, new = old[0].astype(np.float32), new[0].astype(np.float32)
    soft_old, soft_new = cv2.blur(old, (41, 41)), cv2.blur(new, (41, 41))
    old -= soft_old
    new -= soft_new

    def local(values):
        return cv2.blur(cv2.resize(values, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), (15, 15))
    agree = np.clip(local(old*new)/np.sqrt(local(old**2)*local(new**2) + 1), 0, 1)
    share = cv2.resize(amount, agree.shape[::-1], interpolation=cv2.INTER_AREA) if isinstance(amount, np.ndarray) else amount
    kept = np.sqrt((1 - share)**2 + share**2 + 2*share*(1 - share)*agree)
    fine = (old + (new - old)*amount)*cv2.resize(1/kept, old.shape[::-1])
    mixed = soft_old + (soft_new - soft_old)*amount + .5 + fine
    return np.clip(mixed, 16, 235).astype(np.uint8), *colours


def encoder(path: Path, rate: Fraction) -> subprocess.Popen:
    # Quick to make and generous with bits: the files stay on this machine.
    return subprocess.Popen(
        ["nice", "-n", "10", "ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p",
         "-s", f"{WIDTH}x{HEIGHT}", "-r", str(rate), "-i", "pipe:0",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-threads", "4", "-g", "300",
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
         "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)


def placed(grey: np.ndarray, clip: dict) -> tuple[tuple[int, int], np.ndarray]:
    """For a clip to be steadied: the size to read it at, and what lays each of its frames on the screen."""
    spare = SPARE if clip["steady"] is True else clip["steady"]
    size = round(WIDTH*spare/2)*2, round(HEIGHT*spare/2)*2
    moves = np.stack(drift(grey, slow=clip["steady"] is True))
    moves[:, :, 2] *= size[0]/grey.shape[2]
    corners = moves @ np.array([[0, size[0], 0, size[0]], [0, 0, size[1], size[1]], [1, 1, 1, 1]])
    for axis, length in enumerate((WIDTH, HEIGHT)):  # the screen shows the middle of what every frame covers
        near, far = corners[:, axis, (0, 2 - axis)].max(), corners[:, axis, (1 + axis, 3)].min()
        moves[:, axis, 2] -= (near + far - length)/2
        if far - near < length:
            print(f"  steady needs more to spare: {length - far + near:.0f} of {length} {('across', 'down')[axis]} are smeared", flush=True)
    return size, moves


def shown(path: Path, clip: dict, rate: Fraction, count: int, first: int = 0, grey: np.ndarray | None = None, place=None):
    """Frames at the size of the screen, without the drift of the camera if the clip asks for that.
    grey: the same frames, small. place: what placed says about the whole film."""
    if clip.get("dust") or clip.get("exposure"):
        plain = {key: value for key, value in clip.items() if key not in ("dust", "exposure")}
        frames = shown(path, plain, rate, count, first, grey, place)
        if clip.get("dust"):
            # dust stays where it is: in pictures from all over the clip, whatever moves is lost
            light = spots(np.mean([frame[0].astype(np.float32) for frame in decode(path, clip, Fraction(3), (WIDTH, HEIGHT))], 0))
            frames = ((np.clip(y + light, 16, 235).astype(np.uint8), u, v) for y, u, v in frames)
        yield from exposed(frames, clip) if clip.get("exposure") else frames
        return
    if not clip.get("steady"):
        yield from read(path, clip, rate, (WIDTH, HEIGHT), count, first)
        return
    # First the camera is held still, then pictures are made in between: they would keep its shake otherwise.
    stretch = clip.get("stretch", 1)
    whole, need = int(first/stretch), int(count/stretch) + 3 if stretch != 1 else count
    if place is None:
        if grey is None or stretch != 1:
            grey = np.stack(list(decode(path, clip, rate, (480, 270), need, whole, grey=True)))
        size, moves = placed(grey, clip)
    else:
        size, moves = place[0], place[1][whole:]
    still = (lay(frame, move, (WIDTH, HEIGHT)) for frame, move in zip(decode(path, clip, rate, size, need, whole), moves))
    yield from stretched(still, stretch, count, first)


def melted(path: Path, clip: dict, rate: Fraction, playing: Fraction):
    """The frames of a loop whose end melts into the frames before its start."""
    fade = max(2, round(clip.get("fade", 1.5)*playing))
    most = min(MOST_FRAMES, round(clip.get("seconds", 12)*playing))
    soft = max(4, round(.2*playing)*2)  # frames that a place takes to change
    place = None
    if clip.get("steady") and (clip.get("cut") or clip.get("morph")):  # compare the pictures as the screen shows them
        plain = np.stack(list(decode(path, clip, rate, (480, 270), grey=True)))
        size, moves = place = placed(plain, clip)
        small = moves*480/WIDTH
        small[:, :, :2] *= size[0]/480
        still = ((cv2.warpAffine(frame, move, (480, 270), borderMode=cv2.BORDER_REPLICATE),) for frame, move in zip(plain, small))
        grey = np.stack([planes[0] for planes in stretched(still, clip.get("stretch", 1))])
    else:
        grey = np.stack(list(read(path, clip, rate, (480, 270), grey=True)))
    if clip.get("cut"):
        first, length, moments = best_cut(grey, most, fade, soft)
        moments = cv2.GaussianBlur(cv2.resize(moments, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR), (0, 0), 6)
    else:
        first, length, gap = best_loop(grey[:, ::2, ::2].astype(np.int16), most, fade)
        print(f"  ends differ by {gap:.1f}", flush=True)
    print(f"  from {clip['start'] + first/float(rate)/clip.get('stretch', 1):.1f} s", flush=True)
    head = []
    part = slice(first, first + length + fade)
    for index, frame in enumerate(shown(path, clip, rate, length + fade, first, grey[part], place)):
        if index < fade:
            head.append(frame)
            continue
        if index >= length:
            amount, start = (index - length + 1)/(fade + 1), head[index - length]
            if clip.get("cut"):
                frame, start = level(frame, start, amount*amount*(3 - 2*amount))
                amount = np.clip((index - length - moments)/soft + .5, 0, 1)
            frame = (between if clip.get("morph") else melt)(frame, start, amount*amount*(3 - 2*amount))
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
