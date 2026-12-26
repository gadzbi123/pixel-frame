#!/usr/bin/env python3
"""Living landscapes, filmed or painted, for a Linux framebuffer picture frame.

Show the playlist on the display (the systemd service runs this at boot):
    python3 pixel_frame.py

Export a still or a shareable GIF, lit for a time of day:
    python3 pixel_frame.py --scene pond --at 23:30 --export pond.png
    python3 pixel_frame.py --scene pond --at 23:30 --export-gif pond.gif
"""

from __future__ import annotations

import argparse
import bisect
import datetime as dt
import fcntl
import json
import math
import mmap
import os
import select
import signal
import struct
import subprocess
import sys
import termios
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import fastpixels
import video
from control import Control, Status, serve
from sky import PRESETS, Moon, Sky, Weather

ROOT = Path(__file__).resolve().parent
PICTURES = ROOT / "pictures"  # every scene the frame shows, with its glow mask
VIDEOS = "videos"  # folder inside it: a video there is shown instead of the painting of the same name
CLIPS = "clips.json"  # in that folder: where each video came from, and whether it is a night scene
SCENES = ("woodland", "meadow", "pond", "autumn", "winter",
          "christmas", "tornado", "tsunami", "balloons", "sakura")
# Months in which a scene joins the playlist. Unlisted scenes play all year.
SEASONS = {"sakura": {3, 4, 5}, "autumn": {9, 10, 11},
           "winter": {12, 1, 2}, "christmas": {12}}
# Scenes that are night scenes already. They are shown as painted after dark:
# moonlight would put out their lamplight.
PAINTED_AT_NIGHT = {"christmas"}
# Scenes with weather of their own, or half under water: they keep it whatever the sky outside does.
OWN_WEATHER = {"winter", "christmas", "tornado", "tsunami", "reef"}
MEDIA = {".webp", ".gif", ".png", ".jpg", ".jpeg"} | video.SUFFIXES
SCREEN = (1920, 1080)
SECONDS_PER_SCENE = 720
MAX_FRAMES = 480  # Longer drop-in animations are sampled to bound memory.
PRELOAD = 90  # seconds before a change to start decoding the next scene: two loops fill 2.5 GB
SLOWEST = 1/8  # seconds between looks at the clock, the commands and the weather
SCAN_SECONDS = 5  # how often the running frame looks for pictures added, replaced or removed

FBIOGET_VSCREENINFO, FBIOBLANK, FB_BLANK_UNBLANK = 0x4600, 0x4611, 0
KDSETMODE, KD_TEXT, KD_GRAPHICS = 0x4B3A, 0, 1
VT_SETMODE, VT_RELDISP, VT_AUTO, VT_PROCESS, VT_ACKACQ = 0x5602, 0x5605, 0, 1, 2


# Scenes and the playlist -------------------------------------------------

def stamp(path: Path) -> tuple[int, int] | None:
    """Changes whenever the file is written; None when there is no file."""
    try:
        info = path.stat()
    except OSError:
        return None
    return info.st_mtime_ns, info.st_size


class Pictures:
    """The scenes: built-in loops in playlist order, then every other still or animation
    in the folder. Scanned again while the frame runs, so pictures can be added, replaced
    or removed without a restart."""

    def __init__(self, folder: Path = PICTURES):
        self.folder = folder
        self.library: dict[str, Path] = {}
        self.versions: dict[str, tuple] = {}  # each scene's file and glow mask, as last shown
        self._seen: dict[str, tuple] = {}  # as found by the last scan, settled or not
        self._checked: dict[Path, tuple] = {}  # (stamp, opens) per file, so each version is opened once
        self._told: dict[Path, str] = {}  # what was last said about a file that is left out
        self.scan(settled=True)

    def _candidates(self) -> dict[str, list[Path]]:
        """Every scene's files, in playlist order, the one to prefer first."""
        found = {name: [] for name in SCENES}
        for folder, kinds, only in ((PICTURES/VIDEOS, video.SUFFIXES, SCENES), (PICTURES, {".webp"}, SCENES),
                                    (self.folder/VIDEOS, MEDIA, None), (self.folder, MEDIA, None)):
            for path in sorted(folder.iterdir()) if folder.is_dir() else ():
                if (path.suffix.lower() not in kinds or path.stem.endswith("-glow") or path.name.startswith(".")
                        or not self._readable(path)):
                    continue
                if only is not None and path.stem in only:
                    found[path.stem].append(path)
                elif only is None and path.stem not in SCENES:
                    found.setdefault(path.stem, []).append(path)
        rest = sorted(name for name in found if name not in SCENES)
        return {name: found[name] for name in (*SCENES, *rest) if found[name]}

    def _readable(self, path: Path) -> bool:
        """Whether the name can be printed and sent: names from old archives can hold stray bytes."""
        try:
            path.name.encode()
        except UnicodeEncodeError:
            self._complain(path, "its name is not UTF-8; rename it")
            return False
        return True

    def _complain(self, path: Path, why) -> None:
        """Say once why a file is left out."""
        if self._told.get(path) != str(why):
            self._told[path] = str(why)
            print(f"Skipping {ascii(path.name)[1:-1]}: {why}", file=sys.stderr, flush=True)

    def scan(self, settled: bool = False) -> list[str]:
        """Look again; return the scenes added or changed since the last scan, in playlist order.

        Unless settled, a file must stay the same between two scans before it is taken,
        so a picture still being copied in is not shown half-written. Until then the
        scene keeps the file it had. A video that does not open leaves its painting on."""
        seen, library, versions = {}, {}, {}
        for name, paths in self._candidates().items():
            seen |= {path: (path, stamp(path), stamp(glow_path(name, path))) for path in paths}
            for path in paths:
                glow, version = glow_path(name, path), seen[path]
                if version[1] is None:
                    continue
                if settled or self._seen.get(path) == version:
                    if self._opens(path, version[1]) and (version[2] is None or self._opens(glow, version[2])):
                        library[name], versions[name] = path, version
                        break
                elif name in self.library and stamp(self.library[name]) is not None:
                    library[name], versions[name] = self.library[name], self.versions[name]
                    break
        fresh = [name for name in library if versions[name] != self.versions.get(name)]
        self.library, self.versions, self._seen = library, versions, seen
        return fresh

    def _opens(self, path: Path, version: tuple[int, int]) -> bool:
        checked = self._checked.get(path)
        if checked is None or checked[0] != version:
            try:
                if video.is_video(path):
                    video.check(path)
                else:
                    with Image.open(path) as media:
                        media.verify()
                checked = version, True
            except video.MissingTool as error:
                self._complain(path, error)
                return False  # for now: it may be installed while the frame runs
            except Exception as error:
                self._complain(path, error)
                checked = version, False
            self._checked[path] = checked
        return checked[1]

    def reject(self, name: str, version: tuple, why) -> None:
        """This version of a scene's file cannot be shown after all: use its other file, or drop the scene."""
        path, stamped, _ = version
        self._complain(path, why)
        self._checked[path] = stamped, False
        if self.versions.get(name) != version:
            return
        del self.library[name], self.versions[name]
        for other in self._candidates().get(name, ()):
            glow = glow_path(name, other)
            found = other, stamp(other), stamp(glow)
            if found[1] is not None and self._opens(other, found[1]) and (found[2] is None or self._opens(glow, found[2])):
                order = [*SCENES, *sorted(set(self.library) - set(SCENES) | {name})]
                self.library = {key: {**self.library, name: other}[key] for key in dict.fromkeys(order)
                                if key == name or key in self.library}
                self.versions[name] = found
                break


def glow_path(name: str, path: Path) -> Path:
    """Optional mask of windows and lamps that stay lit at night."""
    return path.with_name(f"{name}-glow.png")


def clip_notes(path: Path) -> dict:
    """What clips.json says about a video; nothing for any other picture."""
    if video.is_video(path):
        try:
            notes = json.loads(path.with_name(CLIPS).read_text())[path.stem]
            return notes if isinstance(notes, dict) else {}
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return {}


def keeps_its_weather(name: str, path: Path) -> bool:
    """Whether a picture has weather of its own, or none can reach it."""
    return clip_notes(path).get("weather") == "own" if video.is_video(path) else name in OWN_WEATHER


def keeps_its_light(name: str, path: Path) -> bool:
    """Whether a picture is a night scene already, to show as it is after dark."""
    return bool(clip_notes(path).get("night")) if video.is_video(path) else name in PAINTED_AT_NIGHT


def shows_sky(path: Path) -> bool:
    """Whether what is blue in a picture may be sky; in a film taken under water it is not."""
    return clip_notes(path).get("sky") is not False


def playlist(names, month: int) -> list[str]:
    return [name for name in names if month in SEASONS.get(name, range(1, 13))] or list(names)


def scene_at(names, when: float, seconds_per_scene: float) -> tuple[str, float]:
    """The scene at a Unix time and the seconds left in its slot.

    Slots follow the clock, so a restart resumes the scene that was showing."""
    slot, elapsed = divmod(when, seconds_per_scene)
    month = time.localtime(slot*seconds_per_scene).tm_mon
    shown = playlist(names, month)
    return shown[int(slot) % len(shown)], seconds_per_scene - elapsed


class Programme:
    """Which scene is due: the clock's playlist, apart from scenes held out of turn.

    Held are the scene asked for at start, those asked for since, and new or changed
    pictures, each for a full slot, and the scene on screen when the playlist changes,
    to the end of its slot. The frame shows a scene as soon after it is due as it can."""

    def __init__(self, names, seconds_per_scene: float, start_scene: str | None = None, now: float = 0.):
        self.names, self.seconds = list(names), seconds_per_scene
        self.held: list[str] = []
        self.until = 0.  # when held[0] gives way
        if start_scene:
            self.show(start_scene, now)

    def _slot(self, now: float) -> float:
        """The end of a full slot from now. If the clock's own slot has little left by then, it takes that too:
        the scene after it would come on for a moment only."""
        end = now + self.seconds
        left = self.seconds - end % self.seconds
        return end + left if left < self.seconds/4 else end

    def at(self, now: float) -> tuple[str, str, float]:
        """(scene due, the one after it, seconds until the change)."""
        while self.held and now >= self.until:
            self.held.pop(0)
            self.until = self.until + self.seconds if len(self.held) > 1 else self._slot(self.until)
        if not self.held:
            current, remaining = scene_at(self.names, now, self.seconds)
            return current, scene_at(self.names, now + remaining + .001, self.seconds)[0], remaining
        after = now + self.seconds if self.staying else self.until + .001
        upcoming = self.held[1] if len(self.held) > 1 else scene_at(self.names, after, self.seconds)[0]
        return self.held[0], upcoming, self.until - now

    def replace(self, names, now: float) -> None:
        """A changed playlist. The scene on screen stays to the end of its slot, unless it was removed."""
        current, _, remaining = self.at(now)
        if not self.held:
            self.held, self.until = [current], now + remaining
        held = [name for name in self.held if name in names]
        if held[:1] != self.held[:1]:
            self.until = self._slot(now)
        self.held, self.names = held, list(names)

    def show_next(self, names, now: float) -> None:
        """New pictures: show them now, or after the scenes already held. They do not end a stay."""
        self.at(now)  # let go of what has had its time
        if self.staying:
            return
        if not self.held:
            self.until = self._slot(now)
        self.held += [name for name in names if name not in self.held]

    def show(self, name: str, now: float) -> None:
        """This scene now, for a full slot."""
        self.held, self.until = [name], self._slot(now)

    def next(self, now: float) -> str:
        """The scene after this one now, whatever the clock says; return its name."""
        current, upcoming, _ = self.at(now)
        if len(self.held) < 2:  # nothing is waiting
            shown = playlist(self.names, time.localtime(now).tm_mon)
            if current in shown:
                upcoming = shown[(shown.index(current) + 1) % len(shown)]
            self.show(upcoming, now)
        else:
            self.held.pop(0)
            self.until = self._slot(now)
        return upcoming

    def stay(self, now: float) -> None:
        """Keep the scene that is due until told otherwise."""
        self.held, self.until = [self.at(now)[0]], math.inf

    @property
    def staying(self) -> bool:
        return bool(self.held) and self.until == math.inf

    def resume(self) -> None:
        """Back to the clock's playlist."""
        self.held = []


# Night hours -------------------------------------------------------------

NIGHTFALL = 15  # minutes the picture takes to turn between day and night, inside the night hours


def parse_night(text: str) -> tuple[int, int]:
    parts = text.split("-")
    if len(parts) != 2:
        raise ValueError(f"night hours look like 23:00-07:00, not {text}")
    return clock_minutes(parts[0]), clock_minutes(parts[1])


def parse_place(text: str) -> tuple[float, float]:
    try:
        latitude, longitude = (float(part) for part in text.split(","))
    except ValueError:
        raise ValueError(f"a location looks like 52.23,21.01 (latitude,longitude), not {text}") from None
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError(f"not a place on Earth: {text}")
    return latitude, longitude


def clock_minutes(text: str) -> int:
    hours, minutes = text.strip().split(":")
    if not (0 <= int(hours) < 24 and 0 <= int(minutes) < 60):
        raise ValueError(f"not a time of day: {text}")
    return int(hours)*60 + int(minutes)


class Sun:
    """Where the sun stands on screen. Asked for another time of day, it moves there in seconds, not at once."""
    # Elevation and whether it is rising, for each time of day that can be asked for.
    TIMES = {"day": (12., False), "night": (-12., False), "sunset": (1., False), "sunrise": (1., True)}
    SPEED = 4.  # degrees a second

    def __init__(self):
        self.asked, self.moving = "auto", False
        self.elevation: float | None = None
        self.updated = 0.

    def ask(self, time_of_day: str) -> None:
        if time_of_day != self.asked:
            self.asked, self.moving = time_of_day, True

    def light(self, clock: tuple[float, bool], seconds: float) -> tuple[float, bool]:
        """The light now, given what the clock says."""
        goal, rising = self.TIMES.get(self.asked, clock)
        reach = self.SPEED*max(0, seconds - self.updated)
        self.updated = seconds
        if self.moving and self.elevation is not None and abs(goal - self.elevation) > reach:
            self.elevation += math.copysign(reach, goal - self.elevation)
            return round(self.elevation*2)/2, rising
        self.elevation, self.moving = goal, False
        return goal, rising


# Lighting ----------------------------------------------------------------

# Scenes are painted in daylight. The frame relights them for a sun it sets
# on the clock: warm light while the sun is near the horizon, and under it a
# day-for-night grade, the way films shoot night scenes in sunshine.

TWILIGHT = 12.0  # degrees either side of the horizon; beyond them the light no longer changes
# What low sunlight keeps of each colour, and the colour of lamplight.
DAWN, DUSK = np.array([1, .86, .74], np.float32), np.array([1, .82, .62], np.float32)
LAMPLIGHT = np.array([255, 196, 120], np.float32)
MOONLIGHT = np.array([.62, .82, 1.18], np.float32)
STARLIGHT = np.array([225, 232, 255], np.float32)
SHADOW = np.array([2, 5, 13], np.float32)  # the darkest a night pixel gets
LUMA = np.array([.299, .587, .114], np.float32)
# Brightness as a red filter sees it: blue sky and water go dark, clouds and snow stay light.
RED_FILTER = np.array([.45, .65, -.10], np.float32)
OVERCAST = np.array([.97, 1, 1.05], np.float32)  # the cool grey of daylight under cloud
FOG = np.array([196, 202, 208], np.float32)
RAIN, SNOW = np.array([205, 215, 230], np.float32), np.array([245, 248, 252], np.float32)


class Light(NamedTuple):
    """How a picture is lit: the sun, and the moon and the weather over it.

    The defaults are a clear sky with the full moon up, the look the night
    grade was tuned for. Values come in steps, so lookup tables are reused."""
    elevation: float      # the sun's, in degrees
    rising: bool = False
    moon: float = 1.      # moonlight, 0 (none) to 1 (a full moon up)
    cloud: float = 0.     # how grey the sky is, 0 to 1
    fog: float = 0.


def step(amount: float) -> float:
    """An amount from 0 to 1 in steps of 1/20, the steps the lighting moves in."""
    return round(amount*20)/20


def moonshine(moon: Moon | None) -> float:
    """How much the moon lights the night: the lit share of its disc while it is up. Unknown: full."""
    if moon is None:
        return 1.
    return step(moon.illumination*min(1, max(0, (moon.altitude + 1)/8)))


def night_amount(elevation: float) -> float:
    """0 until the sun touches the horizon, 1 once it is 12 degrees under it.

    The eye judges brightness by ratios, so the mix moves fastest at first:
    each degree then darkens the picture by about the same share."""
    dusk = min(1, max(0, (1 - elevation)/(1 + TWILIGHT)))
    return (1 - .2**dusk)/.8


def star_strength(light: tuple) -> float:
    """Stars come out once the sun is 5 degrees down, the brightest first.

    Cloud and fog hide them; without the moon they shine brighter."""
    light = Light(*light)
    dark = min(1, max(0, (-light.elevation - 5)/(TWILIGHT - 5)))**2
    return dark*(1 - light.cloud)*(1 - light.fog)*(1 + .3*(1 - light.moon))


def moonlight(rgb: np.ndarray, moon: float = 1.) -> np.ndarray:
    """Daylight colours as a moonlit night: dark, blue, with a trace of their colour left.

    Without the moon the night is darker still."""
    x = rgb/255
    luma = x @ LUMA
    # Night vision hardly sees red: poppies and tulips are the first things to go dark.
    red = np.clip(x[..., 0] - np.maximum(x[..., 1], x[..., 2]) - .25, 0, 1)
    seen = np.clip(x @ RED_FILTER - .6*red, 0, 1)
    # Whites are held back at the top, or daisies and blossom look lit from inside.
    tone = .55*seen**1.4*(1 - .25*seen**4)*(.62 + .38*moon)
    colour = (x - luma[..., None])*(tone/np.maximum(luma, .02))[..., None]
    return (tone[..., None] + .15*colour)*MOONLIGHT*255 + SHADOW


def overcast(rgb: np.ndarray, cloud: float) -> np.ndarray:
    """Daylight under grey cloud: flatter, greyer and a little darker.

    Sky blue, and water that mirrors it, turns to the pale grey of cloud."""
    luma = rgb @ LUMA
    blue = np.clip((rgb[..., 2] - (rgb[..., 0] + rgb[..., 1])/2)/80, 0, 1)*np.clip((luma - 60)/60, 0, 1)
    grey = (luma + 45*blue)[..., None]*OVERCAST
    return (rgb + (grey - rgb)*((.35 + .5*blue)*cloud)[..., None])*(1 - .18*cloud)


def sun_low(elevation: float) -> float:
    """How close the sun is to the horizon: 1 at a degree up, 0 outside twilight."""
    return max(0, 1 - ((elevation-1)/11)**2)**3


def as_painted(light: tuple, moonlit: bool = True) -> bool:
    """Whether relight leaves every colour, lamps included, exactly as painted.

    True in clear full daylight, and all night for a scene painted at night."""
    light = Light(*light)
    return (sun_low(light.elevation) == 0 and not light.cloud and not light.fog
            and not (moonlit and night_amount(light.elevation)))


def relight(rgb, light: tuple, glow: bool = False, moonlit: bool = True) -> np.ndarray:
    """Light 8-bit colours for the sun, the moon and the weather; floats on the same scale, not yet clipped.

    Glowing pixels (windows, lanterns, lava) keep their brightness after dark
    and warm up instead of turning to moonlight. A scene that is not moonlit
    keeps its painted colours all night. Cloud greys the day and hides the
    moon; fog veils everything, lamps a little less."""
    elevation, rising, moon, cloud, fog = Light(*light)
    rgb = np.asarray(rgb, np.float32)
    low = sun_low(elevation)*(1 - cloud)  # cloud hides the low sun's colour too
    day = overcast(rgb, cloud) if cloud else rgb
    lit = day*(1 - .15*low)*(1 - low*(1 - (DAWN if rising else DUSK)))
    night = night_amount(elevation)
    if night and moonlit:
        lit += ((rgb*.946 + LAMPLIGHT*.14 if glow else moonlight(rgb, moon*(1 - cloud))) - lit)*night
    if fog:
        mist = relight(FOG, Light(elevation, rising, moon, cloud), moonlit=moonlit)
        lit += (mist - lit)*fog*(.25 if glow else .5)
    return lit


_CODES = np.arange(65536, dtype=np.uint32)
_R5, _G6, _B5 = _CODES >> 11, _CODES >> 5 & 63, _CODES & 31
_LEVELS = np.array([31, 63, 31], np.float32)
_RGB8 = np.stack([_R5, _G6, _B5], axis=1)*(255/_LEVELS)  # every RGB565 colour, on the 8-bit scale
# 16-bit colour has few dark levels, and a night sky would show them as bands.
# Each cell of a 2x2 pattern rounds a little differently, which averages them out.
DITHER = (-.375, .125, .375, -.125)  # by cell: row*2 + column
_LUT565: dict[tuple, np.ndarray] = {}
_LUT565_LOCK = threading.Lock()


def lut565(light: tuple, glow: bool = False, moonlit: bool = True) -> np.ndarray:
    """Relight an RGB565 pixel with one lookup: four tables of 65536, one per dither cell."""
    key = (Light(*light), glow, moonlit)
    tables = _LUT565.get(key)
    if tables is None:
        levels = np.clip(relight(_RGB8, light, glow, moonlit), 0, 255)*(_LEVELS/255)
        tables = np.empty((4, 65536), np.uint16)
        for cell, offset in enumerate(DITHER):
            r, g, b = np.clip(np.floor(levels + .5 + offset), 0, _LEVELS).astype(np.uint16).T
            tables[cell] = r << 11 | g << 5 | b
        with _LUT565_LOCK:  # the lighter below fills them in the background
            while len(_LUT565) >= 48:
                _LUT565.pop(next(iter(_LUT565)))  # the oldest
            _LUT565[key] = tables
    return tables


class Lighter:
    """Makes lookup tables in the background: a set takes longer than a frame of video lasts.

    While the light moves, the picture keeps the last light whose tables are ready."""

    def __init__(self):
        self.light: Light | None = None
        self.goal: Light | None = None  # the light the tables are being made for
        self.working: threading.Thread | None = None

    def settle(self, light: Light, loops: list[Loop]) -> Light:
        """The light to draw with now, on its way to the one asked for."""
        if self.working is not None and not self.working.is_alive():
            self.light, self.working = self.goal, None  # a step nearer, even if the light has moved on since
        missing = [key for loop in loops for key in loop.tables(light) if key not in _LUT565]
        if self.light is None or not missing:
            self.light = light
        elif self.working is None:
            self.goal = light
            self.working = threading.Thread(target=lambda: [lut565(*key) for key in missing], daemon=True)
            self.working.start()
        return self.light


def brighter565(pixels: np.ndarray, colours: np.ndarray) -> np.ndarray:
    """RGB565 pixels raised to at least the given 8-bit colours."""
    r, g, b = (colours*(_LEVELS/255)).astype(np.uint16).T
    return (np.maximum(pixels >> 11, r) << 11 | np.maximum(pixels >> 5 & 63, g) << 5
            | np.maximum(pixels & 31, b))


def to565(rgb: np.ndarray, dither: np.ndarray | float = 0.) -> np.ndarray:
    """8-bit colours as floats, rounded to RGB565 codes, nudged by a dither offset per pixel if given."""
    levels = np.asarray(rgb)*(_LEVELS/255) + .5 + np.asarray(dither)[..., None]
    r, g, b = np.moveaxis(np.clip(np.floor(levels), 0, _LEVELS).astype(np.uint16), -1, 0)
    return r << 11 | g << 5 | b


_BLENDS: dict[tuple, np.ndarray] = {}


def blend565(colour, alpha: float) -> np.ndarray:
    """A table that mixes any RGB565 pixel with a colour: how raindrops and snowflakes are drawn."""
    key = (tuple(np.round(colour).astype(int)), alpha)
    table = _BLENDS.get(key)
    if table is None:
        if len(_BLENDS) > 16:
            _BLENDS.clear()
        table = _BLENDS[key] = to565(_RGB8 + (np.asarray(colour, np.float32) - _RGB8)*alpha)
    return table


_FLASH: list[np.ndarray] = []


def flash565() -> np.ndarray:
    """A table that lights any RGB565 pixel as a lightning flash would."""
    if not _FLASH:
        _FLASH.append(to565(_RGB8*1.15 + 35))
    return _FLASH[0]


def same_colour565(pixels: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Where RGB565 pixels are within a couple of levels of a reference."""
    same = np.ones(pixels.shape, bool)
    for shift, mask, slack in ((11, 31, 2), (5, 63, 4), (0, 31, 2)):
        same &= np.abs((pixels >> shift & mask).astype(np.int16)
                       - (reference >> shift & mask).astype(np.int16)) <= slack
    return same


@dataclass
class Stars:
    """Points of light in a scene's clear sky, for the night."""
    index: np.ndarray   # flat pixel indices
    level: np.ndarray   # brightness of each, 0 to 1
    pace: np.ndarray    # twinkle, in radians per second
    offset: np.ndarray  # where in its twinkle each one starts

    def light(self, seconds: float, strength: float) -> np.ndarray:
        """Their 8-bit colours at a moment."""
        twinkle = .8 + .2*np.sin(seconds*self.pace + self.offset)
        return np.minimum(self.level*twinkle*strength, 1)[:, None]*STARLIGHT


def clear_sky(rgb: np.ndarray) -> np.ndarray:
    """Where a daylight picture shows smooth, clear blue sky: room for stars and the moon.

    Sky is what a column reaches from near the top through blue and cloud. Only
    smooth blue counts, and only above the middle of the picture, which keeps
    stars off clouds and peaks and, where sea meets sky, off the water."""
    height, width = rgb.shape[:2]
    value = rgb.astype(np.int32)
    r, g, b = value[..., 0], value[..., 1], value[..., 2]
    blue = (b > r + 20) & (b >= g) & (b > 110)
    through = blue | (value @ np.array([77, 150, 29]) > 140*256)  # blue, or bright like cloud
    started = np.logical_or.accumulate(through, axis=0)
    ended = np.logical_or.accumulate(started & ~through, axis=0)
    clear = started & ~ended & (np.argmax(through, axis=0) < height//4) & blue
    for shift in ((0, 3), (3, 0), (0, -3), (-3, 0)):  # smooth: no texture and no edge
        clear &= np.abs(b - np.roll(b, shift, (0, 1))) < 12
    for shift in ((0, 2), (2, 0), (0, -2), (-2, 0)):  # and a little way inside it
        clear &= np.roll(clear, shift, (0, 1))
    clear[int(.55*height):] = clear[:, :2] = clear[:, -2:] = False
    return clear


def find_stars(rgb: np.ndarray, clear: np.ndarray | None = None) -> Stars | None:
    """Scatter stars over the clear sky of a daylight picture, thinning out towards the horizon.

    None if the picture shows little sky."""
    height, width = rgb.shape[:2]
    clear = clear_sky(rgb) if clear is None else clear
    horizon = int(.55*height)
    rows, columns = np.nonzero(clear)
    if len(rows) < 2000:
        return None
    rng = np.random.default_rng(7)
    chance = (1 - rows/horizon)**1.5
    count = min(900, len(rows)//700)
    picks = rng.choice(len(rows), count, replace=False, p=chance/chance.sum())
    index = rows[picks]*width + columns[picks]
    level = np.clip(rng.pareto(2.2, count)*.25 + .25, 0, 1)
    pace, offset = rng.uniform(1, 3, count), rng.uniform(0, 2*math.pi, count)
    big = level > .7  # the brightest are two pixels square
    index = np.concatenate([index] + [index[big] + shift for shift in (1, width, width+1)])
    level, pace, offset = (np.concatenate([values] + [values[big]]*3) for values in (level, pace, offset))
    return Stars(index, level, pace, offset)


_TILES: dict[tuple, np.ndarray] = {}


def tiled(size: int, shape: tuple[int, int]) -> np.ndarray:
    key = (size, shape)
    if key not in _TILES:
        height, width = shape
        _TILES[key] = np.tile(fastpixels.bayer(size), (height//size+1, width//size+1))[:height, :width]
    return _TILES[key]


# The moon and the weather --------------------------------------------------

MOON_RADIUS = 26  # pixels on a 1080-line screen: larger than life, to read across a room
MOON = np.array([236, 238, 242], np.float32)
HALO = np.array([150, 170, 215], np.float32)
# Seas of the near side as (x, y, size, depth) on the unit disc, north up.
MARIA = ((-.55, -.05, .34, .22), (-.25, -.42, .26, .25), (.22, -.38, .17, .22), (.35, -.05, .21, .22),
         (.68, -.3, .11, .25), (.55, .22, .14, .2), (-.2, .35, .17, .18), (-.45, .42, .1, .2))
_MOONS: dict[tuple, tuple] = {}


def moon_disc(phase: float, bright_side: float, radius: int = MOON_RADIUS):
    """The moon's 8-bit colours, how much of it covers the sky, and its halo, on a square patch.

    The lit part faces the sun (bright_side, degrees clockwise from up). The
    rest lets the night sky through, brightened a little by earthshine.
    Phase is 0 for full, 180 for new."""
    key = (round(phase), round(bright_side/2)*2, radius)
    if key not in _MOONS:
        if len(_MOONS) > 8:
            _MOONS.clear()
        half = 3*radius
        y, x = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float32)
        distance = np.hypot(x, y)
        u, v = x/radius, y/radius
        albedo = np.ones_like(u)
        for sea_x, sea_y, size, depth in MARIA:
            albedo -= depth*np.exp(-((u - sea_x)**2 + (v - sea_y)**2)/size**2)
        rim = np.sqrt(np.clip(1 - u*u - v*v, 0, 1))
        turn = math.radians(bright_side)
        towards, across = u*math.sin(turn) - v*math.cos(turn), u*math.cos(turn) + v*math.sin(turn)
        terminator = -math.cos(math.radians(phase))*np.sqrt(np.clip(1 - across**2, 0, 1))
        lit = np.clip((towards - terminator)/.08 + .5, 0, 1)
        colour = MOON*(albedo*(.8 + .2*rim))[..., None]
        cover = np.clip(radius + .5 - distance, 0, 1)*(lit + .07*(1 - lit))
        halo = (1 + math.cos(math.radians(phase)))/2*.3*np.exp(-np.maximum(distance - radius, 0)/(.9*radius))
        _MOONS[key] = colour, cover, halo
    return _MOONS[key]


def moon_room(sky: np.ndarray, radius: int = MOON_RADIUS) -> np.ndarray:
    """Where the moon's centre can go: the disc and a margin around it lie in clear sky."""
    height, width = sky.shape
    side = 2*(radius + 4) + 1
    total = np.zeros((height + 1, width + 1), np.int32)
    total[1:, 1:] = sky.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
    inside = total[side:, side:] - total[:-side, side:] - total[side:, :-side] + total[:-side, :-side]
    room = np.zeros_like(sky)
    room[side//2:side//2 + inside.shape[0], side//2:side//2 + inside.shape[1]] = inside == side*side
    return room


def moon_spot(sky: np.ndarray, moon: Moon, room: np.ndarray | None = None) -> tuple[int, int] | None:
    """Where the moon shows in a picture's clear sky, or None while it is down or no sky is near.

    Every picture is taken to face south: the moon rises on the left, sets on
    the right and stands as high above the horizon as it really is. If cloud,
    a peak or a tree stands there, it shows in the nearest clear sky instead."""
    if moon.altitude < 1 or not 75 <= moon.azimuth <= 285:
        return None
    room = moon_room(sky) if room is None else room
    height, width = sky.shape
    rows = np.flatnonzero(sky.any(axis=1))
    if not len(rows):
        return None
    horizon = rows[-1]
    x = round(width*(.5 + (moon.azimuth - 180)/210))
    y = round(horizon - (horizon - MOON_RADIUS)*min(1, moon.altitude/55))
    reach, stride = width//8, 3
    left = max(0, x - reach)
    ys, xs = np.nonzero(room[::stride, left:x + reach + 1:stride])
    if not len(ys):
        return None
    ys, xs = ys*stride, xs*stride + left
    nearest = np.argmin((xs - x)**2 + (ys - y)**2)
    return int(xs[nearest]), int(ys[nearest])


_LAYERS: dict[tuple, np.ndarray] = {}


def moon_layer(moon: Moon, strength: float, cells: tuple[int, int], patch: tuple[slice, slice]) -> np.ndarray:
    """The disc and its halo as a layer for fastpixels.overlay: the same for minutes, and drawn many times a second.

    Dithered like the night sky, so that the halo does not band."""
    key = (round(moon.phase), round(moon.bright_side/2), strength, cells, *(side.indices(1000)[:2] for side in patch))
    if key not in _LAYERS:
        _LAYERS.clear()
        colour, cover, halo = (part[patch] for part in moon_disc(moon.phase, moon.bright_side))
        halo, cover = (halo*strength)[..., None], (cover*strength)[..., None]
        rows, columns = np.ogrid[cells[0]:cells[0] + cover.shape[0], cells[1]:cells[1] + cover.shape[1]]
        dither = np.array(DITHER)[(fastpixels.bayer(2)[rows % 2, columns % 2])][..., None]
        add = (HALO*halo*(1 - cover) + colour*cover)*(_LEVELS/255) + .5 + dither
        _LAYERS[key] = np.concatenate([(1 - halo)*(1 - cover), add], axis=2).astype(np.float32)
    return _LAYERS[key]


def draw_moon(image: np.ndarray, spot: tuple[int, int], moon: Moon, strength: float,
              frame: np.ndarray | None = None, first: np.ndarray | None = None) -> None:
    """Draw the moon into an RGB565 picture.

    Given the loop's current and first frames, it hides behind whatever
    passes in front of it, such as balloons and birds."""
    half = 3*MOON_RADIUS
    x, y = spot
    top, left = max(0, y - half), max(0, x - half)
    bottom, right = min(image.shape[0], y + half + 1), min(image.shape[1], x + half + 1)
    patch = (slice(top - y + half, bottom - y + half), slice(left - x + half, right - x + half))
    layer = moon_layer(moon, round(strength, 3), (top % 2, left % 2), patch)
    fastpixels.overlay(image, top, left, layer, frame, first)


def lightning(seconds: float) -> float:
    """How bright a lightning flash is at a moment: a double flicker every few seconds, 0 between."""
    bucket = int(seconds//9)
    rng = np.random.default_rng(bucket)
    if rng.random() > .6:
        return 0.
    since = seconds - bucket*9 - rng.uniform(0, 8)
    return 1. if 0 <= since < .15 else .5 if .3 <= since < .45 else 0.


class Precipitation:
    """Rain and snow over a picture: the same drops on every pass, so they fall smoothly.

    Drops fall straight, or slant with the wind, and are mixed into the picture
    so that it shows through them. Their colour is lit like the picture.
    Sizes are for a 1080-line screen seen from across a room."""
    COUNT = 2400

    def __init__(self, width: int, height: int):
        rng = np.random.default_rng(5)
        self.size = width, height
        self.x, self.y = rng.random(self.COUNT), rng.random(self.COUNT)
        self.pace = rng.uniform(.8, 1.25, self.COUNT)
        self.near = rng.random(self.COUNT) < .3
        self.sway = rng.uniform(0, 2*math.pi, self.COUNT)
        self.flake = rng.choice([2, 2, 3, 3, 4, 5], self.COUNT)

    def draw(self, image: np.ndarray, seconds: float, weather: Weather, light: Light) -> None:
        """Draw the rain and snow of a moment into the picture."""
        if weather.rain:
            self._rain(image, seconds, weather, light)
        if weather.snow:
            self._snow(image, seconds, weather, light)

    @staticmethod
    def _colour(painted: np.ndarray, light: Light) -> np.ndarray:
        """Drops lit like the picture, but brighter after dark: they catch every light there is."""
        return np.clip(relight(painted, light)*(1 + .7*night_amount(light.elevation)), 0, 255)

    def _rain(self, image, seconds, weather, light) -> None:
        width, height = self.size
        count = int(self.COUNT*weather.rain)
        slant = .35*weather.wind  # pixels sideways for each pixel down
        colour = self._colour(RAIN, light)
        for near, length, speed, alpha in ((False, 28, 1400, .3), (True, 56, 2200, .45)):
            drops = np.flatnonzero(self.near[:count] == near)
            fall = height + length
            top = (self.y[drops]*fall + speed*self.pace[drops]*seconds) % fall - length
            left = self.x[drops]*width*1.4 - width*.2 + slant*top
            down = np.tile(np.arange(length), 2 if near else 1)
            across = np.floor(slant*down) + np.arange(len(down))//length  # a near drop is two pixels wide
            fastpixels.stamp(image, np.floor(left), np.floor(top), across, down, blend565(colour, alpha))

    def _snow(self, image, seconds, weather, light) -> None:
        width, height = self.size
        count = int(self.COUNT*.8*weather.snow)
        size, pace = self.flake[:count], self.pace[:count]
        fall = height + 12
        rows = (self.y[:count]*fall + (25 + 40*size)*pace*seconds) % fall - 6  # nearer flakes are bigger and faster
        sway = (4 + 4*size)*np.sin(.7*pace*seconds + self.sway[:count])
        columns = (self.x[:count]*width*1.4 - width*.2 + .5*weather.wind*rows + sway) % width
        colour = self._colour(SNOW, light)
        core, rim = blend565(colour, .9), blend565(colour, .4)
        for side in np.unique(size):
            flakes = size == side
            left, top = np.floor(columns[flakes]), np.floor(rows[flakes])
            down, across = np.divmod(np.arange(side*side), side)
            fastpixels.stamp(image, left, top, across, down, core)
            edge = np.arange(side)  # a soft edge, so a flake looks round
            before, after = np.full(side, -1), np.full(side, side)
            fastpixels.stamp(image, left, top, np.concatenate([edge, edge, before, after]),
                             np.concatenate([before, after, edge, edge]), rim)


# Words on the picture ------------------------------------------------------

class Caption:
    """A line of words near the bottom of the picture: what is being typed, and the frame's replies."""
    FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    TYPING = "› "  # starts a line that is being typed
    PLATE, INK = np.array([10, 14, 20], np.float32), np.array([245, 246, 248], np.float32)

    def __init__(self, height: int):
        size = max(12, height//30)
        try:
            self.font = ImageFont.truetype(self.FONT, size)
        except OSError:
            self.font = ImageFont.load_default(size)
        self.size, self.margin = size, height//18
        self.text, self.until = "", 0.
        self.drawn, self.shape = None, None  # the words last laid out, and how

    def say(self, text: str, seconds: float, now: float) -> None:
        self.text, self.until = text, now + seconds

    def showing(self, now: float) -> str:
        """The words to show now, if any."""
        if now >= self.until:
            self.text = ""
        return self.text

    def _lines(self, room: float) -> list[str]:
        """The words in lines that fit. Of a line being typed only the end is kept: that is where the typing is."""
        text = self.text
        if text.startswith(self.TYPING):
            while len(text) > 1 and self.font.getlength(text) > room:
                text = "…" + text[2:]
            return [text]
        lines = [""]
        for word in text.split():
            longer = f"{lines[-1]} {word}".strip()
            if self.font.getlength(longer) <= room or not lines[-1]:
                lines[-1] = longer
            elif len(lines) == 3:
                lines[-1] += " …"
                break
            else:
                lines.append(word)
        for index, line in enumerate(lines):
            while len(line) > 1 and self.font.getlength(line) > room:
                line = line[:-2] + "…"
            lines[index] = line
        return lines

    def _layout(self, width: int) -> tuple:
        """The size of the plate, which of its pixels are plate and which are ink, and how much ink."""
        pad, step = self.size//2, self.size*4//3
        lines = self._lines(width - 2*self.margin - 4*pad)
        box = round(max(map(self.font.getlength, lines))) + 4*pad, step*(len(lines) - 1) + self.size + 2*pad
        plate, ink = Image.new("1", box), Image.new("L", box)
        ImageDraw.Draw(plate).rounded_rectangle((0, 0, box[0] - 1, box[1] - 1), self.size, fill=1)
        for index, line in enumerate(lines):
            ImageDraw.Draw(ink).text((2*pad, pad + self.size//2 + step*index), line, font=self.font, fill=255, anchor="lm")
        ink = np.asarray(ink)
        return box, np.nonzero(np.asarray(plate)), np.nonzero(ink), ink[ink > 0, None]/np.float32(255)

    def draw(self, image: np.ndarray) -> None:
        """Draw the words into the picture."""
        if self.drawn != (self.text, image.shape):
            self.drawn, self.shape = (self.text, image.shape), self._layout(image.shape[1])
        (width, height), plate, ink, cover = self.shape
        top, left = image.shape[0] - self.margin - height, (image.shape[1] - width)//2
        area = image[top:top + height, left:left + width]
        area[plate] = blend565(self.PLATE, .65)[area[plate]]
        behind = _RGB8[area[ink]]
        area[ink] = to565(behind + (self.INK - behind)*cover)


# Decoded loops -----------------------------------------------------------

@dataclass(eq=False)  # compared by identity: the run loop asks "is this the loop on screen?"
class Loop:
    frames: np.ndarray            # (count, height, width) RGB565
    ends: list[int]               # when each frame ends, in ms from the loop start
    glow: np.ndarray | None = None  # flat indices of pixels that glow at night
    moonlit: bool = True          # False for a scene painted at night, which stays as it is
    stars: Stars | None = None
    clear: np.ndarray | None = None  # (frame, star): nothing is passing in front of the star
    sky: np.ndarray | None = None    # clear sky in the first frame, where the moon can show
    weather: bool = True             # False for a scene that keeps its own weather

    def __post_init__(self):
        if self.glow is not None:
            rows, columns = np.divmod(self.glow, self.frames.shape[2])
            self.glow_cell = rows % 2*2 + columns % 2
        self.room = None  # moon_room(sky), worked out on the first night
        self.spot = None  # the moon and its place in the picture, for as long as it stands there

    def frame_at(self, seconds: float) -> int:
        return bisect.bisect_right(self.ends, int(seconds*1000) % self.ends[-1])

    def until_next(self, seconds: float) -> float:
        """Seconds until the next frame is due."""
        into = seconds*1000 % self.ends[-1]
        return (self.ends[min(bisect.bisect_right(self.ends, into), len(self.ends) - 1)] - into)/1000

    def frame(self, seconds: float) -> np.ndarray:
        return self.frames[self.frame_at(seconds)]

    def weathered(self, light: tuple) -> Light:
        """The light on this scene: without the weather if it keeps its own."""
        light = Light(*light)
        return light if self.weather else light._replace(cloud=0., fog=0.)

    def tables(self, light: tuple) -> list[tuple]:
        """The arguments of every lut565 that showing it in this light takes."""
        light = self.weathered(light)
        if as_painted(light, self.moonlit) and not self.twinkles(light):
            return []
        return [(light, glow, self.moonlit) for glow in (False, True)[:1 if self.glow is None else 2]]

    def twinkles(self, light: tuple) -> bool:
        """Whether the picture changes between its frames: stars are out."""
        return self.stars is not None and star_strength(self.weathered(light)) > 0

    def lit(self, seconds: float, light: tuple, moon: Moon | None = None, flash: float = 0.) -> np.ndarray:
        """The frame showing at a moment, lit, with the moon and a lightning flash if given.

        In clear daylight it is the decoded frame itself: don't modify it."""
        light = self.weathered(light)
        index = self.frame_at(seconds)
        source = self.frames[index]
        if as_painted(light, self.moonlit) and not self.twinkles(light):
            image = source
        else:
            image = self._relit(seconds, index, light, moon)
        if flash and self.weather:
            image = fastpixels.blend(image, flash565()[source], .85*flash)
        return image

    def _relit(self, seconds: float, index: int, light: Light, moon: Moon | None) -> np.ndarray:
        source = self.frames[index]
        tables = lut565(light, moonlit=self.moonlit)
        image = fastpixels.light(source, tables)
        flat = image.reshape(-1)
        if self.glow is not None:
            lamps = lut565(light, True, self.moonlit)
            flat[self.glow] = lamps[self.glow_cell, source.reshape(-1)[self.glow]]
        strength = star_strength(light)
        if self.stars is not None and strength:
            colours = self.stars.light(seconds, strength)
            if self.clear is not None:
                colours *= self.clear[index][:, None]
            flat[self.stars.index] = brighter565(flat[self.stars.index], colours)
        # The moon rises a little before the stars come out, and cloud and fog hide it.
        shows = min(1, max(0, (-light.elevation - 2)/6))*(1 - light.cloud)*(1 - light.fog)
        if moon is not None and self.sky is not None and self.moonlit and shows > .02:
            if self.room is None:
                self.room = moon_room(self.sky)
            if self.spot is None or self.spot[0] != moon:
                self.spot = moon, moon_spot(self.sky, moon, self.room)
            if (spot := self.spot[1]) is not None:
                draw_moon(image, spot, moon, shows, source, self.frames[0])
        return image


def fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Scale to cover the screen and crop the overflow; pixel art keeps hard edges."""
    if image.size == size:
        return image
    scale = max(size[0]/image.width, size[1]/image.height)
    method = Image.Resampling.NEAREST if scale >= 3 else Image.Resampling.LANCZOS
    image = image.resize((math.ceil(image.width*scale), math.ceil(image.height*scale)), method)
    left, top = (image.width-size[0])//2, (image.height-size[1])//2
    return image.crop((left, top, left+size[0], top+size[1]))


def video_ms(index: int, clip: video.Clip) -> int:
    """When a picture of a video starts, in ms from the first."""
    return round(index*1000/clip.rate)


def read_frames(path: Path, size: tuple[int, int], limit: int = MAX_FRAMES):
    """(count at most, iterator of (RGB array, duration ms)) for a still, an animation or a video."""
    if video.is_video(path):
        clip = video.probe(path, min(limit, video.MOST_FRAMES))
        return clip.count, ((picture, video_ms(index + 1, clip) - video_ms(index, clip))
                            for index, picture in enumerate(video.pictures(path, size, clip)))
    media = Image.open(path)
    total = getattr(media, "n_frames", 1)
    stride = max(1, math.ceil(total/limit))

    def frames():
        with media:
            for index in range(0, total, stride):
                media.seek(index)
                frame = media.convert("RGB")  # WebP sets the duration on decoding.
                # Browsers treat GIF delays under 20 ms as 100 ms; so do we.
                duration = media.info.get("duration") or 100
                duration = (duration if duration >= 20 else 100)*stride if total > 1 else 1000
                yield np.asarray(fit(frame, size)), duration
    return len(range(0, total, stride)), frames()


def read_glow(path: Path, size: tuple[int, int]) -> Image.Image | None:
    if not path.exists():
        return None
    with Image.open(path) as mask:
        return fit(mask.convert("L"), size)


class Cancelled(Exception):
    """Another scene is wanted now."""


def memory(kind: str) -> int:
    """MemTotal or MemAvailable in bytes. Plenty where the system does not say."""
    try:
        return next(int(line.split()[1])*1024 for line in open("/proc/meminfo") if line.startswith(kind + ":"))
    except (OSError, StopIteration):
        return 1 << 50


def decode_loop(name: str, path: Path, size: tuple[int, int], limit: int = MAX_FRAMES, wanted=lambda: True,
                spare: int = 0) -> Loop:
    """Read a whole scene. Raises Cancelled between two frames once it is not wanted any more, and
    MemoryError if fewer than spare bytes would be left: a Pi out of memory stands still until it is restarted."""
    def paced(items):
        for item in items:
            if not wanted():
                raise Cancelled
            if spare and memory("MemAvailable") < spare/2:  # something else has taken it since
                raise MemoryError
            yield item

    def room(count):
        if spare and memory("MemAvailable") < count*size[0]*size[1]*2 + spare:
            raise MemoryError
        return np.empty((count, size[1], size[0]), np.uint16)
    filmed = video.is_video(path)
    count, frames = read_frames(path, size, 1 if filmed else limit)
    first, duration = next(frames)
    sky = clear_sky(first) if shows_sky(path) else np.zeros(first.shape[:2], bool)
    stars = find_stars(first, sky)
    if filmed:
        clip = video.probe(path, min(limit, video.MOST_FRAMES))
        packed, pictures = room(clip.count), video.packed(path, size, clip)
        ends = []
        for index, picture in enumerate(paced(pictures)):
            packed[index] = picture
            ends.append(video_ms(index + 1, clip))
        count = len(ends)
        packed = packed[:count]
    else:
        packed = room(count)
        packed[0], ends = fastpixels.pack(first), [duration]
        for index, (pixels, duration) in enumerate(paced(frames), 1):
            packed[index] = fastpixels.pack(pixels)
            ends.append(ends[-1] + duration)
    mask = read_glow(glow_path(name, path), size)
    glow = None if mask is None else np.flatnonzero(np.asarray(mask) > 127)
    clear = None
    if stars is not None and count > 1:
        # A star shows only while its patch of sky looks as it did in the first frame,
        # so balloons, birds and snow pass in front of it.
        behind = packed.reshape(count, -1)[:, stars.index]
        clear = same_colour565(behind, behind[0])
    return Loop(packed, ends, glow, not keeps_its_light(name, path), stars, clear,
                None if stars is None else sky, not keeps_its_weather(name, path))


class LoopCache:
    """Decoded loops, filled in the background one at a time: each can take 1.2 GB.

    Loops are kept per version of a scene's files, so a replaced picture decodes afresh."""
    AGAIN = 30  # seconds before another try, when a decode took too long
    LOOK = 5    # and when there was too little memory: the loop on the wall may be gone by then

    def __init__(self, pictures: Pictures, size: tuple[int, int]):
        self.pictures, self.size = pictures, size
        self.spare = memory("MemTotal")//10  # to stay free for everything else on the computer
        self.loops: dict[tuple, Loop] = {}
        self.stills: dict[tuple, Loop] = {}  # the first frame of the loop that was begun last
        self.failed: list[tuple] = []  # (name, version, why) of files that cannot be shown
        self.resting: dict[tuple, float] = {}  # when to try again
        self.wanted: tuple | None = None
        self.worker: threading.Thread | None = None
        self.lock = threading.Lock()

    def key(self, name: str) -> tuple:
        return name, self.pictures.versions.get(name)

    def get(self, name: str) -> Loop | None:
        """The decoded loop, if it is there."""
        return self.loops.get(self.key(name))

    def still(self, name: str) -> Loop | None:
        """Its first frame, which is there long before the loop."""
        return self.stills.get(self.key(name))

    def preview(self, name: str) -> Loop:
        """Something to show at once, when nothing is on the screen: its first frame, or black."""
        try:
            return decode_loop(name, self.pictures.library[name], self.size, 1)
        except Exception as error:  # the background decode will say so too, and why
            print(f"No preview of {name}: {error}", file=sys.stderr, flush=True)
            return Loop(np.zeros((1, self.size[1], self.size[0]), np.uint16), [1000])

    def decode(self, name: str | None) -> None:
        """The scene to work on now, in place of any other; None to stop."""
        key = None if name is None else self.key(name)
        with self.lock:
            if key is not None and (key in self.loops or time.monotonic() < self.resting.get(key, 0)):
                key = None
            self.wanted = key
            if key is not None and self.worker is None:
                self.worker = threading.Thread(target=self._work, daemon=True)
                self.worker.start()

    def keep(self, names) -> None:
        """Let go of every other loop."""
        keys = {self.key(name) for name in names}
        with self.lock:
            for key in set(self.loops) - keys:
                del self.loops[key]

    def _work(self) -> None:
        while True:
            with self.lock:
                key = self.wanted
                if key is None or key in self.loops:
                    self.wanted = self.worker = None
                    return
            try:
                if key not in self.stills:
                    self.stills = {key: decode_loop(key[0], key[1][0], self.size, 1)}
                loop = decode_loop(key[0], key[1][0], self.size, wanted=lambda: self.wanted == key, spare=self.spare)
            except Cancelled:
                continue
            except (MemoryError, subprocess.TimeoutExpired) as error:  # the file may be fine
                if key not in self.resting:
                    print(f"Cannot decode {key[0]} now: {type(error).__name__}", file=sys.stderr, flush=True)
                with self.lock:
                    self.resting = {key: time.monotonic() + (self.LOOK if isinstance(error, MemoryError) else self.AGAIN)}
                    if self.wanted == key:
                        self.wanted = None
                continue
            except Exception as error:  # a broken file must not stop the frame
                with self.lock:
                    self.failed.append((*key, error))
                    if self.wanted == key:
                        self.wanted = None
                continue
            with self.lock:
                self.loops[key] = loop
                if self.wanted == key:
                    self.wanted = None


# Display -----------------------------------------------------------------

def screen_view(buffer, width: int, height: int, stride: int, xoffset: int, yoffset: int):
    """The visible RGB565 area of a framebuffer mapping, honouring stride and pan offsets."""
    return np.ndarray((height, width), "<u2", buffer, yoffset*stride + xoffset*2, (stride, 2))


class Framebuffer:
    """RGB565 fbdev output, held by one process at a time; restores the screen on close."""

    def __init__(self, device: str):
        self.file = open(device, "r+b", buffering=0)
        try:
            fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.file.close()
            raise SystemExit(f"{device} is in use by another pixel-frame, probably the service. "
                             "Stop it first: pixel-frame stop")
        var = bytearray(160)
        fcntl.ioctl(self.file, FBIOGET_VSCREENINFO, var, True)
        self.width, self.height, _, _, xoffset, yoffset, bpp = struct.unpack_from("7I", var)
        if bpp != 16 or struct.unpack_from("9I", var, 32) != (11, 5, 0, 5, 6, 0, 0, 5, 0):
            raise SystemExit("The framebuffer must be RGB565 (16 bits per pixel); try --tty.")
        stride = int((Path("/sys/class/graphics")/Path(device).name/"stride").read_text())
        self.map = mmap.mmap(self.file.fileno(), stride*(self.height+yoffset))
        self.original = self.map[:]
        self.screen = screen_view(self.map, self.width, self.height, stride, xoffset, yoffset)
        # Earlier versions switched the display off at night, and a run killed then left it off.
        try:
            fcntl.ioctl(self.file, FBIOBLANK, FB_BLANK_UNBLANK)
        except OSError:
            pass

    def show(self, image: np.ndarray) -> None:
        np.copyto(self.screen, image)

    def close(self) -> None:
        self.screen = None
        self.map[:] = self.original
        self.map.close()
        self.file.close()


class Console:
    """Keep the kernel console from drawing over the picture.

    On a virtual terminal (the service runs on tty1) switch it to graphics mode
    and pause while another terminal is shown, so Ctrl+Alt+F2 still reaches a
    login prompt. The kernel ignores that key on a graphics console unless its
    program takes part in switching, so the frame does: it lets the screen go
    between two pictures. Started over SSH, only hide the visible console's cursor."""

    def __init__(self):
        self.vt = self.cursor = None
        self.leaving = False  # another console asked for the screen
        try:
            name = os.ttyname(0)
        except OSError:
            name = ""
        if name.startswith("/dev/tty") and name[8:].isdigit():
            try:
                fcntl.ioctl(0, KDSETMODE, KD_GRAPHICS)
                self.vt = name[5:]
            except OSError:
                pass
            else:
                signal.signal(signal.SIGUSR1, self._asked_to_leave)
                signal.signal(signal.SIGUSR2, self._back)
                try:
                    fcntl.ioctl(0, VT_SETMODE, struct.pack("bbhhh", VT_PROCESS, 0,
                                                           signal.SIGUSR1, signal.SIGUSR2, 0))
                except OSError as error:
                    print(f"Ctrl+Alt+F2 will not work: {error}", file=sys.stderr, flush=True)
                return
        try:
            self.cursor = os.open("/dev/" + self.active(), os.O_WRONLY | os.O_NOCTTY)
            os.write(self.cursor, b"\x1b[?25l")
        except OSError:
            self.cursor = None

    def _asked_to_leave(self, _signal, _frame) -> None:
        self.leaving = True  # let go in visible(), between two pictures, never halfway through one

    def _back(self, _signal, _frame) -> None:
        fcntl.ioctl(0, VT_RELDISP, VT_ACKACQ)

    @staticmethod
    def active() -> str:
        return Path("/sys/class/tty/tty0/active").read_text().strip()

    def _let_go(self) -> None:
        if self.leaving:
            self.leaving = False
            try:
                fcntl.ioctl(0, VT_RELDISP, 1)
            except OSError:
                pass  # the switch was called off

    def visible(self) -> bool:
        """Whether the frame may draw; first hands the screen over if another console asked."""
        self._let_go()
        return self.vt is None or self.active() == self.vt

    def restore(self) -> None:
        if self.vt is not None:
            self._let_go()
            fcntl.ioctl(0, VT_SETMODE, struct.pack("bbhhh", VT_AUTO, 0, 0, 0, 0))
            fcntl.ioctl(0, KDSETMODE, KD_TEXT)
        if self.cursor is not None:
            os.write(self.cursor, b"\x1b[?25h")
            os.close(self.cursor)


class Keyboard:
    """Typing on the console the frame runs on, such as through a KVM. The letters show on the picture."""
    PATIENCE = 20  # seconds after the last key before an unfinished line is forgotten

    def __init__(self):
        self.line, self.rest, self.touched = "", b"", 0.
        self.file = self.before = None
        try:
            if os.tcgetpgrp(0) != os.getpgrp():
                return  # started with & from a shell: the terminal is not ours
            self.before = termios.tcgetattr(0)
            quiet = termios.tcgetattr(0)
            quiet[3] &= ~(termios.ICANON | termios.ECHO)  # letter by letter
            if os.ttyname(0).removeprefix("/dev/tty").isdigit():
                quiet[3] &= ~termios.ISIG  # on the frame's own console Ctrl-C clears the line, not the wall
            quiet[6][termios.VMIN], quiet[6][termios.VTIME] = 0, 0
            termios.tcsetattr(0, termios.TCSANOW, quiet)
            self.file = 0
        except (termios.error, OSError):
            pass  # no terminal: started by a script

    def wait(self, seconds: float) -> None:
        """Sleep, but wake for a key."""
        if self.file is None:
            time.sleep(seconds)
            return
        try:
            select.select([self.file], [], [], seconds)
        except InterruptedError:
            pass

    def read(self, now: float) -> tuple[list[str], bool]:
        """(the lines finished since the last call, whether the line being typed changed)."""
        data = b""
        if self.file is not None:
            try:
                data = os.read(self.file, 1024)
            except BlockingIOError:
                pass
            except OSError:
                self.file = None  # the terminal went away
        if data:
            self.touched = now
            return self.type(data)
        if self.line and now - self.touched > self.PATIENCE:
            self.line = ""
            return [], True
        return [], False

    def type(self, data: bytes) -> tuple[list[str], bool]:
        """Take in what was typed: letters, backspace, Enter, and Escape or Ctrl-C to start over."""
        if data[:1] == b"\x1b":  # Escape, or an arrow or function key, which has no use here
            self.rest = b""
            if len(data) == 1:
                self.line = ""
            return [], len(data) == 1
        text, self.rest = self._decode(self.rest + data)
        lines = []
        for letter in text:
            if letter in "\r\n":
                if self.line.strip():
                    lines.append(self.line.strip())
                self.line = ""
            elif letter in "\x7f\b":
                self.line = self.line[:-1]
            elif letter == "\x03":
                self.line = ""
            elif letter.isprintable():
                self.line = (self.line + letter)[-300:]
        return lines, True

    @staticmethod
    def _decode(data: bytes) -> tuple[str, bytes]:
        """The whole letters, and the start of one whose other bytes are still to come."""
        for keep in range(min(3, len(data)) + 1):
            try:
                return data[:len(data) - keep].decode(), data[len(data) - keep:]
            except UnicodeDecodeError:
                pass
        return data.decode(errors="ignore"), b""

    def restore(self) -> None:
        if self.before is not None:
            try:
                termios.tcsetattr(0, termios.TCSANOW, self.before)
            except termios.error:
                pass


@dataclass
class Settings:
    seconds_per_scene: float = SECONDS_PER_SCENE
    crossfade: float = 3
    fps: float | None = None  # None: each picture at its own pace
    day_seconds: float | None = None  # a fast demo cycle instead of the clock
    night: tuple[int, int] = (23*60, 7*60)  # minutes of the day that night starts and ends
    start_scene: str | None = None
    place: tuple[float, float] | None = None  # (latitude, longitude) for the moon and the weather
    weather: str | None = None  # a preset to show instead of the live report
    remote: int | None = None  # port of the phone page, on this machine only

    def light(self, now: float) -> tuple[float, bool]:
        """The sun's elevation and whether it is rising, in the steps the lighting moves in.

        Full day outside the night hours. Inside them the sun sets in the first
        NIGHTFALL minutes and rises in the last. Elevation is rounded to an
        eighth of a degree and held at the edges of twilight."""
        if self.day_seconds:
            turn = 2*math.pi*now/self.day_seconds
            elevation, rising = 50*math.sin(turn), math.cos(turn) > 0
        else:
            local = time.localtime(now)
            start, end = self.night
            length = (end - start) % 1440
            into = (local.tm_hour*60 + local.tm_min + local.tm_sec/60 - start) % 1440
            if into >= length:
                return TWILIGHT, False
            elevation = TWILIGHT*(1 - 2*min(into, length - into)/NIGHTFALL)
            rising = into > length/2
        return round(max(-TWILIGHT, min(TWILIGHT, elevation))*8)/8, rising and abs(elevation) < TWILIGHT


class Frame:
    """The picture on the wall: puts the scenes, the light, the weather and the words together, one moment at a time.

    What is on the wall changes to the scene that is due once that is decoded, with a crossfade."""

    def __init__(self, pictures: Pictures, settings: Settings, size: tuple[int, int], now: float):
        self.pictures, self.settings = pictures, settings
        self.cache = LoopCache(pictures, size)
        self.sky = Sky(settings.place, PRESETS.get(settings.weather))
        self.asked_weather = "live"
        self.sun, self.lighter = Sun(), Lighter()
        self.falling = Precipitation(*size)
        self.caption = Caption(size[1])
        self.programme = Programme(pictures.library, settings.seconds_per_scene, settings.start_scene, now)
        self.control = Control(lambda: pictures.library, pictures.folder,
                               lambda name: keeps_its_weather(name, pictures.library[name]))
        self.scanned = time.monotonic()
        self.shown = ""                 # the scene on the wall
        self.loop: Loop | None = None   # and its loop
        self.old: Loop | None = None    # the loop it is fading from
        self.changed = 0.               # when that fade began
        self.trouble = ""               # the last failed painting told on the wall
        self.drawn = None  # what is on the screen; None when the next moment must be drawn

    def scan(self, now: float) -> None:
        """Take in the pictures added, replaced and removed."""
        before = set(self.pictures.library)
        fresh = self.pictures.scan()
        for name in sorted(before - set(self.pictures.library)):
            print(f"{time.strftime('%H:%M')} removed {name}", flush=True)
        for name in fresh:
            print(f"{time.strftime('%H:%M')} {'new' if name not in before else 'changed'} {name}", flush=True)
        painted = [name for name in fresh if name in self.control.painted]
        for name in painted:  # asked for, unlike a file that turns up: it comes on even during a stay
            self.control.painted.discard(name)
            self.programme.show(name, now)
        self.programme.show_next([name for name in fresh if name not in painted], now)
        self._follow(now)  # last: with nothing new to show, it keeps the scene on screen to the end of its slot

    def _follow(self, now: float) -> None:
        """Bring the programme in line with the pictures there are."""
        if list(self.pictures.library) != self.programme.names:
            self.programme.replace(self.pictures.library, now)

    def obey(self, now: float) -> None:
        """Do what was asked for since the last moment."""
        for ask in self.control.waiting():
            print(f"{time.strftime('%H:%M')} asked: {ask.kind} {ask.value}".rstrip(), flush=True)
            if ask.kind == "show" and ask.value in self.pictures.library:
                self.programme.show(ask.value, now)
            elif ask.kind == "next":
                self.programme.next(now)
            elif ask.kind == "stay":
                self.programme.stay(now)
            elif ask.kind == "normal":
                self.programme.resume()
            if ask.kind in ("time", "normal"):
                self.sun.ask(ask.value or "auto")
            if ask.kind in ("weather", "normal"):
                self.asked_weather = ask.value or "live"
                self.sky.ask(PRESETS.get(self.asked_weather))

    def _choose(self, now: float, tick: float) -> tuple[str, str]:
        """Bring on the scene that is due, if it is ready, and get the next one ready. Returns both names."""
        cache = self.cache
        while cache.failed:
            name, version, why = cache.failed.pop()
            self.pictures.reject(name, version, why)
            self._follow(now)
        due, after, remaining = self.programme.at(now)
        if self.old is not None and tick - self.changed >= self.settings.crossfade:
            self.old = None
        ready, still = cache.get(due), cache.still(due)
        # A scene asked for comes on as a still, and moves as soon as its loop is there.
        coming = ready or (still if due != self.shown else None)
        if self.loop is None:
            self.shown, self.loop = due, ready or cache.preview(due)
            print(f"{time.strftime('%H:%M')} {due}", flush=True)
        elif coming is not None and coming is not self.loop and self.old is None:
            if self.settings.crossfade:
                self.old, self.changed = self.loop, tick
            if due != self.shown:
                print(f"{time.strftime('%H:%M')} {due}", flush=True)
            self.shown, self.loop = due, coming
        # Two loops in memory at most: the one on the wall, with either the one it fades from or the one to come.
        if ready is None:
            cache.keep({self.shown})
            cache.decode(due if self.old is None or self.loop is still else None)
        else:
            soon = remaining < max(PRELOAD, self.settings.crossfade) and self.old is None
            cache.keep({due, after} if soon else {due})
            cache.decode(after if soon else None)
        return due, after

    def picture(self, now: float, tick: float) -> np.ndarray | None:
        """The picture for this moment (now by the clock, tick for motion), or None if the last one still stands."""
        if tick - self.scanned >= SCAN_SECONDS:
            self.scanned = tick
            self.scan(now)
        self.obey(now)
        if self.control.trouble != self.trouble:
            self.trouble = self.control.trouble
            self.caption.say(self.trouble, 12, tick)
        while not self.control.words.empty():
            text, seconds = self.control.words.get()
            if not self.caption.text.startswith(Caption.TYPING):  # not over a line being typed
                self.caption.say(text, seconds, tick)
        due, after = self._choose(now, tick)
        loop, old = self.loop, self.old

        weather, moon = self.sky.weather(now), self.sky.moon(now)
        light = Light(*self.sun.light(self.settings.light(now), tick), moonshine(moon),
                      step(weather.cloud), step(weather.fog))
        light = self.lighter.settle(light, [loop] if old is None else [loop, old])
        changing = due != self.shown
        self.control.status = Status(self.shown, due if changing else after, changing, self.programme.staying,
                                     self.sun.asked, self.asked_weather, weather.describe())

        flash = lightning(tick) if weather.storm else 0.
        pouring = bool(weather.rain or weather.snow) and loop.weather
        words = self.caption.showing(tick)
        # A still by day, or a loop between its frames, needs no work until something changes.
        moving = old is not None or loop.twinkles(light) or pouring or bool(flash)
        moment = (loop, loop.frame_at(tick), light, words)
        if not moving and moment == self.drawn:
            return None
        self.drawn = None if moving else moment
        image = loop.lit(tick, light, moon, flash)
        if old is not None:
            image = fastpixels.blend(old.lit(tick, light, moon, flash), image, (tick - self.changed)/self.settings.crossfade)
        if (pouring or words) and np.shares_memory(image, loop.frames):
            image = image.copy()  # the decoded frame itself: draw on a copy
        if pouring:
            self.falling.draw(image, tick, weather, light)
        if words:
            self.caption.draw(image)
        self.control.screen = image
        return image

    def pause(self, tick: float) -> float:
        """Seconds to wait before the next moment, when this one was drawn for tick."""
        if self.settings.fps:
            return max(0, tick + 1/self.settings.fps - time.monotonic())
        return min(SLOWEST, self.loop.until_next(time.monotonic()) + .0005)

    def type(self, keyboard: Keyboard, tick: float) -> None:
        """Show what is being typed, and answer the lines that are finished."""
        lines, changed = keyboard.read(tick)
        for line in lines:
            self.answer(line, tick)
        if keyboard.line and (changed or not self.caption.showing(tick)):
            self.caption.say(f"{Caption.TYPING}{keyboard.line}▏", keyboard.PATIENCE, tick)
        elif changed and not lines and self.caption.text.startswith(Caption.TYPING):
            self.caption.say("", 0, tick)

    def answer(self, line: str, tick: float) -> None:
        """Do what was typed, in the background, and show the reply."""
        def think():
            reply = self.control.say(line)
            if not self.caption.text.startswith(Caption.TYPING):  # not over the next line
                self.caption.say(reply, 3 + len(reply)/20, time.monotonic())
        self.caption.say(f"{line} …", 90, tick)
        threading.Thread(target=think, daemon=True).start()

    def snapshot(self) -> Image.Image | None:
        """The picture on the wall at half size, for the phone page."""
        image = self.control.screen
        return None if image is None else Image.fromarray(_RGB8[image[::2, ::2]].astype(np.uint8))


def first_picture(path: Path) -> Image.Image:
    """The first picture of a scene, for its thumbnail."""
    pixels, _ = next(read_frames(path, (960, 540), 1)[1])
    return Image.fromarray(pixels)


def run(device: str, pictures: Pictures, settings: Settings) -> None:
    running = True

    def stop(_signal, _frame):
        nonlocal running
        running = False
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    fb = Framebuffer(device)
    console, keyboard = Console(), Keyboard()
    try:
        frame = Frame(pictures, settings, (fb.width, fb.height), time.time())
        if settings.remote:
            try:
                serve(frame.control, settings.remote, first_picture, frame.snapshot)
            except (OSError, OverflowError) as error:  # the picture matters more than the page
                print(f"No phone page: {error}", file=sys.stderr, flush=True)
        while running:
            if not console.visible():
                frame.drawn = None  # the other console draws over the picture
                frame.control.paused = True
                frame.control.waiting()  # not to be done all at once, days later
                time.sleep(.2)
                continue
            frame.control.paused = False
            tick = time.monotonic()
            frame.type(keyboard, tick)
            image = frame.picture(time.time(), tick)
            if image is not None:
                fb.show(image)
            keyboard.wait(frame.pause(tick))
    finally:
        try:
            fb.close()
        finally:
            keyboard.restore()
            console.restore()


# Exports -----------------------------------------------------------------

def relit_frames(name: str, path: Path, light: tuple[float, bool], limit: int = MAX_FRAMES):
    """A scene's frames as the display lights them, at full 8-bit precision, with their durations."""
    glow = read_glow(glow_path(name, path), SCREEN)
    lamps = None if glow is None else np.asarray(glow) > 127
    strength = star_strength(light)
    _, frames = read_frames(path, SCREEN, limit)
    elapsed = 0
    for index, (pixels, duration) in enumerate(frames):
        if index == 0:
            stars = find_stars(pixels) if shows_sky(path) else None
            sky = None if stars is None else pixels.reshape(-1, 3)[stars.index].astype(np.int16)
        moonlit = not keeps_its_light(name, path)
        lit = relight(pixels, light, moonlit=moonlit)
        if lamps is not None:
            lit[lamps] = relight(pixels[lamps], light, True, moonlit)
        if stars is not None and strength:
            clear = (np.abs(pixels.reshape(-1, 3)[stars.index] - sky) <= 16).all(axis=1)
            flat = lit.reshape(-1, 3)
            flat[stars.index] = np.maximum(flat[stars.index],
                                           stars.light(elapsed/1000, strength)*clear[:, None])
        yield Image.fromarray(np.clip(lit + .5, 0, 255).astype(np.uint8)), duration
        elapsed += duration


def export_still(name: str, path: Path, light: tuple[float, bool], output: Path) -> None:
    image, _ = next(relit_frames(name, path, light, 1))
    image.save(output)


def export_gif(name: str, path: Path, light: tuple[float, bool], output: Path, width: int = 640) -> None:
    """A looping GIF small enough to send in a chat.

    Every frame shares one palette and pixels that did not change are
    transparent, so the still parts of the painting are stored once."""
    size = (width, round(width*SCREEN[1]/SCREEN[0]))
    dither = (tiled(8, size[::-1]).astype(np.int16) - 32)//4  # -8..7, the same every frame
    smalls, durations = [], []
    for image, duration in relit_frames(name, path, light):
        small = np.asarray(image.resize(size, Image.Resampling.LANCZOS))
        smalls.append(Image.fromarray(np.clip(small + dither[..., None], 0, 255).astype(np.uint8)))
        durations.append(duration)
    # One palette for the whole loop, from frames spread across it.
    picks = smalls[::max(1, len(smalls)//8)]
    mosaic = Image.new("RGB", (size[0], size[1]*len(picks)))
    for index, small in enumerate(picks):
        mosaic.paste(small, (0, index*size[1]))
    palette = mosaic.quantize(255, dither=Image.Dither.NONE)
    indexed = [np.asarray(small.quantize(palette=palette, dither=Image.Dither.NONE)) for small in smalls]
    colors = (palette.getpalette() + [0]*768)[:255*3]
    frames_out = []
    for index, current in enumerate(indexed):
        delta = current if index == 0 else np.where(current == indexed[index-1], 255, current)
        frame = Image.fromarray(delta.astype(np.uint8), "P")
        frame.putpalette(colors + [0, 0, 0])
        frames_out.append(frame)
    frames_out[0].save(output, save_all=True, append_images=frames_out[1:], duration=durations,
                       loop=0, transparency=255, disposal=1, optimize=False)


# Command line ------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Living landscapes, filmed or painted, for a framebuffer picture frame")
    parser.add_argument("--device", default="/dev/fb0", help="framebuffer device (default: /dev/fb0)")
    parser.add_argument("--scenes-dir", type=Path, default=PICTURES,
                        help="folder of your own stills, videos, GIFs or WebPs to add to the playlist")
    parser.add_argument("--start-scene", help="scene to show first; the clock-based playlist follows")
    parser.add_argument("--seconds-per-scene", type=float, default=SECONDS_PER_SCENE,
                        help="seconds per scene (default: 720)")
    parser.add_argument("--crossfade", type=float, default=3, help="seconds to fade between scenes (default: 3)")
    parser.add_argument("--fps", type=float, help="frames per second (default: as each picture was made)")
    parser.add_argument("--day-seconds", type=float,
                        help="run a fast day/night cycle of this length instead of following the sun")
    parser.add_argument("--night", default="23:00-07:00",
                        help="night hours; the rest of the day is shown in daylight (default: 23:00-07:00)")
    parser.add_argument("--location", metavar="LAT,LON",
                        help="show the real moon and the live weather for this place, e.g. 52.23,21.01")
    parser.add_argument("--weather", choices=sorted(PRESETS),
                        help="show this weather instead of the live report, to try it out")
    parser.add_argument("--remote", type=int, metavar="PORT",
                        help="serve the phone page on this port of this machine, for Tailscale to pass on")
    parser.add_argument("--scene", help="scene to export (default: woodland)")
    parser.add_argument("--at", help="time of day to light an export, HH:MM (default: now)")
    parser.add_argument("--export", type=Path, metavar="FILE", help="write a still (.png, .jpg, .ppm)")
    parser.add_argument("--export-gif", type=Path, metavar="FILE", help="write a shareable looping GIF")
    parser.add_argument("--gif-width", type=int, default=640, help="GIF width in pixels (default: 640)")
    parser.add_argument("--tty", action="store_true", help="animated ASCII woodland for a text terminal")
    args = parser.parse_args()

    if args.tty:
        from tty_scene import run_tty
        try:
            run_tty(1, int(args.fps or 8), args.day_seconds or 120)
        except KeyboardInterrupt:
            pass
        return

    if min(args.fps or 1, args.seconds_per_scene) <= 0 or args.crossfade < 0 or (args.day_seconds or 1) <= 0:
        parser.error("durations and fps must be positive")
    try:
        night = parse_night(args.night)
        at = clock_minutes(args.at) if args.at else None
        place = parse_place(args.location) if args.location else None
    except ValueError as error:
        parser.error(str(error))
    pictures = Pictures(args.scenes_dir)
    library = pictures.library
    for name in (args.scene, args.start_scene):
        if name and name not in library:
            parser.error(f"unknown scene {name!r}; choose from {', '.join(library)}")
    settings = Settings(args.seconds_per_scene, args.crossfade, args.fps, args.day_seconds,
                        night, args.start_scene, place, args.weather, args.remote)

    if args.export or args.export_gif:
        name = args.scene or SCENES[0]
        when = dt.datetime.now().astimezone()
        if at is not None:
            when = when.replace(hour=at//60, minute=at % 60, second=0, microsecond=0)
        light = settings.light(when.timestamp())
        if args.export:
            export_still(name, library[name], light, args.export)
            print(f"Wrote {args.export}")
        if args.export_gif:
            export_gif(name, library[name], light, args.export_gif, args.gif_width)
            print(f"Wrote {args.export_gif} ({args.export_gif.stat().st_size/1e6:.1f} MB)")
        return

    run(args.device, pictures, settings)


if __name__ == "__main__":
    main()
