"""Build-time tests of the film loops; use .venv-animation/bin/python -m unittest here."""
import contextlib
import io
import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

try:
    import cv2
    import numpy as np
    import build_video_loops as loops
except ImportError:
    cv2 = None

WIDTH, HEIGHT, RATE = 480, 270, 10


def ground(width=WIDTH, height=HEIGHT):
    """A picture with something to hold on to everywhere, at 90 to 130."""
    noise = np.random.default_rng(1).normal(0, 1, (height, width)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 3)
    return np.clip(110 + noise/noise.std()*7, 90, 130)


@unittest.skipIf(cv2 is None, "OpenCV is a build-only dependency")
class VideoLoopTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/"film.mkv"
        for name, value in (("WIDTH", WIDTH), ("HEIGHT", HEIGHT)):
            patcher = patch.object(loops, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def film(self, frames):
        height, width = frames[0].shape
        colourless = bytes([128])*(height*width//2)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{width}x{height}",
                        "-r", str(RATE), "-i", "-", "-color_range", "tv", "-colorspace", "bt709", "-c:v", "ffv1", self.path],
                       input=b"".join(np.clip(frame, 16, 235).astype(np.uint8).tobytes() + colourless for frame in frames), check=True)
        return len(frames)/RATE

    def loop(self, **clip):
        with contextlib.redirect_stdout(io.StringIO()):
            return [frame[0].astype(float) for frame in loops.melted(self.path, {"start": 0, **clip}, Fraction(RATE), Fraction(RATE))]

    def test_a_stretched_film_shows_what_happens_between_its_pictures(self):
        frames = []
        for k in range(8):
            frame = ground()
            cv2.circle(frame, (100 + 8*k, 130), 20, 220, -1)
            frames.append(frame)
        end = self.film(frames)
        made = list(loops.read(self.path, {"start": 0, "end": end, "stretch": 2}, Fraction(RATE), (WIDTH, HEIGHT)))
        self.assertGreaterEqual(len(made), 14)
        for k in range(3, 11):
            across = np.flatnonzero((made[k][0] > 175).any(0))
            self.assertAlmostEqual((across[0] + across[-1])/2, 100 + 4*k, delta=1.5)

    def test_a_cut_does_not_leave_an_animal_half_there(self):
        frames = []
        for k in range(36):  # it swims in after the start and out before the end
            frame = ground()
            cv2.circle(frame, (20*k - 90, 135), 14, 220, -1)
            frames.append(frame)
        end = self.film(frames)

        def ghosts(made):
            inside = [cv2.erode(((frame > 145) & (frame < 205)).astype(np.uint8), np.ones((5, 5))).sum() for frame in made]
            return sum(int(number) for number in inside)

        cut = self.loop(end=end, fade=1.2, cut=True)
        plain = ghosts(self.loop(end=end, fade=1.2))
        self.assertGreater(plain, 1000)
        self.assertLess(ghosts(cut), plain/10)
        self.assertLess(np.abs(cut[-1] - cut[0]).mean(), 2)

    def test_a_morph_moves_an_animal_back_to_where_it_was(self):
        frames = []
        for k in range(30):  # it leans over by a few pixels, without coming back
            frame = ground()
            cv2.circle(frame, (200 + k//2, 135), 25, 220, -1)
            frames.append(frame)
        end = self.film(frames)

        def spread(made):  # how far the middle of its edge reaches: sharp for one animal, wide for two
            return max(int(((frame[135] > 140) & (frame[135] < 205)).sum()) for frame in made)

        morph = self.loop(end=end, fade=1, seconds=2, morph=True)
        self.assertLess(spread(morph), 8)
        self.assertGreater(spread(self.loop(end=end, fade=1, seconds=2)), 14)
        middle = [np.flatnonzero(frame[135] > 180).mean() for frame in morph]
        self.assertLess(np.abs(np.diff(middle + middle[:1])).max(), 3)

    def test_a_long_exposure_calms_the_water_and_leaves_the_sky(self):
        random, frames = np.random.default_rng(2), []
        for k in range(60):
            frame = ground()
            frame[180:] += random.normal(0, 25, (1, 1)) + random.normal(0, 12, (90, WIDTH))
            frame[40:60, 20 + 3*k:40 + 3*k] = 200
            frames.append(frame)
        end = self.film(frames)
        made = self.loop(end=end, fade=1, exposure={"frames": 21, "below": 170})
        steps = np.abs(np.diff(np.stack(made[:-12]), axis=0))
        self.assertLess(steps[:, 190:].mean(), 2)
        self.assertGreater(np.stack(made)[:, 45:55].max(), 190)

    def test_dust_goes_and_masts_and_ripples_stay(self):
        random, frames = np.random.default_rng(3), []
        sky = cv2.GaussianBlur(ground(), (0, 0), 25)
        for k in range(40):
            frame = sky.copy()
            for x, y in ((100, 60), (112, 66), (300, 90)):
                cv2.circle(frame, (x, y), 2, float(sky[y, x]) - 14, -1)
            frame[20:200, 400:404] = 40
            frames.append(cv2.GaussianBlur(frame, (0, 0), .7) + random.normal(0, 1, frame.shape))
        end = self.film(frames)
        with contextlib.redirect_stdout(io.StringIO()):
            made = next(iter(loops.shown(self.path, {"start": 0, "end": end, "dust": True}, Fraction(RATE), 10)))[0].astype(float)
        for x, y in ((100, 60), (112, 66), (300, 90)):
            self.assertLess(sky[y, x] - made[y - 1:y + 2, x - 1:x + 2].mean(), 5)
        self.assertLess(made[100, 401:403].mean(), 55)

    def test_a_drifting_camera_is_held_still_without_smeared_edges(self):
        wide, frames = ground(WIDTH + 80, HEIGHT + 80), []
        for k in range(30):
            frames.append(wide[20 + k:20 + k + HEIGHT, 50 - k:50 - k + WIDTH])
        end = self.film(frames)
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            made = [frame[0].astype(float) for frame in
                    loops.shown(self.path, {"start": 0, "end": end, "steady": 1.2}, Fraction(RATE), 28)]
        self.assertNotIn("smeared", said.getvalue())
        for frame in made[3:-3]:
            self.assertLess(np.abs(frame - made[3]).mean(), 3)
            for edge in (frame[:12], frame[-12:], frame[:, :12].T, frame[:, -12:].T):
                self.assertGreater(np.abs(np.diff(edge, axis=0)).mean(), .2)  # a smeared strip repeats one row
        with contextlib.redirect_stdout(said):
            next(iter(loops.shown(self.path, {"start": 0, "end": end, "steady": True}, Fraction(RATE), 28)))
        self.assertIn("smeared", said.getvalue())

    def test_a_shaking_hand_is_not_seen_in_a_stretched_film(self):
        wide, random, frames = ground(WIDTH + 80, HEIGHT + 80), np.random.default_rng(4), []
        for k in range(20):
            x, y = 40 + random.integers(-7, 8, 2)
            frames.append(wide[y:y + HEIGHT, x:x + WIDTH])
        end = self.film(frames)
        with contextlib.redirect_stdout(io.StringIO()):
            made = [frame[0].astype(float) for frame in
                    loops.shown(self.path, {"start": 0, "end": end, "steady": 1.15, "stretch": 1.5}, Fraction(RATE), 24)]
        self.assertEqual(len(made), 24)
        for frame in made:
            self.assertLess(np.abs(frame - made[0])[20:-20, 20:-20].mean(), 2)


if __name__ == "__main__":
    unittest.main()
