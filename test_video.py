import json
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import fastpixels
import pixel_frame as pf
import video

SIZE = (64, 36)


def make_video(path, colours=("red", "lime", "blue"), each=4, rate=24, size="64x36"):
    """A clip that shows each colour for a few pictures."""
    sources = [part for colour in colours for part in
               ("-f", "lavfi", "-i", f"color={colour}:s={size}:r={rate}:d={each/rate}")]
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *sources, "-filter_complex",
                    f"concat=n={len(colours)},scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                    "-colorspace", "bt709", "-c:v", "libx264", "-qp", "0", "-preset", "ultrafast", str(path)], check=True)


def rgb(codes):
    codes = np.asarray(codes, np.uint16)
    return np.stack([(codes >> 11)*255/31, (codes >> 5 & 63)*255/63, (codes & 31)*255/31], -1)


class FastPixelsTests(unittest.TestCase):
    """The C helper and the NumPy it stands in for draw the same pictures."""

    def setUp(self):
        self.random = np.random.default_rng(1)

    def both(self, work):
        fast = work()
        with patch.object(fastpixels, "_C", None):
            slow = work()
        np.testing.assert_array_equal(fast, slow)
        return fast

    def codes(self, shape=(37, 53)):
        return self.random.integers(0, 65536, shape, dtype=np.uint16)

    def test_light(self):
        source, tables = self.codes(), self.codes((4, 65536))
        lit = self.both(lambda: fastpixels.light(source, tables))
        self.assertEqual(lit[3, 4], tables[2, source[3, 4]])

    def test_stamp_draws_a_shape_at_every_place_inside_the_picture(self):
        source, table = self.codes(), self.codes((65536,))
        left, top = np.array([-1, 10, 20, 52, 30]), np.array([5, -1, 20, 36, 90])

        def work():
            image = source.copy()
            fastpixels.stamp(image, left, top, [0, 1, 0], [0, 0, 1], table)
            return image
        expected = source.copy()
        for y, x in ((5, 0), (0, 10), (20, 20), (20, 21), (21, 20), (36, 52)):
            expected[y, x] = table[source[y, x]]
        np.testing.assert_array_equal(self.both(work), expected)

    def test_blend_moves_from_the_first_picture_to_the_second(self):
        first, second = self.codes(), self.codes()
        before = first.copy(), second.copy()
        np.testing.assert_array_equal(self.both(lambda: fastpixels.blend(first, second, 0)), first)
        np.testing.assert_array_equal(self.both(lambda: fastpixels.blend(first, second, 1)), second)
        half = self.both(lambda: fastpixels.blend(first, second, .5))
        self.assertLess(np.abs(rgb(half) - (rgb(first) + rgb(second))/2).max(), 9)
        np.testing.assert_array_equal((first, second), before)

    def test_pack_keeps_black_white_and_the_average_of_every_colour(self):
        picture = self.random.integers(0, 256, (37, 53, 3), dtype=np.uint8)
        self.both(lambda: fastpixels.pack(picture))
        for colour in ((0, 0, 0), (255, 255, 255), (100, 101, 102), (30, 9, 77)):
            packed = fastpixels.pack(np.full((64, 64, 3), colour, np.uint8))
            self.assertLess(np.abs(rgb(packed).mean((0, 1)) - colour).max(), .6, colour)

    @unittest.skipIf(fastpixels._C is None, "no C compiler")
    def test_video_colours_are_what_the_standard_says(self):
        for colour in ((255, 255, 255), (0, 0, 0), (200, 40, 40), (40, 200, 40), (40, 90, 200)):
            r, g, b = np.array(colour)/255
            luma = .2126*r + .7152*g + .0722*b
            planes = np.concatenate([np.full(256*4, 16 + 219*luma + .5), np.full(256, 128 + 224*(b - luma)/1.8556 + .5),
                                     np.full(256, 128 + 224*(r - luma)/1.5748 + .5)]).astype(np.uint8)
            shown = rgb(fastpixels.pack_video(planes, 32, 32)).mean((0, 1))
            self.assertLess(np.abs(shown - colour).max(), 2.5, colour)


@unittest.skipIf(shutil.which("ffmpeg") is None, "no ffmpeg")
class VideoTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_a_video_plays_every_picture_at_its_own_pace(self):
        make_video(self.folder/"clip.mp4")
        loop = pf.decode_loop("clip", self.folder/"clip.mp4", SIZE)
        self.assertEqual(loop.frames.shape, (12, 36, 64))
        self.assertEqual(loop.ends[-1], 500)
        for seconds, colour in ((.02, (255, 0, 0)), (.2, (0, 255, 0)), (.4, (0, 0, 255)), (.52, (255, 0, 0))):
            self.assertLess(np.abs(rgb(loop.frame(seconds)).mean((0, 1)) - colour).max(), 8, seconds)

    def test_without_the_c_helper_it_looks_the_same(self):
        make_video(self.folder/"clip.mp4")
        fast = pf.decode_loop("clip", self.folder/"clip.mp4", SIZE)
        with patch.object(fastpixels, "_C", None):
            slow = pf.decode_loop("clip", self.folder/"clip.mp4", SIZE)
        self.assertEqual(fast.ends, slow.ends)
        self.assertLess(np.abs(rgb(fast.frames) - rgb(slow.frames)).mean(), 3)

    def test_fast_and_long_videos_are_cut_to_what_fits(self):
        make_video(self.folder/"fast.mp4", ("red",), each=60, rate=60)
        clip = video.probe(self.folder/"fast.mp4")
        self.assertEqual((clip.count, clip.rate), (30, 30))
        self.assertEqual(video.probe(self.folder/"fast.mp4", 7).count, 7)

    def test_a_video_of_another_shape_fills_the_screen(self):
        make_video(self.folder/"tall.mp4", ("white",), size="50x90")
        frames = pf.decode_loop("tall", self.folder/"tall.mp4", SIZE).frames
        self.assertGreater(rgb(frames).min(), 240)

    def test_a_video_cut_short_is_not_taken(self):
        make_video(self.folder/"clip.mp4")
        whole = (self.folder/"clip.mp4").read_bytes()
        video.check(self.folder/"clip.mp4")
        for broken in (whole[:len(whole)//2], whole[:3], b"", b"not a video at all, only words"):
            (self.folder/"broken.mp4").write_bytes(broken)
            with self.assertRaises(ValueError):
                video.check(self.folder/"broken.mp4")

    def test_a_video_takes_the_place_of_the_painting_and_gives_it_back(self):
        paintings = self.folder/"pictures"
        (paintings/"videos").mkdir(parents=True)
        for name in ("pond", "autumn"):
            pf.Image.new("RGB", SIZE, "green").save(paintings/f"{name}.webp")
        with patch.object(pf, "PICTURES", paintings):
            pictures = pf.Pictures(paintings)
            self.assertEqual(pictures.library, {name: paintings/f"{name}.webp" for name in ("pond", "autumn")})
            clip = paintings/"videos/pond.mp4"
            make_video(clip)
            self.assertEqual(pictures.scan(), [])
            self.assertEqual(pictures.library["pond"], paintings/"pond.webp")  # until the copy has settled
            self.assertEqual((pictures.scan(), pictures.library["pond"]), (["pond"], clip))
            self.assertEqual(list(pictures.library), ["pond", "autumn"])
            clip.write_bytes(clip.read_bytes()[:900])
            pictures.scan(), pictures.scan()
            self.assertEqual(pictures.library["pond"], paintings/"pond.webp")

    def test_a_damaged_video_is_given_up_and_the_painting_shown(self):
        # Whole on the outside, with zeros for its data: ffmpeg complains more than a pipe can hold.
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=320x180:r=30:d=20",
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "40", str(self.folder/"whole.mp4")], check=True)
        data = bytearray((self.folder/"whole.mp4").read_bytes())
        start = data.index(b"mdat") + 4
        length = int.from_bytes(data[start - 8:start - 4], "big") - 8
        data[start:start + length] = bytes(length)
        (self.folder/"videos").mkdir()
        (self.folder/"videos/pond.mp4").write_bytes(data)
        video.check(self.folder/"videos/pond.mp4")
        pf.Image.new("RGB", SIZE, "green").save(self.folder/"pond.webp")
        with patch.object(pf, "PICTURES", self.folder), patch("builtins.print"):
            now = 720.*1000
            frame = pf.Frame(pf.Pictures(self.folder), pf.Settings(start_scene="pond"), SIZE, now)
            for _ in range(400):
                frame.picture(now, now)
                now += 1/8
                time.sleep(.02)
                if frame.pictures.library["pond"].suffix == ".webp" and frame.loop is frame.cache.get("pond"):
                    break
            green = rgb(frame.loop.frames[0]).mean((0, 1))
        self.assertLess(np.abs(green - (0, 128, 0)).max(), 12)

    def test_oblong_pixels_are_made_square(self):
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "color=white:s=144x108:r=24:d=0.2",
                        "-vf", "drawbox=0:0:144:11:black:fill,setsar=4/3", "-qp", "0", str(self.folder/"hdv.mp4")], check=True)
        frame = rgb(pf.decode_loop("hdv", self.folder/"hdv.mp4", (192, 108)).frames[0])
        self.assertLess(frame[4].mean(), 20)  # the band at the top is not cut off

    def test_a_video_is_taken_once_ffmpeg_is_there(self):
        make_video(self.folder/"clip.mp4")
        with patch("shutil.which", return_value=None):
            pictures = pf.Pictures(self.folder)
            self.assertNotIn("clip", pictures.library)
        pictures.scan(), pictures.scan()
        self.assertIn("clip", pictures.library)

    def test_mistakes_in_the_notes_do_no_harm(self):
        for notes in ("[]", '{"clip": null}', '{"clip": "night"}', "{", '{"other": {}}'):
            (self.folder/"clips.json").write_text(notes)
            self.assertEqual(pf.clip_notes(self.folder/"clip.mp4"), {}, notes)

    def test_a_clip_says_if_it_is_a_night_scene_with_weather_of_its_own(self):
        make_video(self.folder/"christmas.mp4")
        night = (-12., False)
        self.assertTrue(pf.decode_loop("christmas", self.folder/"christmas.mp4", SIZE).moonlit)
        (self.folder/"clips.json").write_text(json.dumps({"christmas": {"night": True, "weather": "own"}}))
        loop = pf.decode_loop("christmas", self.folder/"christmas.mp4", SIZE)
        self.assertFalse(loop.weather)
        np.testing.assert_array_equal(loop.lit(0, night), loop.frames[0])

    def test_stars_come_out_over_a_film_unless_it_has_no_sky(self):
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "color=0x468cdc:s=320x180:r=24:d=0.2",
                        "-qp", "0", str(self.folder/"reef.mp4")], check=True)
        self.assertIsNotNone(pf.decode_loop("reef", self.folder/"reef.mp4", (320, 180)).stars)
        (self.folder/"clips.json").write_text(json.dumps({"reef": {"sky": False}}))
        loop = pf.decode_loop("reef", self.folder/"reef.mp4", (320, 180))
        self.assertIsNone(loop.stars)
        self.assertIsNone(loop.sky)  # so no moon either


class PaceTests(unittest.TestCase):
    def test_the_next_frame_is_due_when_the_present_one_ends(self):
        loop = pf.Loop(np.zeros((3, 2, 2), np.uint16), [40, 80, 120])
        for seconds in (0, .013, .0399, .04, .1, .119, 7.77, 90000.013):
            due = loop.until_next(seconds)
            self.assertTrue(0 < due <= .0401, seconds)
            self.assertEqual(loop.frame_at(seconds + due + .0005), (loop.frame_at(seconds) + 1) % 3)


if __name__ == "__main__":
    unittest.main()
