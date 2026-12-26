import copy
import os
import tempfile
import threading
import time
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import control
import fastpixels
import pixel_frame as pf
from tty_scene import render_text



def unpack(code):
    r, g, b = code >> 11 & 31, code >> 5 & 63, code & 31
    return r << 3 | r >> 2, g << 2 | g >> 4, b << 3 | b >> 2


DAY, NIGHT = (12.0, False), (-12.0, False)


def brightness(code):
    return sum(unpack(int(code)))


class LightingTests(unittest.TestCase):
    def test_light_changes_gradually_from_day_to_night(self):
        grid = np.stack(np.meshgrid(*[np.arange(0, 256, 51)]*3), -1).reshape(-1, 3)
        for rising in (False, True):
            steps = [pf.relight(grid, (eighths/8, rising)) for eighths in range(96, -97, -1)]
            for first, second in zip(steps, steps[1:]):
                self.assertLessEqual(np.abs(first-second).max(), 6)

    def test_every_dither_table_is_within_a_level_of_the_lighting(self):
        for light in (DAY, (0.0, False), (-4.0, True), NIGHT):
            tables = pf.lut565(light)
            for code in (0xFFFF, 0x8410, 0x1D5D, 0xF800, 0x07E0, 0x39E7):
                exact = np.clip(pf.relight(np.array(unpack(code)), light), 0, 255)*np.array([31, 63, 31])/255
                for table in tables:
                    lit = int(table[code])
                    for field, level in zip((lit >> 11, lit >> 5 & 63, lit & 31), exact):
                        self.assertLessEqual(abs(field - level), 1)

    def test_dither_cells_average_out_the_coarse_night_levels(self):
        tables = pf.lut565(NIGHT)
        for code in (0x1D5D, 0x8410, 0x5AFF):
            exact = np.clip(pf.relight(np.array(unpack(code)), NIGHT), 0, 255)[2]*31/255
            self.assertLess(abs(np.mean([int(table[code]) & 31 for table in tables]) - exact), .26)

    def test_by_day_the_painting_is_shown_as_painted(self):
        for code in (0xFFFF, 0x8410, 0x1D5D, 0xF800, 0x07E0, 0x39E7):
            self.assertEqual({int(table[code]) for table in pf.lut565(DAY)}, {code})

    def test_night_is_dark_and_blue_with_the_sky_darker_than_the_clouds(self):
        sky, cloud, grass = (pf.relight(np.array(colour), NIGHT)
                             for colour in ((70, 140, 230), (240, 240, 245), (120, 180, 60)))
        self.assertLess(sky.sum(), 130)
        self.assertLess(sky.sum(), cloud.sum()/2)
        self.assertLess(cloud.sum(), (240 + 240 + 245)*.6)
        for colour in (sky, cloud, grass):
            self.assertGreater(colour[2], colour[1])
            self.assertGreater(colour[1], colour[0])

    def test_a_scene_painted_at_night_stays_as_painted(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("christmas", "meadow"):
                Image.new("RGB", (64, 36), (230, 150, 60)).save(Path(folder)/f"{name}.png")
                Image.new("L", (64, 36), 255).crop((0, 0, 64, 36)).save(Path(folder)/f"{name}-glow.png")
            christmas, meadow = (pf.decode_loop(name, Path(folder)/f"{name}.png", (64, 36)) for name in ("christmas", "meadow"))
        np.testing.assert_array_equal(christmas.lit(0, NIGHT), christmas.lit(0, DAY))
        self.assertFalse((meadow.lit(0, NIGHT) == meadow.lit(0, DAY)).any())

    def test_skipping_the_lighting_never_changes_what_is_shown(self):
        skipped = []
        for elevation in np.arange(-12, 12.125, .125):
            for light in ((float(elevation), False), (float(elevation), True)):
                for moonlit in (True, False):
                    if pf.as_painted(light, moonlit):
                        skipped.append((light, moonlit))
                        for glow in (False, True):
                            for table in pf.lut565(light, glow, moonlit):
                                np.testing.assert_array_equal(table, np.arange(65536))
        self.assertIn((DAY, True), skipped)
        self.assertIn((NIGHT, False), skipped)  # a scene painted at night
        self.assertNotIn((NIGHT, True), skipped)

    def test_by_day_frames_go_to_the_screen_without_per_pixel_work(self):
        frames = np.arange(2*36*64, dtype=np.uint16).reshape(2, 36, 64)
        loop = pf.Loop(frames, [500, 1000], np.array([0, 5]))
        self.assertTrue(np.shares_memory(loop.lit(.6, DAY), frames[1]))
        self.assertFalse(np.shares_memory(loop.lit(.6, NIGHT), frames))

    def test_low_sun_warms_the_picture(self):
        grey = np.array((180, 180, 180))
        for rising in (True, False):
            red, green, blue = pf.relight(grey, (1.0, rising))
            self.assertGreater(red, green + 15)
            self.assertGreater(green, blue + 15)
        self.assertGreater(pf.relight(grey, (1.0, True))[2], pf.relight(grey, (1.0, False))[2])  # dawn is the cooler

    def test_dusk_darkens_step_by_step_without_a_jump(self):
        for colour in ((120, 160, 90), (70, 140, 230)):   # grass, sky
            levels = [pf.relight(np.array(colour), (float(elevation), False)).sum() for elevation in range(0, -13, -2)]
            for before, after in zip(levels, levels[1:]):
                self.assertLess(after, before*.99)
                self.assertGreater(after, before*.8)

    def test_night_is_darker_but_glowing_windows_are_not(self):
        warm = 0xFE60  # a lit-window yellow
        self.assertLess(brightness(pf.lut565(NIGHT)[0][warm]), brightness(pf.lut565(DAY)[0][warm]))
        self.assertGreaterEqual(brightness(pf.lut565(NIGHT, glow=True)[0][warm]),
                                brightness(pf.lut565(DAY)[0][warm]))
        self.assertEqual(pf.lut565(DAY, glow=True)[0][warm], pf.lut565(DAY)[0][warm])

    def test_glowing_pixels_keep_their_brightness_at_night(self):
        frames = np.full((1, 2, 2), 0xFE60, np.uint16)
        loop = pf.Loop(frames, [1000], np.array([0]))
        image = loop.lit(0, NIGHT).reshape(-1)
        self.assertGreater(brightness(image[0]), brightness(image[1]))


def landscape(size=(320, 180), balloon=False):
    """Blue sky with a cloud over green land and a lake the colour of the sky."""
    image = Image.new("RGB", size, (60, 130, 230))
    width, height = size
    image.paste((245, 245, 250), (width//2, height//8, width*3//4, height//4))  # cloud
    image.paste((70, 140, 60), (0, height*2//5, width, height))                 # land
    image.paste((60, 130, 230), (width//4, height*3//5, width*3//4, height*4//5))  # lake
    if balloon:
        image.paste((220, 40, 40), (0, 0, width//4, height//4))
    return image


class StarTests(unittest.TestCase):
    def test_stars_come_out_only_in_clear_sky(self):
        picture = landscape()
        stars = pf.find_stars(np.asarray(picture))
        rows, columns = np.divmod(stars.index, 320)
        self.assertGreater(len(rows), 20)
        self.assertLess(rows.max(), 180*2//5)                                  # not on land or lake
        self.assertFalse(((rows >= 180//8) & (rows < 180//4) & (columns >= 160) & (columns < 240)).any())
        self.assertIsNone(pf.find_stars(np.asarray(Image.new("RGB", (320, 180), (70, 140, 60)))))

    def test_stars_shine_at_night_and_hide_behind_what_passes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"sky.gif"
            landscape().save(path, save_all=True, append_images=[landscape(balloon=True)], duration=[100, 100], loop=0)
            loop = pf.decode_loop("sky", path, (320, 180))
        rows, columns = np.divmod(loop.stars.index, 320)
        behind = (rows < 180//4) & (columns < 320//4)
        self.assertTrue(behind.any() and (~behind).any())
        self.assertTrue(loop.clear[0].all())
        np.testing.assert_array_equal(loop.clear[1], ~behind)

        night = loop.lit(0, NIGHT).reshape(-1).astype(int)
        starless = pf.Loop(loop.frames, loop.ends)
        plain = starless.lit(0, NIGHT).reshape(-1).astype(int)
        changed = np.flatnonzero(night != plain)
        self.assertGreater(len(changed), 10)
        self.assertTrue(set(changed) <= set(loop.stars.index))
        self.assertTrue(all(brightness(night[i]) > brightness(plain[i]) for i in changed))
        hidden = loop.lit(.1, NIGHT).reshape(-1)[loop.stars.index[behind]]
        np.testing.assert_array_equal(hidden, starless.lit(.1, NIGHT).reshape(-1)[loop.stars.index[behind]])

    def test_no_stars_by_day(self):
        frames = fastpixels.pack(np.asarray(landscape()))[None]
        stars = pf.find_stars(np.asarray(landscape()))
        np.testing.assert_array_equal(pf.Loop(frames, [1000], stars=stars).lit(0, DAY),
                                      pf.Loop(frames, [1000]).lit(0, DAY))


def local(hour, minute, second=0):
    return time.mktime((2026, 11, 14, hour, minute, second, 0, 0, -1))


class NightHoursTests(unittest.TestCase):
    def test_day_outside_the_night_hours_and_night_inside_them(self):
        light = pf.Settings().light
        for clock in ((7, 0), (7, 1), (12, 0), (16, 30), (20, 0), (22, 59)):
            self.assertEqual(light(local(*clock)), DAY, clock)
        for clock in ((23, 15), (0, 0), (3, 0), (6, 45)):
            self.assertEqual(light(local(*clock)), NIGHT, clock)

    def test_the_sun_sets_at_eleven_and_rises_by_seven(self):
        light = pf.Settings().light
        self.assertEqual(light(local(23, 0)), DAY)
        dusk = light(local(23, 10))
        self.assertFalse(dusk[1])
        self.assertTrue(0 < pf.night_amount(dusk[0]) < 1)
        dawn = light(local(6, 50))
        self.assertTrue(dawn[1])
        self.assertTrue(0 < pf.night_amount(dawn[0]) < 1)
        self.assertEqual(pf.star_strength(light(local(23, 1))), 0)

    def test_light_moves_in_small_steps_through_dusk(self):
        light = pf.Settings().light
        elevations = [light(local(22, 55) + 2*n)[0] for n in range(30*25)]
        self.assertEqual((max(elevations), min(elevations)), (12, -12))
        self.assertLessEqual(max(abs(a-b) for a, b in zip(elevations, elevations[1:])), .125)

    def test_other_night_hours(self):
        light = pf.Settings(night=pf.parse_night("01:30-05:00")).light
        self.assertEqual(light(local(23, 30)), DAY)
        self.assertEqual(light(local(3, 0)), NIGHT)
        self.assertEqual(light(local(5, 0)), DAY)

    def test_invalid_night_hours(self):
        self.assertEqual(pf.parse_night("23:00-07:00"), (23*60, 7*60))
        for text in ("23:00", "25:00-07:00", "noon-07:00", "off"):
            with self.assertRaises(ValueError):
                pf.parse_night(text)

    def test_a_demo_day_runs_from_full_day_to_full_night(self):
        settings = pf.Settings(day_seconds=120)
        lights = {settings.light(second) for second in range(120)}
        self.assertTrue({DAY, NIGHT} <= lights)
        self.assertTrue(any(rising for _, rising in lights))


class PlaylistTests(unittest.TestCase):
    def test_seasonal_scenes_appear_in_their_months(self):
        december, july, april = (pf.playlist(pf.SCENES, m) for m in (12, 7, 4))
        self.assertIn("christmas", december)
        self.assertIn("winter", december)
        self.assertNotIn("sakura", december)
        self.assertFalse({"christmas", "winter", "autumn", "sakura"} & set(july))
        self.assertIn("sakura", april)
        self.assertIn("woodland", july)

    def test_slots_follow_the_clock(self):
        start = time.mktime((2026, 7, 15, 12, 0, 0, 0, 0, -1))
        shown = pf.playlist(pf.SCENES, 7)
        seen = [pf.scene_at(pf.SCENES, start + n*720, 720) for n in range(len(shown))]
        self.assertEqual(sorted(name for name, _ in seen), sorted(shown))
        self.assertTrue(all(remaining == 720 for _, remaining in seen))
        self.assertEqual(pf.scene_at(pf.SCENES, start+100, 720), (seen[0][0], 620))

    def test_upcoming_scene_is_the_one_shown_next(self):
        for moment in ((2026, 11, 30, 23, 55), (2026, 12, 31, 23, 50), (2026, 7, 15, 9, 7)):
            now = time.mktime(moment + (0, 0, 0, -1))
            for start_scene, new in ((None, []), ("christmas", []), (None, ["pond", "woodland"])):
                programme = pf.Programme(pf.SCENES, 720, start_scene, now)
                programme.show_next(new, now)
                for offset in range(0, 3600, 97):
                    _, upcoming, remaining = programme.at(now+offset)
                    after = copy.deepcopy(programme).at(now+offset+remaining+.01)[0]
                    self.assertEqual(after, upcoming)

    def test_start_scene_shows_first_then_the_clock(self):
        now = time.mktime((2026, 7, 15, 12, 5, 0, 0, 0, -1))
        programme = pf.Programme(pf.SCENES, 720, "christmas", now)
        self.assertEqual(programme.at(now+1)[0], "christmas")
        later = now + 721
        self.assertEqual(programme.at(later), pf.Programme(pf.SCENES, 720).at(later))


class ProgrammeTests(unittest.TestCase):
    NOW = time.mktime((2026, 7, 15, 12, 5, 0, 0, 0, -1))

    def setUp(self):
        self.programme, self.clock = (pf.Programme(pf.SCENES, 720, now=self.NOW) for _ in range(2))

    def test_new_pictures_come_on_one_after_the_other_for_a_full_slot(self):
        self.programme.show_next(["harbour"], self.NOW)
        self.assertEqual(self.programme.at(self.NOW)[::2], ("harbour", 720))
        self.programme.show_next(["desert", "harbour"], self.NOW+60)
        self.assertEqual([self.programme.at(self.NOW+t)[0] for t in (60, 719, 721, 1430)], ["harbour", "harbour", "desert", "desert"])
        self.assertEqual(self.programme.at(self.NOW+1441), self.clock.at(self.NOW+1441))

    def test_a_changed_playlist_keeps_the_scene_on_screen_to_the_end_of_its_slot(self):
        current, _, remaining = self.programme.at(self.NOW)
        fewer = [name for name in pf.SCENES if name not in (current, "pond")] + [current]
        self.programme.replace(fewer, self.NOW+1)
        self.assertEqual(self.programme.at(self.NOW+1)[::2], (current, remaining-1))
        later = self.NOW + remaining + 1
        self.assertEqual(self.programme.at(later), pf.Programme(fewer, 720).at(later))

    def test_a_removed_scene_goes_at_once(self):
        self.programme.show("christmas", self.NOW)
        self.programme.replace([name for name in pf.SCENES if name != "christmas"], self.NOW+1)
        self.assertNotEqual(self.programme.at(self.NOW+1)[0], "christmas")

    def test_the_last_scene_asked_for_is_due_at_once_for_a_full_slot(self):
        for name in ("sakura", "winter", "christmas"):
            self.programme.show(name, self.NOW)
        self.assertEqual(self.programme.at(self.NOW)[::2], ("christmas", 720))
        self.programme.show("christmas", self.NOW+300)  # asked again: a full slot from now
        scene, _, remaining = self.programme.at(self.NOW+300)
        self.assertEqual(scene, "christmas")
        self.assertTrue(720 <= remaining <= 900, remaining)
        self.assertEqual(self.programme.at(self.NOW+1200), self.clock.at(self.NOW+1200))

    def test_no_scene_follows_for_a_moment_only(self):
        for ask in (0, 100, 300, 419, 420, 500, 700):  # seconds since a slot began at 12:00
            programme = pf.Programme(pf.SCENES, 720, now=self.NOW)
            programme.show("sakura", self.NOW - 300 + ask)
            now, scenes = self.NOW - 300 + ask, []
            while now < self.NOW + 3000:
                scene, _, remaining = programme.at(now)
                scenes.append((scene, remaining))
                now += remaining + .001
            self.assertGreaterEqual(min(length for _, length in scenes), 720/4 - 1, (ask, scenes))

    def test_next_moves_on_each_time(self):
        seen = [self.programme.at(self.NOW)[0]]
        for press in range(1, 9):
            now = self.NOW + 10*press
            self.assertEqual(self.programme.next(now), self.programme.at(now)[0])
            seen.append(self.programme.at(now+4)[0])
            self.assertNotEqual(seen[-1], seen[-2])
        self.assertEqual(set(seen), set(pf.playlist(pf.SCENES, 7)))  # every scene of the month

    def test_staying_lasts_until_something_else_is_asked_for(self):
        for leave in (lambda p, now: p.next(now), lambda p, now: p.show("sakura", now), lambda p, now: p.resume()):
            programme = pf.Programme(pf.SCENES, 720, "winter", self.NOW)
            programme.stay(self.NOW+5)
            week = self.NOW + 7*86400
            programme.show_next(["harbour"], week)  # a file that turns up is not a request
            self.assertEqual(programme.at(week)[0], "winter")
            self.assertTrue(programme.staying)
            leave(programme, week)
            self.assertFalse(programme.staying)
            self.assertNotEqual(programme.at(week+4)[0], "winter")
            self.assertLess(programme.at(week+4)[2], 721*1.25)

    def test_resuming_leads_back_to_the_clock(self):
        self.programme.show("winter", self.NOW)
        self.programme.resume()
        self.assertEqual(self.programme.at(self.NOW+20), self.clock.at(self.NOW+20))


class SunTests(unittest.TestCase):
    def test_another_time_of_day_is_reached_in_small_steps(self):
        sun = pf.Sun()
        self.assertEqual(sun.light(DAY, 0), DAY)
        sun.ask("night")
        steps = [sun.light(DAY, tick/24)[0] for tick in range(1, 24*8)]
        self.assertTrue(all(0 <= before - after <= .5 for before, after in zip([12.] + steps, steps)))
        self.assertEqual(steps[-1], -12)
        sun.ask("auto")
        self.assertEqual([sun.light(DAY, 100)[0], sun.light(DAY, 200)], [12, DAY])

    def test_the_clock_is_followed_exactly(self):
        sun = pf.Sun()
        self.assertEqual([sun.light((elevation, True), second)[0] for second, elevation in enumerate((3, -8, 11.125))],
                         [3, -8, 11.125])


class LighterTests(unittest.TestCase):
    def test_the_picture_never_waits_for_a_lookup_table(self):
        loop, lighter = pf.Loop(np.zeros((1, 2, 2), np.uint16), [1000]), pf.Lighter()
        first, second = pf.Light(-3.125, True, .35), pf.Light(-3.25, True, .35)
        self.assertEqual(lighter.settle(first, [loop]), first)
        self.assertEqual(lighter.settle(second, [loop]), first)
        lighter.working.join(10)
        self.assertEqual(lighter.settle(second, [loop]), second)
        self.assertTrue(all(key in pf._LUT565 for key in loop.tables(second)))

    def test_light_that_moves_faster_than_the_tables_are_made_still_moves(self):
        loop, lighter, shown = pf.Loop(np.zeros((1, 2, 2), np.uint16), [1000]), pf.Lighter(), set()
        for tick in range(40):
            shown.add(lighter.settle(pf.Light(-tick/8, False, .65, .15), [loop]))
            if lighter.working and tick % 4 == 3:
                lighter.working.join(10)
        self.assertGreater(len(shown), 8)


class KeyboardTests(unittest.TestCase):
    def keyboard(self):
        keyboard = pf.Keyboard.__new__(pf.Keyboard)
        keyboard.line, keyboard.rest, keyboard.file, keyboard.touched = "", b"", None, 0
        return keyboard

    def test_a_line_is_typed_letter_by_letter(self):
        keyboard = self.keyboard()
        for byte in "pokaż łąkęę".encode():
            self.assertEqual(keyboard.type(bytes([byte]))[0], [])
        keyboard.type(b"\x7f")
        self.assertEqual(keyboard.line, "pokaż łąkę")
        self.assertEqual(keyboard.type(b"\r"), (["pokaż łąkę"], True))
        self.assertEqual(keyboard.line, "")

    def test_pasted_lines_all_count(self):
        keyboard = self.keyboard()
        self.assertEqual(keyboard.type(b"snow\n\nsunset\nharb"), (["snow", "sunset"], True))
        self.assertEqual(keyboard.line, "harb")

    def test_escape_and_ctrl_c_clear_and_arrows_do_nothing(self):
        keyboard = self.keyboard()
        for clear in (b"\x1b", b"\x03"):
            keyboard.type(b"rain")
            self.assertEqual(keyboard.type(b"\x1b[A"), ([], False))
            self.assertEqual(keyboard.line, "rain")
            keyboard.type(clear)
            self.assertEqual(keyboard.line, "")

    def test_an_unfinished_line_is_forgotten_some_time_after_the_last_key(self):
        keyboard = self.keyboard()
        keyboard.type(b"show the")
        keyboard.touched = 100
        self.assertEqual((keyboard.read(119), keyboard.line), (([], False), "show the"))
        self.assertEqual((keyboard.read(121), keyboard.line), (([], True), ""))

    def test_a_job_in_the_background_leaves_the_terminal_alone(self):
        with patch("os.tcgetpgrp", return_value=-1), patch("termios.tcsetattr", side_effect=AssertionError):
            self.assertIsNone(pf.Keyboard().file)


class CaptionTests(unittest.TestCase):
    def test_words_show_near_the_bottom_for_their_time(self):
        caption = pf.Caption(1080)
        caption.say("Harbour coming up.", 5, 100)
        self.assertEqual((caption.showing(104.9), caption.showing(105)), ("Harbour coming up.", ""))
        caption.text = "Harbour coming up."
        self.assertEqual(caption._lines(300), ["Harbour coming", "up."])
        caption.text = pf.Caption.TYPING + "a very long request, " * 20 + "please"
        self.assertTrue(caption._lines(800)[0].endswith("request, please"))
        for words in ("Zażółć", pf.Caption.TYPING + "a very long request " * 20, "a very long reply " * 40):
            image = np.full((1080, 1920), 0x8410, np.uint16)
            caption.say(words, 5, 200)
            caption.draw(image)
            rows, columns = np.nonzero(image != 0x8410)
            self.assertGreater(rows.min(), 820)
            self.assertGreater(columns.min(), 50)
            self.assertLess(columns.max(), 1870)


class WholeFrameTests(unittest.TestCase):
    """The whole frame without a display. Its clock runs as fast as the test does."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for name, colour in (("harbour", (200, 60, 40)), ("lagoon", (40, 160, 200)), ("mesa", (180, 120, 60))):
            Image.new("RGB", (64, 36), colour).save(self.folder/f"{name}.png")
        patch.object(pf, "SCENES", ()).start()
        patch("builtins.print").start()
        for helper in ("ask_claude", "painter"):  # neither the real assistant nor the real painter works for a test
            patch.object(control, helper, side_effect=AssertionError(f"a test called {helper}")).start()
        self.addCleanup(patch.stopall)
        self.now = 720.*1000 + 10
        self.frame = pf.Frame(pf.Pictures(self.folder), pf.Settings(), (64, 36), self.now)
        self.frame.scanned = self.now
        self.play(5)

    def play(self, seconds, step=1/8):
        """Let time pass, giving the background threads theirs; return the pictures drawn."""
        drawn = []
        for _ in range(round(seconds/step)):
            self.now += step
            image = self.frame.picture(self.now, self.now)
            if image is not None:
                drawn.append(image)
            time.sleep(.002)
        return drawn

    def add_lantern(self):
        """A moving scene of four frames that the frame knows but does not bring on by itself."""
        shades = [Image.new("RGB", (64, 36), (shade, shade, shade)) for shade in (80, 120, 160, 200)]
        shades[0].save(self.folder/"lantern.gif", save_all=True, append_images=shades[1:], duration=250, loop=0)
        self.frame.pictures.scan(settled=True)
        self.frame.programme.replace(self.frame.pictures.library, self.now)

    def other(self):
        return next(name for name in self.frame.pictures.library if name != self.frame.shown)

    @property
    def status(self):
        return self.frame.control.status

    def test_a_still_by_day_is_drawn_once(self):
        self.assertEqual(len(self.play(20)), 0)

    def test_showing_a_scene_that_was_asked_for(self):
        name = self.other()
        self.frame.control.say(f"show the {name} at night in the rain")
        self.play(12)
        self.assertEqual((self.status.scene, self.status.time, self.status.weather), (name, "night", "rain"))
        self.assertIn("rain 70%", self.status.sky)
        decoded = self.frame.loop.frames.copy()
        self.assertGreater(len(self.play(2)), 14)  # rain keeps it moving
        np.testing.assert_array_equal(self.frame.loop.frames, decoded)  # and never marks the decoded picture

        self.frame.control.say("back to normal")
        self.play(20)
        self.assertEqual((self.status.time, self.status.weather, self.status.sky), ("auto", "live", "clear"))
        self.assertEqual(self.status.scene, pf.scene_at(self.frame.pictures.library, self.now, 720)[0])

    def test_the_old_picture_stays_until_the_new_one_is_ready_and_then_melts_into_it(self):
        first, name, go = self.frame.shown, self.other(), threading.Event()
        decode = pf.decode_loop

        def slow(*arguments, **options):
            go.wait(10)
            return decode(*arguments, **options)
        with patch.object(pf, "decode_loop", slow):
            self.frame.control.say(f"show the {name}")
            self.play(700, 4)
            self.assertEqual((self.status.scene, self.status.upcoming, self.status.changing), (first, name, True))
            go.set()
            time.sleep(.3)
            fade = self.play(2.9)
        self.assertEqual(self.status.scene, name)
        shades = [int(image[0, 0] >> 11) for image in fade]
        self.assertGreater(len(set(shades)), 3)
        self.assertIn(shades, (sorted(shades), sorted(shades)[::-1]))  # no jump back

    def test_a_scene_asked_for_comes_on_as_a_still_and_moves_once_its_loop_is_there(self):
        self.add_lantern()
        go, decode = threading.Event(), pf.decode_loop

        def slow(*arguments, **options):
            if "wanted" in options:  # the whole loop, not only its first frame
                go.wait(10)
            return decode(*arguments, **options)
        with patch.object(pf, "decode_loop", slow):
            self.frame.control.say("show the lantern")
            self.play(1)
            time.sleep(.3)
            self.play(12)
            self.assertEqual((self.status.scene, len(self.frame.loop.frames)), ("lantern", 1))
            self.assertEqual(len(self.play(4)), 0)
            go.set()
            time.sleep(.3)
            self.play(5)
        self.assertEqual((self.status.scene, len(self.frame.loop.frames)), ("lantern", 4))
        self.assertGreater(len({int(image[0, 0]) for image in self.play(2)}), 3)

    def test_with_little_memory_a_scene_waits_as_a_still_until_the_last_one_has_gone(self):
        self.add_lantern()
        last, seen = weakref.ref(self.frame.loop), []

        def memory(_kind):  # enough for the four frames and what is to stay free, but not beside the last loop
            seen.append(last() is None)
            return 5*64*36*2 + self.frame.cache.spare - (last() is not None)*2*64*36*2
        self.frame.cache.spare = 1000
        with patch.object(pf, "memory", memory), patch.object(pf.LoopCache, "LOOK", .05):
            self.frame.control.say("show the lantern")
            self.play(.5)
            time.sleep(.2)
            self.play(1)  # the last scene is still fading out
            time.sleep(.2)
            self.play(.5)
            self.assertEqual((self.status.scene, len(self.frame.loop.frames)), ("lantern", 1))
            self.assertFalse(any(seen))
            self.play(12)
            time.sleep(.2)
            self.play(8)
        self.assertEqual((self.status.scene, len(self.frame.loop.frames)), ("lantern", 4))
        self.assertEqual((seen[0], seen[-1]), (False, True))

    def test_the_last_request_wins_and_only_one_scene_is_decoded_at_a_time(self):
        running, most, decode = [0], [0], pf.decode_loop

        def counted(*arguments, **options):
            running[0] += 1
            most[0] = max(most[0], running[0])
            time.sleep(.05)
            try:
                return decode(*arguments, **options)
            finally:
                running[0] -= 1
        first = self.frame.shown
        with patch.object(pf, "decode_loop", counted):
            for name in ("lagoon", "mesa", "harbour")*3 + (first,):
                self.frame.control.say(name)
                self.play(.25)
            self.play(15)
        self.assertEqual((self.status.scene, self.status.changing, most[0]), (first, False, 1))
        self.assertEqual(len(self.frame.cache.loops), 1)

    def test_showing_a_scene_and_staying_on_it(self):
        name = self.other()
        self.frame.control.say(f"stay on the {name}")
        self.play(3000, 5)
        self.assertEqual((self.status.scene, self.status.staying), (name, True))

    def test_a_picture_that_cannot_be_shown_never_reaches_the_wall(self):
        before = self.frame.shown
        Image.effect_noise((640, 360), 90).convert("RGB").save(self.folder/"torn.jpg")
        whole = (self.folder/"torn.jpg").read_bytes()
        (self.folder/"torn.jpg").write_bytes(whole[:len(whole)//2])  # its header is fine
        self.play(9)
        time.sleep(.3)
        self.play(3)
        time.sleep(.3)
        self.play(1)
        self.assertNotIn("torn", self.frame.pictures.library)
        self.assertNotIn("torn", self.frame.programme.names)
        self.assertEqual(self.status.scene, before)
        self.play(20)
        self.assertNotIn("torn", self.frame.pictures.library)

    def test_a_scene_broken_from_the_start_is_left_out(self):
        for name in ("harbour", "lagoon", "mesa"):
            if name != "mesa":
                (self.folder/f"{name}.png").unlink()
        Image.effect_noise((640, 360), 90).convert("RGB").save(self.folder/"torn.jpg")
        whole = (self.folder/"torn.jpg").read_bytes()
        (self.folder/"torn.jpg").write_bytes(whole[:len(whole)//2])
        self.frame = pf.Frame(pf.Pictures(self.folder), pf.Settings(start_scene="torn"), (64, 36), self.now)
        self.frame.scanned = self.now
        self.play(8)
        self.assertEqual((self.status.scene, list(self.frame.pictures.library)), ("mesa", ["mesa"]))

    def test_a_painting_comes_on_during_a_stay_but_a_dropped_in_file_does_not(self):
        self.frame.control.say("stay")
        first = self.frame.shown
        Image.new("RGB", (64, 36), "navy").save(self.folder/"kite.png")
        self.play(20)
        self.assertEqual(self.status.scene, first)
        self.frame.control.painted.add("fjord")
        Image.new("RGB", (64, 36), "teal").save(self.folder/"fjord.png")
        self.play(20)
        self.assertEqual(self.status.scene, "fjord")

    def test_a_picture_dropped_in_fades_in_within_seconds(self):
        Image.new("RGB", (64, 36), "navy").save(self.folder/"kite.png")
        self.play(11)
        time.sleep(.3)
        self.play(4)
        self.assertEqual((self.status.scene, self.status.changing), ("kite", False))
        self.assertGreater(self.frame.programme.at(self.now)[2], 700)

    def test_words_told_from_outside_are_shown_and_taken_away(self):
        self.frame.control.tell("yes?", 6)
        self.assertEqual(len(self.play(2)), 1)
        self.assertEqual(self.frame.caption.text, "yes?")
        self.frame.control.tell("", 0)
        np.testing.assert_array_equal(self.play(1)[-1], self.frame.loop.frames[0])
        self.frame.caption.say("› a", 5, self.now)
        self.frame.control.tell("yes?", 6)
        self.play(1)
        self.assertEqual(self.frame.caption.text, "› a")  # what is being typed stays

    def test_words_leave_the_decoded_picture_alone(self):
        decoded = self.frame.loop.frames.copy()
        self.frame.caption.say("hello", 1, self.now)
        words = self.play(.5)[-1]
        self.assertFalse((words == decoded[0]).all())
        np.testing.assert_array_equal(self.frame.loop.frames, decoded)
        np.testing.assert_array_equal(self.play(2)[-1], decoded[0])

    def test_the_next_scene_is_decoded_shortly_before_its_turn(self):
        self.assertEqual(len(self.frame.cache.loops), 1)
        self.now += self.frame.programme.at(self.now)[2] - 60
        self.play(2)
        self.assertEqual(len(self.frame.cache.loops), 2)


def tiny_animation(path, colors=((200, 40, 40), (40, 200, 40), (40, 40, 200)), durations=(50, 100, 150)):
    frames = [Image.new("RGB", (32, 18), color) for color in colors]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=list(durations), loop=0)


def save_png(path, color, when=1, mode="RGB"):
    """A small PNG with a set modification time, so a rewrite always looks changed."""
    Image.new(mode, (64, 36), color).save(path)
    os.utime(path, ns=(when*10**9, when*10**9))
    return path.read_bytes()


class DropInTests(unittest.TestCase):
    def test_gifs_and_stills_in_the_scenes_folder_join_the_playlist(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            tiny_animation(folder/"tiny.gif")
            Image.new("RGB", (64, 36), (90, 90, 90)).save(folder/"still.png")
            mask = Image.new("L", (64, 36))
            mask.paste(255, (0, 0, 8, 4))
            mask.save(folder/"still-glow.png")
            (folder/"broken.gif").write_bytes(b"not a gif")
            library = pf.Pictures(folder).library
            self.assertEqual(list(library)[:10], list(pf.SCENES))
            self.assertEqual(list(library)[10:], ["still", "tiny"])

            loop = pf.decode_loop("tiny", library["tiny"], (64, 36))
            self.assertEqual(loop.frames.shape, (3, 36, 64))
            self.assertEqual(loop.ends, [50, 150, 300])
            tiny_animation(folder/"tiny.webp")
            self.assertEqual(pf.decode_loop("tiny", folder/"tiny.webp", (64, 36)).ends, [50, 150, 300])
            self.assertEqual(int(loop.frame(.12)[0, 0]), int(loop.frames[1][0, 0]))
            self.assertEqual(int(loop.frame(.31)[0, 0]), int(loop.frames[0][0, 0]))

            still = pf.decode_loop("still", library["still"], (64, 36))
            self.assertEqual(len(still.glow), 8*4)

    def test_pictures_join_change_and_leave_while_the_frame_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            pictures = pf.Pictures(folder)
            path = folder/"harbour.png"
            whole = save_png(path, (90, 90, 90))
            path.write_bytes(whole[:len(whole)//2])  # still being copied in
            self.assertEqual((pictures.scan(), pictures.scan()), ([], []))
            self.assertNotIn("harbour", pictures.library)
            path.write_bytes(whole)
            self.assertEqual((pictures.scan(), pictures.scan()), ([], ["harbour"]))
            self.assertEqual(pictures.scan(), [])

            save_png(path, (10, 120, 200), when=2)
            self.assertEqual(pictures.scan(), [])  # the old version shows until the copy settles
            self.assertIn("harbour", pictures.library)
            self.assertEqual(pictures.scan(), ["harbour"])
            save_png(folder/"harbour-glow.png", 255, mode="L")
            self.assertEqual((pictures.scan(), pictures.scan()), ([], ["harbour"]))

            path.unlink()
            self.assertEqual(pictures.scan(), [])
            self.assertNotIn("harbour", pictures.library)

    def test_a_replaced_picture_is_decoded_afresh(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            save_png(folder/"harbour.png", (200, 0, 0))
            pictures = pf.Pictures(folder)
            cache = pf.LoopCache(pictures, (64, 36))

            def corner():
                cache.decode("harbour")
                if cache.worker:
                    cache.worker.join(10)
                return unpack(int(cache.get("harbour").frames[0, 0, 0]))
            self.assertEqual(corner(), (198, 0, 0))
            save_png(folder/"harbour.png", (0, 0, 200), when=2)
            pictures.scan(), pictures.scan()
            self.assertIsNone(cache.get("harbour"))
            self.assertEqual(corner(), (0, 0, 198))

    def test_a_name_that_cannot_be_printed_is_left_out(self):
        with tempfile.TemporaryDirectory() as folder:
            Image.new("RGB", (64, 36)).save(Path(folder)/"plain.png")
            os.rename(Path(folder)/"plain.png", os.fsencode(folder) + b"/\xb6nieg.png")
            self.assertEqual(list(pf.Pictures(Path(folder)).library), list(pf.SCENES))

    def test_gif_export_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            tiny_animation(folder/"tiny.gif", durations=(125, 125, 125))
            output = folder/"share.gif"
            pf.export_gif("tiny", folder/"tiny.gif", DAY, output, width=64)
            source = [np.full((36, 64, 3), color) for color in ((200, 40, 40), (40, 200, 40), (40, 40, 200))]
            with Image.open(output) as gif:
                self.assertEqual((gif.n_frames, gif.info["loop"]), (3, 0))
                for index, expected in enumerate(source):
                    gif.seek(index)
                    frame = np.asarray(gif.convert("RGB")).astype(int)
                    self.assertLess(np.abs(frame-expected).mean(), 10, index)


def colour565(rgb):
    return int(pf.to565(np.array(rgb, np.float32)))


class WeatherTests(unittest.TestCase):
    SKY, MEADOW = (70, 140, 230), (120, 180, 60)

    def test_cloud_greys_and_darkens_the_day(self):
        clear, grey = (pf.relight(np.array(self.MEADOW), pf.Light(12., False, 1, cloud)) for cloud in (0, 1))
        self.assertLess(grey.sum(), clear.sum())
        self.assertLess(np.ptp(grey), np.ptp(clear))
        self.assertFalse(pf.as_painted(pf.Light(12., False, 1, .5)))

    def test_under_cloud_a_blue_sky_turns_grey_and_flowers_keep_some_colour(self):
        cloudy = pf.Light(12., False, 1, 1.)
        sky, poppy = (pf.relight(np.array(colour), cloudy) for colour in (self.SKY, (220, 40, 30)))
        self.assertLess(np.ptp(sky), .3*np.ptp(self.SKY))
        self.assertGreater(np.ptp(poppy), .5*190)
        self.assertGreater(sky.mean(), 120)  # a pale sky, not a dark one

    def test_fog_veils_the_day_and_lifts_the_night(self):
        clear = pf.relight(np.array(self.MEADOW), DAY)
        foggy = pf.relight(np.array(self.MEADOW), pf.Light(*DAY, 1, 0, 1))
        self.assertLess(np.ptp(foggy), np.ptp(clear))  # greyer
        night_black = pf.relight(np.zeros(3), NIGHT).sum()
        self.assertGreater(pf.relight(np.zeros(3), pf.Light(*NIGHT, 1, 0, 1)).sum(), night_black + 30)

    def test_a_moonless_night_is_darker_with_brighter_stars(self):
        moonless, full = pf.Light(*NIGHT, 0), pf.Light(*NIGHT, 1)
        self.assertLess(pf.relight(np.array(self.SKY), moonless).sum(), .8*pf.relight(np.array(self.SKY), full).sum())
        self.assertGreater(pf.star_strength(moonless), pf.star_strength(full))
        self.assertEqual(pf.star_strength(pf.Light(*NIGHT, 1, 1.)), 0)  # overcast

    def test_lamps_glow_through_cloud(self):
        warm = colour565((230, 150, 60))
        lamps = brightness(pf.lut565(pf.Light(*NIGHT, 0, 1.), glow=True)[0][warm])
        self.assertGreaterEqual(lamps, brightness(pf.lut565(DAY)[0][warm]))

    def test_a_scene_with_its_own_weather_keeps_it(self):
        frames = np.full((1, 36, 64), colour565(self.MEADOW), np.uint16)
        own, open_ = pf.Loop(frames, [1000], weather=False), pf.Loop(frames, [1000])
        cloudy = pf.Light(12., False, 1, 1.)
        np.testing.assert_array_equal(own.lit(0, cloudy), frames[0])
        self.assertFalse((open_.lit(0, cloudy) == frames[0]).all())

    def test_rain_and_snow_fall_over_the_picture_and_lighten_it(self):
        black = np.zeros((108, 192), np.uint16)
        drops = pf.Precipitation(192, 108)
        for weather in (pf.Weather(rain=1, wind=.5), pf.Weather(snow=1)):
            first, later = black.copy(), black.copy()
            drops.draw(first, 0, weather, pf.Light(*DAY))
            drops.draw(later, .125, weather, pf.Light(*DAY))
            self.assertGreater((first > 0).mean(), .01)
            self.assertFalse((first == later).all())  # it moves

    def test_lightning_flickers_now_and_then(self):
        flashes = [pf.lightning(tick/8) for tick in range(8*120)]
        self.assertTrue(.005 < np.mean(np.array(flashes) > 0) < .1)
        self.assertEqual(max(flashes), 1)


class MoonTests(unittest.TestCase):
    def moon(self, altitude, azimuth=180, phase=0, bright_side=90):
        return pf.Moon(altitude, azimuth, phase, bright_side, True)

    def test_the_moon_stands_as_high_in_the_sky_as_it_really_is(self):
        sky = np.zeros((1080, 1920), bool)
        sky[:500] = True
        high, low = pf.moon_spot(sky, self.moon(50)), pf.moon_spot(sky, self.moon(5))
        self.assertLess(high[1], low[1])
        self.assertEqual(high[0], 960)  # due south, in the middle
        self.assertLess(pf.moon_spot(sky, self.moon(30, azimuth=120))[0], 960)  # east, on the left
        self.assertIsNone(pf.moon_spot(sky, self.moon(-3)))
        sky[50:400, 860:1060] = False  # a cloud in the way: the moon shows beside it
        x, y = pf.moon_spot(sky, self.moon(40))
        self.assertTrue(x < 860 - pf.MOON_RADIUS or x > 1060 + pf.MOON_RADIUS or y > 400 + pf.MOON_RADIUS)
        self.assertLess(abs(x - 960), 1920//8 + 1)
        sky[:] = False
        sky[:200, :300] = True  # sky only far off to the east
        self.assertIsNone(pf.moon_spot(sky, self.moon(40)))

    def test_its_lit_side_faces_the_sun(self):
        image = np.zeros((200, 200), np.uint16)
        pf.draw_moon(image, (100, 100), self.moon(30, phase=90, bright_side=90), 1)
        disc = pf._RGB8[image].sum(axis=2)
        right, left = disc[85:115, 102:120].mean(), disc[85:115, 80:98].mean()
        self.assertGreater(right, 4*left)
        self.assertGreater(left, 0)  # earthshine

    def test_the_moon_is_the_same_with_and_without_the_c_helper(self):
        """Near an edge too, and with something passing in front."""
        rng = np.random.default_rng(1)
        sky = rng.integers(0, 5, (300, 400), np.uint16)*0x0841
        frame, first = sky.copy(), sky.copy()
        frame[80:120, 60:90] = 0xFFFF  # a balloon
        for spot in ((75, 100), (3, 290), (201, 151)):
            pictures = []
            for helper in (fastpixels._C, None):
                image = frame.copy()
                with patch.object(fastpixels, "_C", helper):
                    pf.draw_moon(image, spot, self.moon(30, phase=40), .8, frame, first)
                self.assertFalse((image == frame).all())
                self.assertTrue((image[80:120, 60:90] == 0xFFFF).all())
                pictures.append(image)
            self.assertLess((pictures[0] != pictures[1]).mean(), 1e-4)

    def test_the_moon_shows_on_a_clear_night_only(self):
        frames = np.full((1, 1080, 1920), colour565(WeatherTests.SKY), np.uint16)
        sky = np.zeros((1080, 1920), bool)
        sky[:500] = True
        loop = pf.Loop(frames, [1000], sky=sky)
        moon = self.moon(40)
        plain = loop.lit(0, NIGHT)
        self.assertFalse((loop.lit(0, NIGHT, moon) == plain).all())
        np.testing.assert_array_equal(loop.lit(0, pf.Light(*NIGHT, 1, 1.), moon), loop.lit(0, pf.Light(*NIGHT, 1, 1.)))
        np.testing.assert_array_equal(loop.lit(0, DAY, moon), frames[0])


class TerminalTests(unittest.TestCase):
    def test_terminal_sizes_and_phases(self):
        for width, height in [(100, 30), (80, 24), (50, 30), (40, 18), (20, 8)]:
            for t in (0, 15, 30, 60, 90):
                c = render_text(width, height, t)
                self.assertEqual(len(c.cells), height)
                self.assertTrue(all(len(row) == width for row in c.cells))
                self.assertTrue(all(ord(ch) < 128 for row in c.cells for ch, _ in row))


if __name__ == "__main__":
    unittest.main()
