import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

import ears

SCENES = ("harbour", "giraffes", "volcano", "jungle", "winter")
LETTERS = [*" abcdefghijklmnopqrstuvwxyz", ",", ".", "!", "?", "<blk>"]


class FakeReader(ears.Reader):
    """The real choice of a request, over letters instead of a recogniser."""
    def __init__(self):
        self.blank = len(LETTERS) - 1
        self.tokens = [letter.replace(" ", "▁") for letter in LETTERS]
        self.marks = [LETTERS.index(mark) for mark in ",.!?"]
        self.spelled = {letter: [i] for i, letter in enumerate(LETTERS[:27])}
        self.names, self.scenes = ears.Sentences(self.NAMES, self.spelled), ()
        self.learn(SCENES)

    def listen(self, sound):
        return sound  # already what a recogniser would make of it


def heard(text, sure=9., wrong={}):
    """What a recogniser makes of clear speech. Letters in wrong are heard as another one, but not surely."""
    rows = []
    for letter in f" {text}":
        for token in (letter, "<blk>"):
            row = np.full(len(LETTERS), -sure, np.float32)
            row[LETTERS.index(wrong.get(token, token))] = 0
            if token in wrong:
                row[LETTERS.index(token)] = -1
            rows.append(row)
    return np.array(rows)


class RequestTests(unittest.TestCase):
    def setUp(self):
        self.reader = FakeReader()

    def test_every_request_is_certain_and_english(self):
        known = ears.requests(SCENES)
        self.assertLess({"show giraffes", "show the harbour", "next", "back to normal", "make it rain", "let it snow",
                         "show the volcano at night", "show me the jungle in the rain"}, set(known))
        self.assertFalse({word for text in known for word in text.split()} & {"zyrafy", "las", "swit", "pokaz", "noc"})
        for text in known:
            self.assertTrue(ears.control.understand(text, SCENES)[1], text)

    def test_the_request_after_the_call_is_read(self):
        for said, taken in (("hello jarvis show giraffes", "show giraffes"), ("hello jarvis next", "next"),
                            ("hello jarvis, show the harbour at night.", "show the harbour at night"),
                            ("helo jarvis show jiraffs", "show giraffes"), ("hello jarvis make it rein", "make it rain")):
            self.assertEqual(self.reader.read(heard(said))[0], taken, said)

    def test_a_request_with_a_letter_lost_is_still_read(self):
        self.assertEqual(self.reader.read(heard("hello jarvis show the volcano", wrong={"c": "g"}))[0], "show the volcano")

    def test_other_talk_is_not_a_request(self):
        for said in ("hello jarvis", "hello jarvis how was your day at the office", "hello jarvis where are my keys"):
            self.assertEqual(self.reader.read(heard(said))[0], "", said)

    def test_a_painting_is_passed_on_in_its_own_words(self):
        for said in ("hello jarvis paint a castle by a lake", "hello jarvis, please paint a castle by a lake"):
            self.assertIn("paint a castle by a lake", self.reader.read(heard(said))[0])
        self.assertEqual(self.reader.read(heard("hello jarvis he wants to paint the fence"))[0], "")

    def test_only_the_call_is_taken_for_the_call(self):
        self.assertGreater(self.reader.called(heard("so hello jarvis")), self.reader.CALLED)
        for said in ("hello there my friend", "the harvest is over", "good evening everybody"):
            self.assertLess(self.reader.called(heard(said)), self.reader.CALLED, said)


class EarsTests(unittest.TestCase):
    """The order of things, with a net, a reader and pauses that do as they are told."""
    STEP = ears.STEP/ears.RATE

    def setUp(self):
        self.now, self.scores, self.speech, self.fits = 0, {}, (), True
        self.calls, self.asks, self.silences, self.reads = [], [], 0, []
        test = self

        class Call:
            LIMIT = ears.Call.LIMIT
            forget = lambda _: None
            hear = lambda _, sound: test.scores.get(test.now, -9.)

        class Pauses:
            PIECE = ears.Pauses.PIECE
            forget = lambda _: None
            hear = lambda _, sound: [float(any(a <= test.now*test.STEP < b for a, b in test.speech))]*2 + [0.]*0

        class Reader:
            called = lambda _, sound: 0. if test.fits else -99.

            def read(self, sound):
                test.reads.append(len(sound)/ears.RATE)
                return test.answer, "written"
        class Steady:
            quiet = False
            out_of = lambda self, sound: sound
        self.answer = "next"
        for name, fake in (("Call", Call), ("Pauses", Pauses), ("Steady", Steady)):
            patch.object(ears, name, fake).start()
        self.addCleanup(patch.stopall)
        self.ears = ears.Ears(Reader(), self.calls.append, lambda text, _: self.asks.append((text, self.now*self.STEP)),
                              self.nothing)

    def nothing(self):
        self.silences += 1

    def run_for(self, seconds):
        for _ in range(round(seconds/self.STEP)):
            self.now += 1
            self.ears.hear(np.zeros(ears.STEP, np.float32))

    def call_at(self, *seconds):
        for at in seconds:
            self.scores |= {round(at/self.STEP) + i: 3. - abs(i) for i in (-1, 0, 1)}

    def test_a_request_is_read_once_it_is_over(self):
        self.call_at(3)
        self.speech = ((2, 4.5),)
        self.run_for(10)
        self.assertEqual((len(self.calls), [text for text, _ in self.asks]), (1, ["next"]))
        self.assertTrue(4.7 < self.asks[0][1] < 5.8, self.asks)
        self.assertGreater(self.reads[0], 2.5)  # with the call before it

    def test_what_the_reader_does_not_take_for_the_call_does_nothing(self):
        self.fits = False
        self.call_at(3, 5)
        self.speech = ((2, 9),)
        self.run_for(12)
        self.assertEqual((self.calls, self.asks, self.reads), ([], [], []))

    def test_the_request_may_come_after_a_pause(self):
        self.call_at(3)
        self.speech, self.answer = ((2, 3.1),), ""
        self.run_for(5.5)
        self.assertEqual(self.asks, [])
        self.speech, self.answer = ((5.7, 6.7),), "next"
        self.run_for(4)
        self.assertEqual([text for text, _ in self.asks], ["next"])

    def test_a_breath_after_the_call_does_not_end_the_request(self):
        """ "Hello Jarvis", a false start, a second of silence, and then the request."""
        self.call_at(3)
        self.speech, self.answer = ((2, 3.4), (4.6, 4.7)), ""
        self.run_for(6)
        self.assertEqual((self.asks, self.silences), ([], 0))
        self.speech, self.answer = ((6, 7),), "next"
        self.run_for(4)
        self.assertEqual([text for text, _ in self.asks], ["next"])
        self.assertLess(len(self.reads), 6)  # reading takes a while, so not at every step

    def test_the_call_alone_is_given_up_quietly(self):
        self.call_at(3)
        self.answer = ""
        self.run_for(12)
        self.assertEqual((len(self.calls), self.asks, self.silences), (1, [], 1))

    def test_with_the_television_on_a_request_still_comes_through(self):
        self.call_at(3)
        self.speech = ((0, 99),)
        self.run_for(8)
        self.assertEqual([text for text, _ in self.asks], ["next"])

    def test_talk_that_never_ends_is_given_up(self):
        self.call_at(3)
        self.speech, self.answer = ((0, 99),), ""
        self.run_for(12)
        self.assertEqual([text for text, _ in self.asks], [""])
        self.assertLess(self.asks[0][1], 11)

    def test_a_second_call_begins_again(self):
        self.call_at(3, 6)
        self.answer = ""
        self.run_for(14)
        self.assertEqual((len(self.calls), self.silences), (2, 1))


class SleepTests(unittest.TestCase):
    def test_the_net_sleeps_in_silence_and_then_hears_what_it_missed(self):
        heard, now = [], [0]

        class Call:
            LIMIT = 0.
            forget = lambda _: None

            def hear(self, sound):
                heard.append(int(sound[0]))
                return 5. if 97 <= sound[0] <= 99 else -9.  # the call is over just before the first loud step

        class Steady:
            quiet = property(lambda _: now[0] != 100)
            out_of = lambda self, sound: sound

        class Reader:
            called = lambda _, sound: 0.
        calls = []
        with patch.multiple(ears, Call=Call, Steady=Steady, Pauses=lambda: type("P", (), {"forget": lambda _: None, "hear": lambda *_: []})()):
            listener = ears.Ears(Reader(), lambda fit: calls.append(now[0]))
            for now[0] in range(101):
                listener.hear(np.full(ears.STEP, now[0], np.float32))
        awake = ears.Ears.AWAKE
        self.assertEqual(heard, [*range(awake), *range(100 - awake, 101)])
        self.assertEqual(calls, [100])

    def test_a_voice_is_not_quiet_and_the_noise_is(self):
        steady, rng = ears.Steady(), np.random.default_rng(2)
        quiet = []
        for step in range(200):
            sound = rng.standard_normal(ears.STEP)*.002
            if step >= 190:
                sound += .003*np.sin(2*np.pi*500*np.arange(ears.STEP)/ears.RATE)
            steady.out_of(sound.astype(np.float32))
            quiet.append(steady.quiet)
        self.assertEqual(sum(quiet[:100]), 0)  # it has to know the noise first
        self.assertGreater(sum(quiet[130:190]), 58)
        self.assertEqual(sum(quiet[191:]), 0)


class SteadyTests(unittest.TestCase):
    def test_a_hum_goes_and_a_voice_stays(self):
        """A weak tone that comes and goes like a voice, in a hum five times as strong and a noise that never changes."""
        steady, time = ears.Steady(), np.arange(ears.RATE*20)/ears.RATE
        noise = np.random.default_rng(1).standard_normal(len(time))*.002
        speaks = (time > 15) & (time % 1 < .5)
        sound = (.05*np.sin(2*np.pi*120*time) + noise + .01*np.sin(2*np.pi*600*time)*speaks).astype(np.float32)
        clean = np.concatenate([steady.out_of(sound[i:i + ears.STEP]) for i in range(0, len(sound), ears.STEP)])
        level = lambda sound, chosen: np.sqrt(np.mean(sound[chosen]**2))
        voice, silence = speaks & (time % 1 > .1) & (time % 1 < .4), (time > 15) & (time % 1 > .6)
        self.assertLess(level(sound, voice)/level(sound, silence), 1.1)
        self.assertGreater(level(clean, voice)/level(clean, silence), 5)
        self.assertAlmostEqual(level(clean, voice), .01/2**.5*steady.GAIN, delta=.006)


class DistanceTests(unittest.TestCase):
    def test_calls_are_counted_for_each_place_and_state_of_the_room(self):
        """The user calls where the frame says so; the call from 3 m with the wardrobe open is lost once, and one is heard twice."""
        words, output = [], io.StringIO()

        class Fake(ears.Ears):
            def __init__(self, reader, called, asked, nothing):
                self.called, self.asked, self.line = called, asked, None

            def hear(self, sound):
                if self.line != words[-1] and "say once" in words[-1]:
                    self.line = words[-1]
                    if "wardrobe open, 3 m, 1 of 2" not in self.line:
                        for _ in range(2 if "1 of 2" in self.line else 1):
                            self.called(0.)
                        self.asked("show the giraffes", "written")
        silence = (np.zeros(ears.STEP, np.float32) for _ in iter(int, 1))
        with patch.multiple(ears, Ears=Fake, Reader=FakeReader, sound=lambda: silence, scenes_now=lambda: SCENES,
                            tell=lambda text, seconds: words.append(text)), redirect_stdout(output):
            ears.test([1, 3], 2, ["wardrobe closed", "wardrobe open"], None)
        self.assertEqual(words[-1], "wardrobe closed: 1 m 2 of 2, 3 m 2 of 2 · wardrobe open: 1 m 2 of 2, 3 m 1 of 2")
        self.assertEqual(output.getvalue().count("MISSED"), 1)


class MicrophoneTests(unittest.TestCase):
    def test_only_cards_that_listen_and_usb_first(self):
        with tempfile.TemporaryDirectory() as folder:
            for card, name, parts in ((0, "Headphones", ("pcm0p",)), (1, "Built", ("pcm0c",)), (2, "C920", ("pcm0c", "usbid"))):
                for part in parts:
                    (Path(folder)/f"card{card}/{part}").mkdir(parents=True)
                (Path(folder)/f"card{card}/id").write_text(name + "\n")
            self.assertEqual(ears.microphones(Path(folder)), ["C920", "Built"])

    def test_the_service_can_neither_keep_nor_send_what_it_hears(self):
        unit = Path(ears.__file__).with_name("pixel-frame-ears.service.in").read_text().splitlines()
        for line in ("ProtectSystem=strict", "ProtectHome=read-only", "IPAddressDeny=any", "IPAddressAllow=localhost"):
            self.assertIn(line, unit)


if __name__ == "__main__":
    unittest.main()
