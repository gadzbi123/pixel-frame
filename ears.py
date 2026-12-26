"""Hear "Hello Jarvis", and pass on what is asked for after it.

Runs beside the frame, as a service of its own, and does all its listening on this computer:
no sound is kept and none is sent anywhere. (Only --test keeps it, and only with --keep.)
It works in steps, each only after the one before:

  Steady    takes out the noise that never changes, such as the hum of a fan. While there is nothing else,
            the rest sleeps, and then hears the last two seconds again
  Call      a small net that listens all the time for "Hello Jarvis" and knows nothing else. It is eager:
            it misses few calls, but also takes other words for one, dozens of times in an hour of talk
  Reader    a speech recogniser, which has the last word on whether that was the call
  Pauses    tells speech from silence, to find the end of the request
  Reader    again. It does not write down what it hears, but says which of the requests that the frame
            knows fits best, so a request half lost in the echo of a room still counts

A request that fits none of them is not passed on, so talk after a false alarm goes nowhere.

  ears.py                    listen, and send the requests to the frame
  ears.py --test 1 2 3 5     call it five times from each of these distances, and see how many it hears;
                             --rooms "wardrobe closed" "wardrobe open" does it once for each
  ears.py --fetch            get the models once, about 110 MB
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import re
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from collections import deque
from io import BytesIO
from pathlib import Path

import numpy as np

import control

RATE = 16000
STEP = 1280            # samples heard at a time: 80 ms
MODELS = Path(os.environ.get("XDG_CACHE_HOME") or Path.home()/".cache")/"pixel-frame/ears/models"
CALL = MODELS/"call.npz"
FRAME = "http://127.0.0.1:8377"


WORDS_FROM = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/"
SPEECH_FROM = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
PARAKEET = "sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8"
FILES = {  # address: (sha256, {what to keep as: which file of an archive, or "" for the file itself})
    WORDS_FROM + "melspectrogram.onnx": ("ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f", {"melspectrogram.onnx": ""}),
    WORDS_FROM + "embedding_model.onnx": ("70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f", {"embedding_model.onnx": ""}),
    SPEECH_FROM + "silero_vad.onnx": ("9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6", {"silero_vad.onnx": ""}),
    SPEECH_FROM + PARAKEET + ".tar.bz2": ("17f945007b52ccd8b7200ffc7c5652e9e8e961dfdf479cefcabd06cf5703630b",
                                          {"reader.onnx": f"./{PARAKEET}/model.int8.onnx", "reader-tokens.txt": f"./{PARAKEET}/tokens.txt"}),
}


def fetch() -> None:
    """Get the models that are not there yet."""
    MODELS.mkdir(parents=True, exist_ok=True)
    for address, (digest, files) in FILES.items():
        if all((MODELS/name).is_file() for name in files):
            continue
        print(f"getting {address.rsplit('/', 1)[1]}", flush=True)
        with urllib.request.urlopen(address, timeout=60) as reply:
            data = reply.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"{address} is not the file it was. Nothing of it was kept.")
        for name, inside in files.items():
            if inside:
                with tarfile.open(fileobj=BytesIO(data)) as archive:
                    content = archive.extractfile(inside).read()
            else:
                content = data
            part = MODELS/f"{name}.part"
            part.write_bytes(content)
            part.replace(MODELS/name)
    if not CALL.is_file():
        raise SystemExit(f"{CALL} is missing: the net that knows the call. See the README.")


def model(name: str, threads: int = 1):
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"  # it would tell its maker about its use
    import onnxruntime  # here, so that everything else works without it
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")  # leave the processor to the frame
    return onnxruntime.InferenceSession(str(MODELS/name), options, providers=["CPUExecutionProvider"])


# The call --------------------------------------------------------------------

class Call:
    """Scores the last two seconds: above LIMIT somebody may just have said "Hello Jarvis"."""
    LIMIT = -2.
    LOOK = 16  # embeddings that the net sees

    def __init__(self):
        self.mel, self.embedding = model("melspectrogram.onnx"), model("embedding_model.onnx")
        net = np.load(CALL)
        self.mean, self.spread = net["mean"], net["spread"]
        self.layers = [(net[f"weights{i}"].astype(np.float32), net[f"bias{i}"].astype(np.float32)) for i in range(3)]
        self.forget()

    def forget(self) -> None:
        self.tail = np.zeros(480, np.float32)
        self.bands = np.zeros((0, 32), np.float32)
        self.seen = np.zeros((0, 96), np.float32)

    def hear(self, sound: np.ndarray) -> float:
        """Take in the next STEP samples, full scale 1; return the score up to now."""
        sound = np.concatenate([self.tail, sound.astype(np.float32)*32767])
        self.tail = sound[-480:]
        bands = self.mel.run(None, {self.mel.get_inputs()[0].name: sound[None]})[0].reshape(-1, 32)/10 + 2
        self.bands = np.concatenate([self.bands, bands])[-76:]
        if len(self.bands) < 76:
            return -9.
        seen = self.embedding.run(None, {self.embedding.get_inputs()[0].name: self.bands[None, :, :, None]})[0].reshape(1, 96)
        self.seen = np.concatenate([self.seen, (seen - self.mean)/self.spread])[-self.LOOK:]
        return self.score(self.seen) if len(self.seen) == self.LOOK else -9.

    def score(self, seen: np.ndarray) -> float:
        value = seen.reshape(1, -1)
        for index, (weights, bias) in enumerate(self.layers):
            value = value @ weights + bias
            if index < 2:
                value = np.maximum(value, 0)
        return float(value[0, 0])


class Pauses:
    """How sure it is that somebody speaks in a piece of sound."""
    PIECE = 512

    def __init__(self):
        self.net = model("silero_vad.onnx")
        self.forget()

    def forget(self) -> None:
        self.state = {i.name: np.zeros([d if isinstance(d, int) else 1 for d in i.shape], np.float32)
                      for i in self.net.get_inputs() if i.name in ("h", "c")}
        self.rest = np.zeros(0, np.float32)

    def hear(self, sound: np.ndarray) -> list[float]:
        """One value for every 32 ms."""
        self.rest, said = np.concatenate([self.rest, sound.astype(np.float32)]), []
        while len(self.rest) >= self.PIECE:
            piece, self.rest = self.rest[:self.PIECE], self.rest[self.PIECE:]
            value, self.state["h"], self.state["c"] = self.net.run(
                None, {"x": piece[None], **self.state})
            said.append(float(value.reshape(-1)[0]))
        return said


# The request -------------------------------------------------------------------

# The reader knows English only, and to it a Polish word is a poor fit for anything that is said.
POLISH = set("""balonow balony bedzie bezchmurnie bez boze burza burze burzy chce chmur chmury choinka choinke ciemno co
 cos dalej deszcz deszczem deszczowo deszczu dnia do drzewa dzien dzungla dzungle erupcja erupcje fala fale innego inny jesien
 jesieni jezioro kaczki kanion koniec koralowa kwiatow kwiatami kwiaty kwitnace laguna lagune laka las lasu lawa lawe lodzie mgla
 mgle mglisto morze mzawka mzy na narodzenie nastepna nastepne nastepny niech nie noc noca nocy normalnie normy obraz pada
 palmy pauza pioruny plaza plaze pochmurno pogoda poludnie poranek portu prawdziwa przystan przywroc pustynia pustynie rafa
 rafe rano ryby sawanna sawanne slonce slonecznie slonie sloneczna slonca snieg sniegiem sniegu staw stawu swieta swit sypie
 to traba w we wdospad wielka wieczor wieczorem wisnie wlacz wodospad wroc wschod wulkan wulkanu wydmy wybrzeze wylacz
 zachmurzenie zachod zatrzymaj zima zime zimy zmien zmieniaj zmierzch zostan zostaw zyrafa zyrafy aktualna automatycznie
 powietrzna pora resetuj swiatlo za z""".split()) - {"to", "do"}


# How words arrive through an echo or with an accent, in the reader's spelling.
ALSO = {"giraffes": "giraffs|jiraffs|jraffs|geraffs|girafs|jirafs|jiraffes", "jungle": "jungel|jangle|jungo|dzungle",
        "volcano": "vulcano|volkano|volcanoe|wolcano|vocano", "harbour": "arbour|harbur|harber|habour|harba",
        "tornado": "tornada|tornato|tarnado", "desert": "dessert|desart|dezert", "reef": "reeve|rif|riff",
        "waterfall": "water fall|waterfalls|watterfall", "savanna": "savana|sawanna", "christmas": "crismas|kristmas",
        "tsunami": "sunami|tsunamy|zunami", "seaside": "sea side|see side|seesite", "balloons": "baloons|ballons|bloons",
        "meadow": "medow|meddow", "autumn": "autum|ottum|ootum", "winter": "vinter|wintar", "woodland": "wood land|woodlands",
        "blossom": "blosom|blossoms|blosoms", "eruption": "erruption|iruption", "lagoon": "laguun|lagune", "night": "nite|nights",
        "rain": "rein|raine|rane", "snow": "sno|snou", "next": "nex|necks|nekst", "normal": "normale|norma", "storm": "storme|sturm"}


def ways(text: str) -> list[str]:
    """A sentence, and the same with one of its words as it may arrive."""
    return [text] + [re.sub(rf"\b{word}\b", other, text) for word, others in ALSO.items() if re.search(rf"\b{word}\b", text)
                     for other in others.split("|")]


def requests(scenes) -> list[str]:
    """Everything that can be asked for, in the words people use. Each is plain and has one certain meaning."""
    said = set()
    for scene in scenes:
        for name in (control.plain(scene) + "|" + control.SCENE_WORDS.get(scene, "")).split("|"):
            said |= {before + name for before in ("", "show ", "show the ", "show me ", "show me the ", "go to the ") if name}
            said |= {before + name + after for before in ("show ", "show the ", "show me the ") if name
                     for after in (" at night", " at sunset", " in the rain", " in the snow", " in the fog")}
    for (kind, _), phrases in control.PHRASES.items():
        if kind in ("normal", "stay", "next"):
            said |= set(phrases.split("|")) | {f"go {phrase}" for phrase in phrases.split("|") if phrase.startswith("back")}
        elif kind in ("time", "weather"):
            said |= {before + phrase for phrase in phrases.split("|") for before in ("", "make it ", "let it ", "show ")}
    return sorted(text for text in said if not POLISH & set(text.split()) and control.understand(text, scenes)[1])


def meaning(text: str, scenes) -> list[tuple[str, str]]:
    return sorted((ask.kind, ask.value) for ask in control.understand(text, scenes)[0])


class Sentences:
    """Sentences as a tree in which they share their beginnings, with every way to spell them in pieces of words."""
    LONGEST = 9  # letters in one piece

    def __init__(self, texts, spelled: dict[str, list[int]]):
        tree, ends = {"": 0}, []
        for text in texts:
            text = " " + text
            for i in range(1, len(text) + 1):
                tree.setdefault(text[:i], len(tree))
            ends.append(tree[text])
        steps = [(node, tree[text[:i]], token) for text, node in tree.items()
                 for i in range(max(0, len(text) - self.LONGEST), len(text)) for token in spelled.get(text[i:], ())]
        self.to, self.come, self.token = np.array(sorted(steps)).T
        self.into, self.first = np.unique(self.to, return_index=True)
        self.ends, self.size = np.array(ends), len(tree)


class Reader:
    """Which request fits a piece of sound best."""
    SKIP = .6, 1.5     # what it costs, for each 80 ms, to leave out sound that is not silence, before and after
    LOUD = .02         # it reads best at this level

    def __init__(self, threads: int = 2):
        self.net = model("reader.onnx", threads)
        self.tokens = [line.rsplit(" ", 1)[0]
                       for line in (MODELS/"reader-tokens.txt").read_text(encoding="utf-8").rstrip("\n").split("\n")]
        self.blank = len(self.tokens) - 1
        self.marks = [i for i, token in enumerate(self.tokens) if token in (",", ".", "!", "?")]
        self.spelled: dict[str, list[int]] = {}
        for i, token in enumerate(self.tokens[:-1]):
            letters = token.replace("▁", " ").lower()
            if re.fullmatch(r" ?[a-z]*", letters) and letters:
                self.spelled.setdefault(letters, []).append(i)
        self.window = np.zeros(512)
        self.window[56:456] = np.hanning(400)
        self.filters = self._filters()
        self.names = Sentences(self.NAMES, self.spelled)
        self.scenes: tuple[str, ...] = ()
        self.learn(("harbour",))

    @staticmethod
    def _filters() -> np.ndarray:
        """80 bands, as the recogniser learned with them."""
        step = np.log(6.4)/27
        edges = np.linspace(0, 15 + np.log(8)/step, 82)
        edges = np.where(edges < 15, edges*200/3, 1000*np.exp(step*(edges - 15)))
        at = np.linspace(0, RATE/2, 257)
        low, middle, high = edges[:-2, None], edges[1:-1, None], edges[2:, None]
        return np.maximum(0, np.minimum((at - low)/(middle - low), (high - at)/(high - middle)))*2/(high - low)

    def learn(self, scenes) -> None:
        """Get ready for the requests that make sense with these scenes."""
        if scenes and tuple(scenes) != self.scenes:
            self.scenes, known, taken = tuple(scenes), requests(scenes), {}
            for text in known:
                for way in ways(text):
                    taken.setdefault(way, text)
            self.requests = list(taken.values())  # what is passed on for each way to say it
            means = {text: meaning(text, scenes) for text in known}
            self.meanings = [means[text] for text in self.requests]
            self.sentences = Sentences(taken, self.spelled)

    def listen(self, sound: np.ndarray) -> np.ndarray:
        """How likely each piece of a word is, for every 80 ms, against the likeliest."""
        parts = sound[:len(sound)//STEP*STEP].reshape(-1, STEP)
        sound = sound*self.LOUD/(np.quantile(np.sqrt((parts**2).mean(1)), .8) + 1e-6)
        sound = np.append(sound[0], sound[1:] - .97*sound[:-1])
        pieces = np.lib.stride_tricks.sliding_window_view(np.pad(sound, 256), 512)[::160]
        bands = np.log((np.abs(np.fft.rfft(pieces*self.window))**2) @ self.filters.T + 2**-24)
        bands = ((bands - bands.mean(0))/(bands.std(0, ddof=1) + 1e-5)).T.astype(np.float32)
        likely = self.net.run(None, {"audio_signal": bands[None], "length": np.array([bands.shape[1]], np.int64)})[0][0]
        return likely - likely.max(1, keepdims=True)

    def written(self, likely: np.ndarray) -> str:
        """What it would write down, given a free hand."""
        best = likely.argmax(1)
        kept = [t for t, last in zip(best, np.append(-1, best[:-1])) if t not in (last, self.blank)]
        return "".join(self.tokens[t] for t in kept).replace("▁", " ").strip()

    def fit(self, likely: np.ndarray, sentences: Sentences, begin: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """How well each sentence fits: 0 is perfect. It may end early, at a price, and begin late.

        begin is what it costs to begin at each step; without it, the price of leaving out what was before.
        Also returned: for each step, the best fit of any sentence that is over by then."""
        nothing = np.full(sentences.size, -1e9, np.float32)
        silence = np.maximum(likely[:, self.blank], likely[:, self.marks].max(1))
        before, skipped = (np.append(0, np.cumsum(np.maximum(silence, -price))) for price in self.SKIP)
        begin = before if begin is None else begin
        still, moved, best = nothing.copy(), nothing.copy(), nothing[sentences.ends]
        held, over = np.full(len(sentences.to), -1e9, np.float32), np.full(len(likely) + 1, -1e9)
        for index, row in enumerate(likely.astype(np.float32)):
            still[0] = max(still[0], begin[index])
            here = np.maximum(still, moved)
            held = np.maximum(held, here[sentences.come]) + row[sentences.token]
            still = here + silence[index]
            moved = nothing.copy()
            moved[sentences.into] = np.maximum.reduceat(held, sentences.first)
            ended = np.maximum(still, moved)[sentences.ends]
            over[index + 1] = ended.max()
            best = np.maximum(best, ended + skipped[-1] - skipped[index + 1])
        return best, over

    NAMES = ("hello jarvis", "helo jarvis", "hallo jarvis", "halo jarvis", "hello jervis", "hello jarves",
             "hello charvis", "hello javis", "hello jarvs")  # as it hears them through an echo, or an accent
    CALLED = -31.      # real calls fit better than this, and other words worse

    def called(self, sound: np.ndarray) -> float:
        """How well "Hello Jarvis" fits these two seconds."""
        return float(self.fit(self.listen(sound), self.names)[0].max())

    WORST = -16.       # a request that fits worse than this was not one
    CLEAR = 3.5        # by how much it must fit better than one that means something else

    def read(self, sound: np.ndarray) -> tuple[str, str]:
        """The request after the call in a piece of sound, or "" if none fits, and what it would write down."""
        likely = self.listen(sound)
        written = self.written(likely)
        paint = control.PAINT.match(re.sub(r"^.{0,24}?\b[a-z]*r[a-z]{0,2}[sz]\b\W*", "", written, flags=re.I))
        if paint:
            return paint.group().strip(), written
        fits, after = self.fit(likely, self.names)
        fits = self.fit(likely, self.sentences, after)[0] - max(self.CALLED, after.max())
        best = int(fits.argmax())
        other = max((fit for fit, means in zip(fits, self.meanings) if means != self.meanings[best]), default=-1e9)
        if fits[best] < self.WORST or fits[best] - other < self.CLEAR:
            return "", f"{written} ({self.requests[best]} {fits[best]:.1f}, {fits[best] - other:.1f} clear)"
        return self.requests[best], written


# Listening ----------------------------------------------------------------------

class Steady:
    """Takes the noise that never changes out of the sound: a fan, a power supply, the hum of a webcam.

    A voice from across the room, or through a door, is often weaker than that. What sounds the same in half of
    the last ten seconds is noise. It never takes all of a tone away, since the holes would sound like speech.
    """
    WINDOW, HOP = 512, 128
    MEMORY = 10.       # seconds
    LEAST = .3         # what stays of a tone that is only noise
    BELOW = 150.       # no voice needs what lies under this
    GAIN = 4.          # far voices are faint
    HEARD = 1.8        # a sound is something else than the noise if it is this much stronger, 2.5 dB,
    SPEECH = slice(8, 100)  # between these tones, 250 to 3100 Hz

    def __init__(self):
        self.window = np.sqrt(np.hanning(self.WINDOW + 1)[:-1]).astype(np.float32)
        self.gain = np.full(self.WINDOW//2 + 1, self.GAIN/2, np.float32)  # the windows add up to 2
        self.gain[:int(np.ceil(self.BELOW*self.WINDOW/RATE))] = 0
        self.past: deque = deque(maxlen=round(self.MEMORY*RATE/STEP))
        self.before = np.zeros(self.WINDOW - self.HOP, np.float32)
        self.loud = np.zeros((4, len(self.gain)), np.float32)
        self.rest = np.zeros(self.WINDOW - self.HOP, np.float32)
        self.noise, self.steps, self.quiet = self.loud[0], 0, False  # quiet: the last piece was only noise

    def out_of(self, sound: np.ndarray) -> np.ndarray:
        sound = np.concatenate([self.before, sound])
        self.before = sound[self.HOP - self.WINDOW:]
        waves = np.fft.rfft(np.lib.stride_tricks.sliding_window_view(sound, self.WINDOW)[::self.HOP]*self.window)
        loud = np.concatenate([self.loud, np.abs(waves)**2])
        self.loud = loud[-4:]
        self.past.append(loud[4:].mean(0))
        if self.steps % 6 == 0 or self.steps < 25:  # twice a second is enough, but not at the start
            self.noise = np.median(self.past, axis=0)
        self.steps += 1
        smooth = np.lib.stride_tricks.sliding_window_view(loud, 5, axis=0).mean(-1)
        voice = np.maximum(1 - self.noise/(smooth + 1e-12), self.LEAST**2)**.5
        self.quiet = (len(self.past) == self.past.maxlen  # it knows the noise by now
                      and bool(self.past[-1][self.SPEECH].sum() < self.HEARD*self.noise[self.SPEECH].sum()))
        clean = np.zeros(len(sound), np.float32)
        clean[:len(self.rest)] = self.rest
        for i, wave in enumerate(np.fft.irfft(waves*voice*self.gain)*self.window):
            clean[i*self.HOP:i*self.HOP + self.WINDOW] += wave
        self.rest = clean[self.HOP - self.WINDOW:].copy()
        return np.clip(clean[:self.HOP - self.WINDOW], -1, 1)


class Ears:
    """Follows the sound, 80 ms at a time: waits for the call, then for the end of the request."""
    PATIENCE = 5.      # seconds for the request to begin
    PAUSE = .7         # this much silence ends it
    ENOUGH = .6        # seconds of speech that may be a request; less is the end of the call, or a false start
    LOOKS = 2.4, 3.6, 5.  # in a room in which it is never quiet, see after this long whether a request is in already
    LONGEST = 7.       # and after this long it is over
    BEFORE, AFTER = 21, 2  # steps of sound around the moment of the call that the reader looks at
    AWAKE = 25         # steps without a sound before the call's net sleeps; it looks back this far too

    def __init__(self, reader: Reader, called=lambda fit: None, asked=lambda text, written: None,
                 nothing=lambda: None):
        self.steady, self.call, self.pauses, self.reader = Steady(), Call(), Pauses(), reader
        self.called, self.asked, self.nothing = called, asked, nothing
        self.forget()

    def forget(self) -> None:
        self.recent = deque(maxlen=self.BEFORE + 8)
        self.silence = 0  # steps without a sound
        self.missed: deque = deque()  # what the call's net has slept through
        self.scores: list[float] = []  # since the net thought it heard the call
        self.request: list[np.ndarray] | None = None
        self.deaf = 0  # steps for which one call is not taken for two
        self.call.forget()

    def hear(self, sound: np.ndarray) -> None:
        sound = self.steady.out_of(sound)
        self.silence = self.silence + 1 if self.steady.quiet else 0
        self.missed.append(sound)
        if self.silence > self.AWAKE and self.request is None and not self.scores:
            if len(self.missed) > self.AWAKE:
                self.recent.append(self.missed.popleft())
            return
        while self.missed:
            self.listen(self.missed.popleft())

    def listen(self, sound: np.ndarray) -> None:
        """One step for the net that knows the call, or for the request after it."""
        score = self.call.hear(sound)
        self.recent.append(sound)
        self.deaf = max(0, self.deaf - 1)
        if self.scores or (score > Call.LIMIT and not self.deaf):
            self.scores.append(score)
            best = int(np.argmax(self.scores))
            if len(self.scores) - best > self.AFTER or len(self.scores) == 7:  # the best moment is over
                since, self.scores = len(self.scores) - best, []
                heard = list(self.recent)
                fit = self.reader.called(np.concatenate(heard[-self.BEFORE - since:]))
                self.deaf = round((.4 if fit < Reader.CALLED else 1.7)*RATE/STEP)  # "giraffes" can sound like it
                if fit >= Reader.CALLED:
                    self.spoken = self.silent = self.waited = 0.
                    self.looks, self.fresh = 0, True
                    self.request = heard[-self.BEFORE - since:-since]  # the call itself helps to read the request
                    self.pauses.forget()
                    self.called(fit)
                    for piece in heard[-since:]:
                        self.follow(piece)
                    return
        if self.request is not None:
            self.follow(sound)

    def follow(self, sound: np.ndarray) -> None:
        """One more step of a request."""
        self.request.append(sound)
        self.waited += STEP/RATE
        for sure in self.pauses.hear(sound):
            if sure > .5:
                self.spoken, self.silent, self.fresh = self.spoken + Pauses.PIECE/RATE, 0., True
            else:
                self.silent += Pauses.PIECE/RATE
        pause = self.silent >= self.PAUSE
        over = self.waited >= (self.PATIENCE if pause else self.LONGEST)
        look = self.looks < len(self.LOOKS) and self.waited >= self.LOOKS[self.looks]
        if look:
            self.looks += 1
        if not (over or self.fresh and (pause or look and self.spoken >= .2)):
            return
        self.fresh = False
        text, written = self.reader.read(np.concatenate(self.request))
        if text or over or (pause and self.spoken >= self.ENOUGH):
            self.request = None
            if text or self.spoken >= .2:
                self.asked(text, written)
            else:
                self.nothing()


# The microphone and the frame -------------------------------------------------------

def microphones(cards: Path = Path("/proc/asound")) -> list[str]:
    """The sound cards that can listen, those on USB first."""
    found = []
    for card in sorted(cards.glob("card[0-9]*")):
        if any(card.glob("pcm*c")):
            found.append((not (card/"usbid").exists(), (card/"id").read_text().strip()))
    return [name for _, name in sorted(found)]


def sound(wait: float = 3.):
    """The sound of the microphone in steps of 80 ms; None while there is no microphone. Never ends."""
    while True:
        cards = microphones()
        if not cards:
            yield None
            time.sleep(wait)
            continue
        subprocess.run(["amixer", "-q", "-c", cards[0], "sset", "Mic", "90%", "cap"], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)  # some have no such control, and set their own level
        recorder = subprocess.Popen(["arecord", "-q", "-D", f"plughw:CARD={cards[0]}", "-t", "raw", "-f", "S16_LE",
                                     "-r", str(RATE), "-c", "1"], stdout=subprocess.PIPE)
        heard: queue.Queue = queue.Queue(maxsize=200)  # while a request is read, the sound waits here

        def pump(recorder=recorder, heard=heard):
            while len(piece := recorder.stdout.read(STEP*2)) == STEP*2:
                if heard.full():
                    heard.get_nowait()
                heard.put(piece)
            heard.put(None)
        threading.Thread(target=pump, daemon=True).start()
        print(f"listening with {cards[0]}", flush=True)
        try:
            while (piece := heard.get()) is not None:
                yield np.frombuffer(piece, np.int16).astype(np.float32)/32768
        finally:
            recorder.kill()
            recorder.wait()
        yield None
        time.sleep(wait)


def ask_frame(path: str, body: dict | None = None):
    """Talk to the frame on this computer; None if it does not answer."""
    data = None if body is None else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(FRAME + path, data, {"Content-Type": "application/json"}), timeout=10) as reply:
            return json.load(reply)
    except (OSError, ValueError):
        return None


def tell(text: str, seconds: float) -> None:
    ask_frame("/tell", {"text": text, "seconds": seconds})


def scenes_now() -> tuple[str, ...]:
    state = ask_frame("/state")
    return tuple(state["scenes"]) if state else ()


def serve() -> None:
    reader = Reader()

    def called(fit):
        print(f"{time.strftime('%H:%M:%S')} called ({fit:.0f})", flush=True)
        tell("I'm listening …", Ears.PATIENCE + 1)
        reader.learn(scenes_now())

    def asked(text, _written):  # what was said is not written to the log, only what it was taken for
        print(f"{time.strftime('%H:%M:%S')} asked: {text or 'nothing that fits'}", flush=True)
        if not text:
            return tell('Sorry, I did not get that. Say "Hello Jarvis, show the harbour".', 6)
        reply = (ask_frame("/say", {"text": text}) or {}).get("reply", "The frame does not answer.")
        tell(reply, 3 + len(reply)/20)
    reader.learn(scenes_now())  # takes some seconds, so before the first call
    ears = Ears(reader, called, asked, lambda: tell("", 0))
    told = False
    for piece in sound():
        if piece is None:
            if not told:
                print("no microphone; waiting for one", flush=True)
            told = True
            ears.forget()
            continue
        told = False
        ears.hear(piece)


def test(distances: list[float], calls: int, rooms: list[str], keep: Path | None) -> None:
    """Have the user call from each distance, with the instructions on the frame, and count."""
    results = []
    reader = Reader()
    reader.learn(scenes_now() or ("harbour", "giraffes"))
    steps = (piece for piece in sound() if piece is not None)
    for room in rooms:
        counts = []
        for distance in distances:
            got: list[float] = []
            read: list[str] = []
            kept: list[np.ndarray] = []
            ears = Ears(reader, got.append, lambda text, written: read.append(text or f"? {written}"),
                        lambda: read.append("nothing said after the call"))
            place = f"{room}, {distance:g} m" if room else f"{distance:g} m"
            tell(f"{place}: stand there please. The first call is in 10 seconds.", 10)
            print(place, flush=True)
            for _ in range(round(10*RATE/STEP)):
                next(steps)
            heard = 0
            for call in range(1, calls + 1):
                before, asked, loud = len(got), len(read), 0.
                tell(f'{place}, {call} of {calls}: say once "Hello Jarvis, show giraffes"', 6)
                for step in range(round(12*RATE/STEP)):
                    if step == round(6*RATE/STEP):
                        tell(f"{place}, {call} of {calls}: thank you. Now quiet please …", 6)
                    piece = next(steps)
                    ears.hear(piece)
                    if keep:
                        kept.append(piece)
                    loud = max(loud, float(np.sqrt(np.mean(piece**2))))
                heard += len(got) > before
                print(f"  {call}: {'heard' if len(got) > before else 'MISSED'}, loudness {20*np.log10(loud + 1e-6):.0f} dB, "
                      f"request: {' | '.join(read[asked:]) or '-'}", flush=True)
            if keep:
                keep.mkdir(mode=0o700, parents=True, exist_ok=True)
                np.save(keep/f"{time.strftime('%d-%H%M%S')} {place}.npy", np.concatenate(kept))
            counts.append(f"{distance:g} m {heard} of {calls}")
        results.append(f"{room}: {', '.join(counts)}" if room else ", ".join(counts))
        print(results[-1], flush=True)
    tell(" · ".join(results), 45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Listen for "Hello Jarvis" and pass requests on to the frame.')
    parser.add_argument("--test", type=float, nargs="+", metavar="METRES", help="count the calls heard from these distances")
    parser.add_argument("--calls", type=int, default=5, help="calls from each distance in a test (default: 5)")
    parser.add_argument("--rooms", nargs="+", default=[""], metavar="STATE",
                        help='do the test once for each state of the room, such as "wardrobe closed" "wardrobe open"')
    parser.add_argument("--keep", type=Path, metavar="FOLDER", help="keep the sound of the test there, to tune the listening to a voice")
    parser.add_argument("--fetch", action="store_true", help="get the models, then stop")
    parser.add_argument("--frame", default=FRAME, help=f"where the frame listens (default: {FRAME})")
    arguments = parser.parse_args()
    FRAME = arguments.frame
    try:
        fetch() if arguments.fetch else test(arguments.test, arguments.calls, arguments.rooms, arguments.keep) if arguments.test else serve()
    except KeyboardInterrupt:
        sys.exit(130)
