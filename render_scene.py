#!/usr/bin/env python3
"""Render a scene from scenes3d/ with three.js into a loop the frame can play.

The page runs in a headless Chromium on the graphics chip and hands every finished frame back
here. Nothing of this is needed to show the loop: the frame plays the video."""
import argparse
import fcntl
import http.server
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = Path.home()/".cache/pixel-frame/three"  # package/ of `npm pack three`, and libs/ if the system has no EGL
FPS = 24


class Studio(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, take):
        super().__init__(("127.0.0.1", 0), Handler)
        self.take, self.done, self.error = take, threading.Event(), ""


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?")[0]
        root, name = next(((CACHE/folder, path[len(start):]) for start, folder in (("/three/", "package"), ("/noise/", "noise"))
                           if path.startswith(start)), (HERE/"scenes3d", path[1:]))
        file = (root/name).resolve()
        if not file.is_relative_to(root.resolve()) or not file.is_file():
            return self.answer(404)
        kind = {".html": "text/html", ".js": "text/javascript"}.get(file.suffix, "application/octet-stream")
        self.answer(200, file.read_bytes(), kind)

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        try:
            if self.path.startswith("/frame/"):
                self.server.take(int(self.path[7:]), body)
            elif self.path.startswith("/noise/"):
                (CACHE/"noise").mkdir(exist_ok=True)
                (CACHE/"noise"/str(int(self.path[7:]))).write_bytes(body)
            elif self.path == "/error":
                self.server.error = body.decode()
        except OSError as error:
            self.server.error = str(error)
        self.answer(200)
        if self.server.error or self.path == "/done":
            self.server.done.set()

    def answer(self, status, body=b"", kind="text/plain"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


def browser() -> tuple[list[str], dict]:
    found = sorted((Path.home()/".cache/ms-playwright").glob("chromium_headless_shell-*/*/chrome-headless-shell"))
    if not found:
        sys.exit("needs a headless Chromium: npx playwright install chromium-headless-shell")
    environment = dict(os.environ)
    libs = CACHE/"libs/usr"
    if libs.is_dir():
        environment["LD_LIBRARY_PATH"] = str(libs/"lib/aarch64-linux-gnu")
        environment["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(libs/"share/glvnd/egl_vendor.d/50_mesa.json")
    return [str(found[-1]), "--no-sandbox", "--headless", "--ignore-gpu-blocklist", "--enable-gpu", "--use-angle=gl-egl",
            "--disable-gpu-watchdog", "--mute-audio"], environment


def render(scene: str, take, width: int, height: int, frames: int, samples: int, only: list[int], patience: float) -> None:
    """Hands each frame in only to take(index, pixels). Raises RuntimeError if the browser or the chip gives up."""
    studio = Studio(take)
    threading.Thread(target=studio.serve_forever, daemon=True).start()
    address = (f"http://127.0.0.1:{studio.server_port}/{scene}.html?width={width}&height={height}"
               f"&frames={frames}&samples={samples}&only={','.join(map(str, only))}")
    words, environment = browser()
    # There is one graphics chip, so one draws at a time. Between two frames others get their turn.
    turn = open(CACHE/"lock", "w")
    try:
        fcntl.flock(turn, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("waiting for another render", flush=True)
        fcntl.flock(turn, fcntl.LOCK_EX)
        print("drawing", flush=True)

    def share(index, body):
        fcntl.flock(turn, fcntl.LOCK_UN)
        take(index, body)
        left.remove(index)
        time.sleep(.05)
        if left:
            fcntl.flock(turn, fcntl.LOCK_EX)
    left = set(only)
    studio.take = share
    with tempfile.TemporaryDirectory() as profile, tempfile.TemporaryFile() as log:
        process = subprocess.Popen(words + [f"--user-data-dir={profile}", "--remote-debugging-port=0", address],
                                   env=environment, stdout=log, stderr=log)
        try:
            until = time.monotonic() + patience
            while not studio.done.wait(1):
                if process.poll() is not None or time.monotonic() > until:
                    log.seek(0)
                    raise RuntimeError(f"the browser gave up or took too long\n{log.read().decode(errors='replace')[-1500:]}")
        finally:
            process.terminate()
            process.wait(20)
            studio.shutdown()
            turn.close()
        if studio.error:
            log.seek(0)
            raise RuntimeError(f"{studio.error}\n{log.read().decode(errors='replace')[-3000:]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", choices=sorted(page.stem for page in (HERE/"scenes3d").glob("*.html")))
    parser.add_argument("--size", default="1920x1080")
    parser.add_argument("--frames", type=int, default=288, help=f"length of the loop at {FPS} frames a second")
    parser.add_argument("--samples", type=int, default=6, help="pictures gathered into one frame")
    parser.add_argument("--still", metavar="FRAMES", help="only these frames, as PNGs next to the output: 0 or 0,96")
    parser.add_argument("--output", type=Path, help="default: pictures/videos/<scene>.mp4")
    options = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so that the browser is closed as well
    width, height = (int(part) for part in options.size.split("x"))
    output = options.output or HERE/f"pictures/videos/{options.scene}.mp4"
    started = time.monotonic()
    if options.still:
        from PIL import Image

        def keep(index, body):
            Image.frombytes("RGBA", (width, height), body).transpose(Image.Transpose.FLIP_TOP_BOTTOM).convert("RGB").save(
                output.with_name(f"{output.stem}-{index}.png"))
            print(f"frame {index} after {time.monotonic() - started:.1f} s", flush=True)
        return render(options.scene, keep, width, height, options.frames, options.samples, [int(one) for one in options.still.split(",")], 600)

    part = output.with_name(f".{output.stem}.part.mp4")
    encoder = subprocess.Popen(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{width}x{height}", "-r", str(FPS),
         "-i", "-", "-vf", "vflip,scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "15", "-g", "300", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
         "-movflags", "+faststart", str(part)], stdin=subprocess.PIPE)

    finished = failures = 0

    def add(index, body):
        nonlocal finished, failures
        encoder.stdin.write(body)
        finished, failures = index + 1, 0
        if index % 24 == 23:
            print(f"{index + 1}/{options.frames} after {(time.monotonic() - started)/60:.1f} min", flush=True)
    try:
        while finished < options.frames:
            try:
                render(options.scene, add, width, height, options.frames, options.samples, list(range(finished, options.frames)), 12*3600)
            except RuntimeError as error:  # another program can take the graphics chip down, and this one with it
                failures += 1
                if failures == 3:
                    raise
                print(f"goes on from frame {finished}: {str(error).splitlines()[0]}", flush=True)
        encoder.stdin.close()
        if encoder.wait():
            sys.exit("ffmpeg failed")
        part.replace(output)
    finally:
        encoder.kill()
        part.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as error:
        sys.exit(str(error))
