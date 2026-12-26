# Pixel Frame

Living landscapes for a Raspberry Pi picture frame: 22 scenes play as seamless
1920×1080 loops, filmed, rendered or painted, lit for the time of day and the weather
outside. They are drawn straight to the Linux console, without a desktop or a
browser. Type on its keyboard, or talk to it from a phone, to change the picture.

![Woodland in late-afternoon light](pictures/previews/woodland.gif)

## Start it at boot

Run this once:

```bash
sudo ./install-service.sh
```

This installs `pixel-frame.service`, which shows the frame on the display's
first console (tty1) at every boot and restarts it if it crashes. It runs as
your account, not as root.

The service owns only tty1. SSH sessions are not involved: they get a normal
shell, with no login hook and no flag to remember. On a keyboard attached to
the display (or through a KVM), press Ctrl+Alt+F2 for a login prompt and
Ctrl+Alt+F1 to return to the frame. While another console is shown, the frame
pauses instead of drawing over it.

Control it without sudo, from anywhere:

```bash
pixel-frame status     # running? which scene?
pixel-frame logs       # recent scene changes and errors
pixel-frame stop       # tty1 gets its login prompt back
pixel-frame start
pixel-frame restart    # after editing the code
pixel-frame run --start-scene pond   # foreground run, Ctrl-C to quit
```

Only one copy can draw at a time. A second copy, for example `pixel-frame run`
while the service is running, exits with a message instead of fighting over
the screen.

To change options for the service, put them in `/etc/default/pixel-frame` and
restart:

```bash
PIXEL_FRAME_ARGS="--night 22:00-06:30 --seconds-per-scene 600"
```

## Ask it for something

Type on the frame's own keyboard, for example through a KVM. The words show on
the picture; Enter sends them and Escape clears them. English and Polish both
work:

| Say | What happens |
| --- | --- |
| `show the harbour`, `pokaż wodospad` | That scene comes on for a full slot |
| `next`, `następny` | The next scene |
| `stay on this one`, `zostań` | It stays until you ask for something else |
| `make it snow`, `pada deszcz` | Weather: clear, cloudy, fog, drizzle, rain, snow or storm |
| `sunset`, `w nocy` | Light: sunrise, day, sunset or night |
| `harbour at night in the rain` | Several things at once |
| `paint a foggy fjord with a red cabin` | A new picture, in 3 to 10 minutes |
| `back to normal`, `wróć do normy` | The playlist, the clock and the real weather again |

Anything else, such as `something calm with water`, goes to Claude if the
`claude` command is installed and signed in, and takes a few seconds. Painting
needs the `codex` command. Both send only the request, the scene names and what
is on the frame. Everything else in the table works without a network.

Painting needs `codex`, signed in, and bubblewrap (`sudo apt install bubblewrap`).
Codex runs in a box that shows it the request and an empty folder, but none of
your files. If it cannot paint, for example because its usage limit is reached,
the frame and the page say why.

### From a phone

The frame can serve a page with the same requests, buttons, a live view and a
microphone. It listens on the Pi only, and [Tailscale](https://tailscale.com)
brings it to your own devices over HTTPS, which browsers ask for before they
allow the microphone. Everybody on your tailnet can use it; nobody else can.

```bash
# in /etc/default/pixel-frame, then: pixel-frame restart
PIXEL_FRAME_ARGS="--remote 8377"

sudo tailscale serve --bg --https=8443 http://127.0.0.1:8377   # once
```

Open `https://<the Pi's name>.<your tailnet>.ts.net:8443`. The microphone button
uses the browser's own speech recognition, which in most browsers sends the
sound to the browser's maker. The microphone on the phone's keyboard works too.
To take the page away again: `sudo tailscale serve --https=8443 off`.

### By voice, across the room

With a USB microphone or a webcam in the Pi, say "Hello Jarvis, show giraffes".
The frame answers in words on the picture. You can also pause after "Hello
Jarvis" and speak once it says that it is listening. It knows the scenes, day and
night, the weather, "next", "stay", "back to normal" and "paint ...", in English.

```bash
# --remote 8377 must be in /etc/default/pixel-frame, as for the phone page
sudo ./install-ears.sh                                # once; gets about 110 MB of models
sudo systemctl stop pixel-frame-ears                  # then, to try the distances:
.venv-ears/bin/python ears.py --test 1 2 3 5          # five calls from each, in metres
.venv-ears/bin/python ears.py --test 1 3 --rooms "wardrobe closed" "wardrobe open"  # for each state of the room
sudo systemctl start pixel-frame-ears
journalctl -fu pixel-frame-ears                       # what it was called for
```

All listening is done on the Pi. The service may write no file and reach no
network, so what it hears is neither kept nor sent. (Only `--test` can keep the sound, in a
folder that you name with `--keep`.) Only a request to paint
leaves the Pi, as words, because Codex paints it. If a request is not clear, the
frame says so and does nothing. Without a microphone the service waits for one.

Put the microphone where nothing is in the way of a voice. A noise that never
changes, such as a fan, is taken out of the sound, but through the closed door of
a wardrobe the frame notices only some of the calls and understands no requests.

If `lsusb` does not list a webcam that is plugged in, unplug it and plug it in again.

The net that knows the call, `call.npz`, is not in this repository: it learned
from [sounds](https://huggingface.co/datasets/davidscripka/openwakeword_features)
that may not be used commercially. It lives with the other models in
`~/.cache/pixel-frame/ears/models/`.

## What you see

**Filmed, rendered or painted.** A video in `pictures/videos/` is shown instead
of the painting with the same name. Delete the video and the painting comes
back. The videos are not in this repository: see [Filmed scenes](#filmed-scenes)
and [Rendered scenes](#rendered-scenes) for how to make them.

**Day and night.** Night is from 23:00 to 07:00; the rest of the day a scene is
shown as painted. At 23:00 the picture turns golden and night falls over 15
minutes, and from 06:45 it brightens back to day by 07:00. The display stays on
all night. Change the hours with `--night 22:30-06:00`. `--day-seconds 120`
runs a fast two-minute day instead, for demos.

**Night.** After dark the painting is relit as moonlight. The sky goes deep
blue and stars come out and twinkle, clouds and snow turn silver, and colours
fade. A sun in the painting fades to a soft glow. The Christmas scene is
painted at night already and keeps its own light.

**Lights at night.** Cabin windows, lanterns, the village, the tree lights and
lava keep glowing warm after dark.

**The real moon and weather.** Tell the frame where it is, and the night and
the weather follow the sky outside:

```bash
PIXEL_FRAME_ARGS="--location 52.23,21.01"   # latitude,longitude, in /etc/default/pixel-frame
```

- The moon rises in tonight's phase, from a thin crescent with faint
  earthshine to full, lit on the side facing the sun. It stands as high as the
  real moon and moves across the sky through the night: every painting is taken
  to face south, so it rises on the left and sets on the right. If a cloud,
  peak or tree in the painting stands in the way, it shows in the nearest clear
  sky. Scenes with little clear sky show no moon.
- A moonless night is darker, with brighter stars. A full moon lights the
  night more and washes out the faintest stars.
- Rain and snow fall over the picture, slanting with the wind. Grey cloud
  flattens the daylight and hides the moon and stars, fog veils the picture
  (lamps glow through it), and a thunderstorm brings lightning. Weather comes
  on and clears over a minute or two.
- Winter, Christmas, Tornado, Tsunami and Reef keep the weather they are
  painted with.

The weather comes from [Open-Meteo](https://open-meteo.com), which is free and
needs no account. The frame asks for the current weather every 15 minutes and
sends nothing but the location, rounded to about a kilometre. Without a
network it keeps the last report for three hours, then shows clear sky.
`pixel-frame logs` shows each change, such as `21:30 weather: rain 65%, cloud 100%`.
To see an effect now, run it in the foreground with
`--weather rain` (or `clear`, `cloudy`, `fog`, `drizzle`, `snow`, `storm`).

**Seasons.** Each scene shows for 12 minutes, then crossfades to the next.
Seasonal scenes join the playlist in their months; the rest play all year.

| Scene | Months | Motion |
| --- | --- | --- |
| Woodland | all year | River glints, swaying plants, the fox and rabbit |
| Meadow | all year | Butterflies, flowers, the windmill turning |
| Pond | all year | Ducks gliding, surface glints, reeds |
| Autumn | Sep–Nov | Drifting maple leaves, the fox |
| Winter | Dec–Feb | Falling snow, the lit cabin, the snowman and fox |
| Christmas | Dec | Snow, twinkling tree lights, the nativity |
| Tornado | all year | The funnel, the airborne car and cow |
| Tsunami | all year | Foam, the bobbing boat, the helicopter |
| Balloons | all year | Balloons drifting over flowers |
| Sakura | Mar–May | Falling petals, the stream under the bridge |

Scene slots follow the clock, so after a restart the frame shows the scene that
was due rather than starting over. `--start-scene NAME` shows one scene first,
whatever the season, and then rejoins the playlist. `--seconds-per-scene 20`
gives a quick tour.

## Your own scenes

Put stills, animations or videos in `pictures/`: PNG, JPG, animated GIF, WebP,
MP4 or MOV. Each file joins the playlist all year under its file name, with the same day and
night lighting. Pictures are scaled to fill the screen. Small pixel art keeps
its hard edges.

There is no need to restart the frame: it looks in `pictures/` every five
seconds. A new picture fades in about fifteen seconds after it finishes copying
and stays for a full slot, and then the playlist carries on. If you asked the
frame to stay on a scene, new pictures wait for the playlist. A replaced picture
or glow mask comes on the same way, and a deleted picture leaves the playlist.
From another computer:

```bash
scp lighthouse.png pi@raspberrypi.local:pixel-frame/pictures/
```

Stars come out by themselves over clear blue sky. A film without any, taken
under water for example, says `"sky": false` in `pictures/videos/clips.json`.
To make windows or lamps
glow at night, add a mask with the same name and a `-glow.png` suffix, white
where the light is: `pictures/harbour.png` and `pictures/harbour-glow.png`. Trace
each light closely: the mask is on or off per pixel, and at night a lit wall
beside a window shows.

Videos need ffmpeg (`sudo apt install ffmpeg`). The first 300 pictures of one
play as a loop, at up to 30 a second.

## Filmed scenes

`pictures/videos/clips.json` lists the footage for each scene: its title, author,
licence and page, and the stretch to use. Not every licence allows passing the clips
on, so the files stay out of the repository. To make the loops,
download each clip from its page as `~/.cache/pixel-frame/footage/<scene>.mp4`, then:

```bash
.venv-animation/bin/python build_video_loops.py            # all of them
.venv-animation/bin/python build_video_loops.py waterfall  # or some
```

`build_video_loops.py` scales 4K footage down to the screen, finds the stretch
whose end looks most like its start, and melts the one into the other. Where a
plain crossfade would blur water and leaves, it keeps their texture. Moving
sunlight cannot melt: such a clip plays forwards and then backwards. A fade
would also show fish and other animals half there, so it can change from the
end to the start place by place instead, going round whatever moves, or morph
the one pose into the other. It can hold a drifting camera still, stretch a
short clip, take sensor dust off the sky, and calm the water of a time-lapse
with a long exposure. The options are described at the top of the file. The
running frame picks up each finished loop by itself.

## Rendered scenes

Some scenes are too wild for a camera on a tripod. Those are built in
[three.js](https://threejs.org) and rendered once into a loop, so the frame
only plays a video and needs no browser:

```bash
python3 render_scene.py balloons --still 0 --size 960x540   # one picture, in seconds
python3 render_scene.py balloons                            # the loop, in about two hours on a Pi 4
```

Each page in `scenes3d/` is one scene. `kit.js` has what they share: ground,
water that mirrors the world, waves, stones, trees, grass, haze and clouds.
`stage.js` gathers several pictures into each frame, for motion blur and smooth
edges. `light.js` lights them all in the same way:

- The sun is a directional light. Shadow maps give sharp shadows close by.
- A distance field gives the soft ones: far shadows, those of lamps, and the
  darkening where things meet the ground.
- Clouds shade the land as they drift over it.
- Ground close to the camera is moved by its own relief; further on, the view
  walks into the relief (parallax occlusion).
- Leaves, grass, snow, cloth and wave crests let light through.

Time runs from 0 to 1 and starts over, and everything that moves is back where
it began, so the loops have no seam and need no crossfade.

Rendering needs ffmpeg, a headless Chromium and three.js, and uses the Pi's
graphics chip:

```bash
npx playwright install chromium-headless-shell
mkdir -p ~/.cache/pixel-frame/three && cd ~/.cache/pixel-frame/three
npm pack three && tar xf three-*.tgz && rm three-*.tgz
cd -
sudo apt install libegl1 libgles2   # if the system has no desktop
```

## Share a scene

GIFs play everywhere, so the frame exports them, lit for any time of day:

```bash
python3 pixel_frame.py --scene christmas --at 21:00 --export-gif christmas.gif
python3 pixel_frame.py --scene pond --at 07:30 --export pond.png
```

GIFs are 640 pixels wide by default (`--gif-width`). Every frame shares one
palette and only stores the pixels that changed, which keeps a 24-second loop
small enough to send in a chat. `pictures/previews/woodland.gif` above is made
this way.

## How the painted loops are made

Each scene starts as one painted keyframe. `upscale_keyframes.py` enlarges the
836×470 painting to 1920×1080 with Real-ESRGAN, so the loops are sharp rather
than stretched. `build_animated_asset.py` then animates the keyframe:
`scene_motion.py` marks water, foliage, smoke and weather regions for periodic
motion with a fixed camera, and lifts ducks, balloons, butterflies, the boat
and the helicopter onto their own moving layers. The windmill sails and the
rotor turn independently. Motion keeps a six-second beat; a gust that rises and
falls once per loop, and particles that take a new path on every fall, keep
the 24 seconds from repeating.

The build needs OpenCV and PyTorch, the player needs neither:

```bash
python3 -m venv --system-site-packages .venv-animation
.venv-animation/bin/pip install opencv-python-headless
.venv-animation/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
mkdir -p ~/.cache/pixel-frame/models && cd ~/.cache/pixel-frame/models
curl -LO https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
cd -
.venv-animation/bin/python upscale_keyframes.py woodland   # 15–30 minutes on a Pi 4
.venv-animation/bin/python build_animated_asset.py woodland
python3 audit_animations.py
```

`audit_animations.py` checks frame counts, timing, visible motion and the
last-to-first transition, and refreshes the posters for
`pictures/previews/animations.html`, a browser gallery of the loops.

## Under the hood

The player decodes a scene in the background and keeps its frames in memory, in
the display's RGB565 format: up to 1.2 GB for a filmed loop. The next scene is
decoded in the last 90 seconds before its turn, so two are in memory only then.
When that would leave less than a tenth of the computer's memory free, the next
scene comes on as a still, and is decoded once the last one has been let go.
In clear daylight a frame is copied to the screen as it is. In other light each
pixel takes one table lookup, about 10 ms a frame on a Pi 4, so video keeps its
24 to 30 frames a second in the rain at night. The tables come in fours, one per
cell of a 2×2 dither, because 16-bit colour has too few dark levels for a night
sky and would band.

The per-pixel work is in `fastpixels.c`, which the player compiles on its first
run if there is a C compiler. Without one it uses NumPy, which looks the same
and is fast enough for the paintings but not for video. The player needs an
RGB565 (16-bit) Linux framebuffer and reads its resolution, offsets and stride.

`control.py` turns requests into actions and serves `remote.html`, the phone page.
`ears.py` listens for spoken ones.

```bash
python3 -m unittest -v test_rendering test_video test_control test_sky test_ears  # player
.venv-animation/bin/python -m unittest test_animation_encoder test_video_loops  # build
```

`python3 pixel_frame.py --tty` shows an ASCII woodland in a text terminal
instead: Q or Esc quits, Space pauses and N skips ahead a quarter of a day.
