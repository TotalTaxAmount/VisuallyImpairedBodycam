# SLR SLR: Single Lens Reflex Sightless Label Reader

A vintage SLR film camera, worn on a neck strap, retrofitted with a Raspberry Pi Zero 2 W and a
USB camera. It helps blind and low-vision shoppers find the right item on a shelf, hands free,
using only audio:

- **Find mode** guides you to an item on your shopping list: *"Pasta found. Slightly left. Eye level."* ... *"Hand up and left."* ... *"Reach forward."* ... *"That's it. Pasta checked off."* Hand cues start as soon as both your hand and the item are visible (the model must have the `hand` class; see `guidance.hand_guidance_enabled` and `hand_guidance_always`). When your hand covers the item the guidance keeps a predicted box instead of saying "Lost it.", and a head turn does not count as a loss either (`guidance.hand_ghost_*`, `guidance.camera_motion_*`).
- **Identify mode** tells you what is in front of the camera: *"This is coffee. It's on your list."* or *"I see pasta, milk, and rice."* (up to `guidance.identify_max_objects`).

Team #4 Colorado Dreaming, GEEN 1400 Fall 2026. The product spec is [`PRD.pdf`](PRD.pdf);
implementation choices are in [`DECISIONS.md`](DECISIONS.md).

```
 SLR body (worn)                                     Laptop
 USB Camera -> Pi Zero 2 W  --UDP: JPEG frames------>  YOLO-World + CLIP (fast zero-shot)
 buttons, mode switch       <-UDP: frame acks------   guidance engine (pure logic)
 volume dial (MCP3002)      --WebSocket: controls-->  session state + shopping list
 headphones (I2S DAC)       <-WebSocket: cues------   Piper TTS clips, debug view, logs
```

The Pi only captures, plays audio and reads controls. Everything else runs on the laptop, fully
offline.

## Quick start: sim mode (laptop only)

Sim mode runs the whole product on one laptop with the webcam, keyboard and speakers. It uses
the same code paths as the real device, including UDP and WebSocket over localhost.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -e ".[server,dev]"
# NVIDIA GPU (recommended): install the CUDA build of PyTorch first, e.g.
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# The fast detector also needs the TensorRT runtime (installed by the server extra on Linux).

slr clips download-voice        # one-time Piper voice download (needs internet once)
slr voice download-model        # one-time speech models for voice commands (needs internet once)
python models/download_clip.py  # one-time CLIP copy for offline startup (needs internet once)
slr clips build-system          # render the device's local clips (already committed)
slr list add pasta              # see valid items with: slr list classes
slr sim
```

Sim keys (in the terminal or the debug window):

| Key | Event | What it does |
|---|---|---|
| `â†’` / `n` | next_item | next item on the list |
| `â†` / `p` | prev_item | previous item |
| `Space` | enter | stop/restart search / check off when within reach |
| `i` | identify | what is in front of the camera? |
| `t` | toggle_found | mark the current item found (and advance) / mark it not found |
| `o` / `x` | mode_on / mode_off | start guidance / silent monitor (the mode switch) |
| `+` / `-` | volume | volume 0 to 10 |
| `h` / `s` | help / status | spoken help, progress |
| `q` | shutdown | quit |
| `f` (debug window) | | save the current frame to `data/captured/` for training |

Options: `slr sim --camera 1`, `slr sim --file some_video.mp4`, `--no-debug`, `--no-audio`.

The shipped config sets `guidance.stream_in_idle: true` and `stream_in_off: true`: the camera
and detector run in both switch positions, so the debug view stays live. OFF is a silent
monitor except for the explicit TOGGLE commands below. ON automatically searches for the
current list item, gives shelf and hand cues, and
plays the guidance beeps. A short flick to the TOGGLE position marks the current item found,
moves to the next pending item, and starts guiding it when ON. Marking a found item not found
keeps it selected and restarts its search. Holding TOGGLE for `toggle_hold_s` runs Identify
(or use a long shutter press). Both work even while the switch is OFF.

The first run renders a few hundred speech clips in the background (about a minute). After that
they are cached in `data/clips/`.

## Shopping list and custom items

The list editor at `http://<laptop>:8767/` accepts any product name, not only the presets:
type "Coca Cola" and it becomes a list item with generated CLIP prompts. The **item prompts**
page (`/prompts`) edits the sentences CLIP compares against the crop; specifics such as brand,
colour and container improve detection. User items and their prompts live in
`data/catalog_user.yaml` and survive updates; the presets stay in `config/catalog.yaml`.
`slr list prompts "Coca Cola"` prints the active prompts, and `slr list classes` shows the
presets plus your own items.

The two catalog files share one format:

```yaml
items:
  tomato_sauce:
    spoken: tomato sauce          # what the voice says
    prompts:                      # 2-4 short CLIP sentences, averaged
      - "a can of tomato sauce"
      - "a jar of tomato sauce"
    aliases: [tomato sauce]       # other spellings accepted by `slr list add`
    min_score: 0.32               # optional per-item floor (default: model.fast_item_min_score)
```

`hand` is the only entry with `non_item: true`. A user entry with the same id overrides the
preset, which is what the prompt editor writes. Prompts are capped at 12 lines of 300
characters. Identify, like Find, only names items on the list; with an empty list it says
"Your shopping list is empty." rather than guessing.

## Running without internet

The server is meant to run on a laptop with no network. Three things need a one-time download
while the laptop is online:

```bash
python models/download_clip.py     # saves CLIP to models/clip-vit-base-patch16/
slr clips download-voice           # Piper voice (~61 MB)
slr voice download-model           # optional: voice commands (Vosk + Whisper)
```

The TensorRT engines are local files in `models/tensorrt/`; build them once as described in
[`models/tensorrt/README.md`](models/tensorrt/README.md). At runtime:

- CLIP loads from `model.fast_clip_dir` with `local_files_only=True`, and the server sets the
  Hugging Face offline variables, so startup makes no Hub request.
- `YOLO_OFFLINE=1` is set before Ultralytics is imported, so it skips its internet check and
  anonymous analytics.
- TTS uses the local Piper voice; Whisper/Vosk only load local folders.

The model log line says `CLIP loaded from ... (offline)`. To verify, turn Wi-Fi off and run
`slr sim` or `python -m slr server`; nothing should pause or try to download.

## The model

The server ships with the fast zero-shot grocery pipeline. It does not need training on the
production camera or room:

- **YOLO-World** (TensorRT) proposes generic product boxes.
- **CLIP ViT-B/16** names each crop with one of the items on the shopping list. The preset
  menu (with its prompts) is `config/catalog.yaml` (`pasta`, `soda`, `cookies`, ...); your own
  items and prompts live in `data/catalog_user.yaml`.
- **EgoHands YOLO** supplies the shopper's hand boxes, which drive hand guidance.

The three engines live in [`models/tensorrt/`](models/tensorrt/README.md): the YOLO detector,
EgoHands, and the CLIP image encoder. They are not committed because TensorRT engines are
specific to the GPU, TensorRT version and export flags that built them. Copy or rebuild them
as described in [`models/tensorrt/README.md`](models/tensorrt/README.md). CLIP's text encoder
is downloaded once from Hugging Face and cached.

On the reference RTX 4070 laptop the full TensorRT path (YOLO + EgoHands + the CLIP image
encoder) runs at **~9-12 ms per 640x480 frame**, depending on how many boxes YOLO proposes.
The previous PyTorch-CLIP path was ~28-34 ms. The Pi still caps the stream at 20 fps, so this
buys latency headroom and CPU time, not a higher visible frame rate. Use `shelf_world.engine`
(L) if product recall matters more.

`fast_item_min_score: 0.30` is the cosine floor for a match and `fast_item_margin: 0.02` is
how far the winner must lead the runner-up when the list has two or more items. Both were
calibrated on the GrocerEye validation split (see `reports/clip_item_calibration.md`); a
close call is rejected rather than guessed. A one-item list has no runner-up, so it is the
weakest mode: lower `fast_item_min_score` for more recall, raise it for fewer false "found"s.
CLIP is charged per crop, so `fast_detector_conf: 0.10` and `fast_clip_max_crops: 24` bound
the per-frame cost; lower `fast_detector_conf` to 0.05 if recall matters more than latency.

Run `slr list classes` to see the preset item names. Each preset's spoken name and CLIP
prompts live in `config/catalog.yaml` (`tomato_sauce: {spoken: tomato sauce, ...}`). Items you
add yourself are written to `data/catalog_user.yaml`.

The list-only detection design, and the measured accuracy behind its thresholds, is in
[`docs/clip-item-verification.md`](docs/clip-item-verification.md).

The old trained YOLO weights and reports remain in `models/` as historical artifacts, but the
server no longer loads them.

## Command reference

If the package is not installed, run the same commands from the repo root with
`python3 -m slr ...` or `python3 slr.py ...`.

| Command | Purpose |
|---|---|
| `slr sim` | server + simulated device on this laptop (FR-70) |
| `slr server` | laptop server for the real device |
| `slr device` | run the device (on the Pi; `--sim` for laptop backends) |
| `slr device test-adc` | live MCP3002 bytes/counts/voltage for the volume dial |
| `slr device test-controls` | live readings of buttons, mode switch and volume dial (FR-76) |
| `slr device test-camera` | open the camera and save one frame to `data/camera_test.jpg` |
| `slr device calibrate-volume` | record dial min / middle / max (FR-44) |
| `slr list show / add / remove / clear / reset / classes / prompts` | shopping list (FR-3, FR-6) and item prompts |
| `slr bench` | latency, FPS and UDP loss; compares resolutions (FR-75) |
| `slr bench --log data/logs/session_*.jsonl` | same numbers from a real session log |
| `slr replay <video-or-folder> --script s.yaml` | cue timeline for a recording (FR-73) |
| `slr clips build / build-system / download-voice` | speech clips |
| `slr voice download-model` | offline speech model for voice commands |
| `slr voice hear "add coke"` / `slr voice hear clip.wav` | show how a sentence or recording is understood |

The shopping list can also be edited by a helper in any browser, with a screen reader if needed,
at `http://<laptop>:8767/` while the server runs (FR-4). An open page updates itself within about
a second when the device or another browser changes the list; no manual reload is needed.

### Voice commands

The shopper can also build the list by speaking. Open `http://localhost:8767/` **on the laptop
itself** (browsers only allow the microphone on `localhost` or HTTPS, so the hotspot address
will not work). Focus starts on the large "Speak a command" button; press it (or Alt+V), wait for
the beep, and talk. Each item goes on the list as soon as it is heard, and each time you pause
the page says what changed ("Added 3 water."). "add chips, milk and coke" can be said in one go
or one item at a time; quantities work too ("add 3 water", "add two bottles of juice"). Press
again (or Escape) to stop; listening also stops after 5 quiet seconds. A lower beep plays and
the whole list is read back. Questions such as "what's on my list" are answered while listening.
The microphone is muted while the page talks, so wait for each confirmation to finish.

| Say | What happens |
|---|---|
| "add chips", "add Coca-Cola and milk", "I need spaghetti" | adds the items |
| "add 3 water", "add two bottles of juice" | adds that many |
| "add kombucha" (anything new) | asks "Add it as a new item?"; "yes" creates it |
| "remove milk", "remove 2 water", "I don't need sugar" | removes them |
| "what's on my list" | reads the list and what is found |
| "what can I add" | reads every item the camera knows |
| "undo" | takes back the last change |
| "clear the list" | asks first; say "yes" or "no" |
| "help" | lists the commands |

Recognition runs offline on the laptop. Vosk listens for command words and item names, which
keeps it fast and accurate; when a sentence names something new, Whisper re-reads it, so any
product can be added by voice (it asks first). A new item's prompts are worded "a photo of …",
which CLIP matches clearly better. Other names for an item ("Pepsi" for soda, "Doritos" for chips) live in
`config/voice_aliases.yaml`; the catalog's own names and aliases, including items typed in
on the page, work too. The page also has a text box that takes the same commands.
If a screen reader already reads the replies, untick "Read replies aloud" to avoid hearing
them twice.

Session logs (frames, detections, state changes, cues, latency, loss) go to `data/logs/` as JSONL
(FR-72).

## Raspberry Pi setup

Hardware: Pi Zero 2 W, Raspberry Pi OS Lite 64-bit, USB UVC webcam (640x480 capable),
TLV320DAC3100 I2S DAC with 3.5 mm jack, MCP3002 ADC (SPI).

```bash
git clone https://github.com/Ore-Porat/VisuallyImpairedBodycam.git && cd VisuallyImpairedBodycam
sudo ./deploy/install_pi.sh     # apt deps, venv, SPI + I2C + I2S, sudoers, systemd service
sudo reboot
```

Then set `server.host` in `config/device.yaml` to the laptop's hotspot address (Windows mobile
hotspot: usually `192.168.137.1`; Linux NetworkManager hotspot: `10.42.0.1`), or `auto` to find
it via mDNS. The service `slr-device` starts on boot and says "Starting up", then "Ready" once
connected (FR-50).

After rebooting, `i2cdetect -y 1` should show the DAC at address `18`, and
`v4l2-ctl --list-devices` should list the USB camera. `aplay -l` should show the I2S sound card.

Troubleshooting:

- **`PortAudio library not found`**: `sudo apt-get install -y libportaudio2`, then check
  `.venv/bin/python3 -c "import sounddevice as sd; print(sd.query_devices())"`. If PortAudio is
  still unavailable, the device falls back to `aplay` for speech; guidance tones need
  `sounddevice`.
- **Camera not in `v4l2-ctl --list-devices`**: check `lsusb` and `dmesg | tail -30`. The camera
  must be a UVC device; a hub or cable that does not enumerate it will not appear as
  `/dev/video0`.

No ML runtime is ever installed on the Pi: OpenCV reads the USB camera, and YOLO detection
still runs on the laptop.

### Wiring (BCM numbering, set in `config/controls.yaml`)

| Part | Pins | Notes |
|---|---|---|
| Shutter release | GPIO 17 to GND | momentary; internal pull-up |
| Film advance lever | GPIO 27 to GND | momentary |
| Rewind knob | GPIO 22 to GND | momentary |
| Mode switch wire a / b | GPIO 5 / GPIO 6 | contact closed = 1. OFF=00, ON=11, TOGGLE=01. Flip `invert` if reversed |
| USB camera | any USB port (OTG adapter on the Zero 2 W) | appears as `/dev/video0`; set `camera.index` if it is a different number |
| MCP3002 pin 1 (CS/SHDN) | GPIO 8 / CE0, physical pin 24 | SPI0 chip select |
| MCP3002 pin 2 (CH0) | divider junction | volume input |
| MCP3002 pin 3 (CH1) | unused | second channel |
| MCP3002 pin 4 (VSS) | GND | ground |
| MCP3002 pin 5 (DIN) | GPIO 10 / MOSI, physical pin 19 | SPI data to chip |
| MCP3002 pin 6 (DOUT) | GPIO 9 / MISO, physical pin 21 | SPI data from chip |
| MCP3002 pin 7 (CLK) | GPIO 11 / SCLK, physical pin 23 | SPI clock |
| MCP3002 pin 8 (VDD) | 3.3 V, physical pin 1 or 17 | also the ADC reference; do not use 5 V |
| Volume dial | divider: 3.3 V, 5.6k fixed, dial, GND; midpoint to CH0 | any fixed resistor works, calibration handles it |
| I2S DAC (TLV320DAC3100) | BCK GPIO 18, WSEL GPIO 19, DIN GPIO 21, SDA GPIO 2, SCL GPIO 3, RST GPIO 4 (+ 3.3 V, GND) | `dtoverlay=i2s-dac`; no MCLK wire |
| Fallback volume buttons | GPIO 23 / 24 | used only if the MCP3002 can't be read (FR-46) |

Verify the hardware with `slr device test-adc` (dial only), `slr device test-controls`
(buttons/switch/dial) and `slr device test-camera` (saves one camera frame to
`data/camera_test.jpg`). If the USB camera is not `/dev/video0`, run `v4l2-ctl --list-devices`
and set `camera.index` in `config/device.yaml`.

### Calibration

- **Item detection (CLIP cosine):** if a product you can see is never found, lower
  `model.fast_item_min_score` by 0.02; if the wrong product is named, raise it. If two items on
  the list are confused, raise `model.fast_item_margin` (a close call is then rejected instead
  of guessed). The debug view prints the raw score under each box. After changing the CLIP
  backbone or a batch of prompts, re-run `training/calibrate_items.py` (see
  `docs/clip-item-verification.md`).
- **Volume dial:** `slr device calibrate-volume`, turn to min / middle / max when asked. Values are
  saved to `config/device.yaml`. `curve: log` fits a log curve instead of piecewise lines.
- **Vertical zones (shelf height):** the zones depend on how the camera tilts on the chest. Run
  `slr server`, stand 1.5 m from a shelf, hold an item at eye level, and read the box center in the
  debug view (the gray lines mark 0.33 and 0.66). Set `guidance.vertical_offset` in
  `config/server.yaml` to `0.5 - <observed center y>`.
- **Within reach:** with the item at arm's length straight ahead, note the box height and set
  `guidance.reach_h` a little below it.
- **Hand cues:** if "Hand left" and "Hand right" come out swapped, `flip_horizontal` fixes both the
  shelf and the hand cues. Raise `guidance.hand_cue_tol` if the cues flip-flop while the hand is
  nearly on the item; lower `hand_touch_overlap` if "That's it" never comes.
- **Hand occlusion:** while the hand covers the current item the engine keeps a predicted box
  (`guidance.hand_ghost_*`) instead of reporting it lost. If a grab still says "Lost it.", raise
  `hand_ghost_max_s`; if a hand hovering over the shelf hides a genuinely missing item for too long,
  lower it. `hand_ghost_max_offset` decides how close the hand must have been to the item.
- **Head turns:** a moving camera does not count as a loss (see `guidance.camera_motion_*`). If turning
  your head still says "Lost it.", lower `camera_motion_freeze` (0.008 = about 5 px per frame at
  640x480); if ordinary sway keeps it too quiet, raise it. The debug view's `motion:` readout shows
  the current estimate. `camera_motion_max_freeze_s` caps how long motion can postpone the message.
- **Mirrored camera:** set `guidance.flip_horizontal: true` if "left" and "right" come out swapped.
- **Confidence:** `training/pick_threshold.py --write` sets `guidance.conf_find` from held-out photos (TR-14).

## Development

```bash
pytest                         # all tests; test_guidance.py is the most important
```

- `slr/server/guidance.py` is pure (no I/O, time passed in) and has thorough unit tests.
- `tests/test_end_to_end.py` runs a real server and device over localhost with a scripted
  detector, so the full pipeline is tested without a webcam or GPU.
- Every tunable number is in `config/*.yaml`.

Layout: `slr/common` (protocol, config), `slr/server` (detector, guidance, session, clips, debug
view, list editor), `slr/device` (camera, controls, volume dial, audio, frame sender, control
client), `training/` (dataset, train, evaluate, thresholds, capture), `deploy/` (Pi install).

## Demo checklist

1. Charge the device battery pack.
2. Start the laptop hotspot; confirm the Pi joins (`ping` it) and UDP isn't blocked between clients.
3. `slr server` on the laptop (debug view opens). Check the model line in the log.
4. Power on the device: it says "Starting up". With the switch OFF, video keeps running silently.
5. Mode switch to ON. It says "Searching for ..." and starts giving direction/hand cues. Turn the volume dial and check "Volume N" in the headphones.
6. `slr list reset` (or the web editor) and confirm the list with `slr list show`.
7. Flick TOGGLE: it marks the current item found and advances to the next pending item. Use previous-item or the web editor to go back and mark one not found.
8. Quick check: hold TOGGLE to Identify a known item, then switch ON for a Find of one item.
9. After the demo: hold shutter + advance for 5 s to shut down safely.

## Acceptance test

Protocol: PRD section 13. Copy `reports/acceptance_TEMPLATE.md` to
`reports/acceptance_<date>.md`, fill it in, and paste the numbers from
`slr bench --log data/logs/<session>.jsonl`.
