# Comma 4 Drive Visualizer

A standalone GUI program that replays openpilot routes from your comma 4 in a
ui-alt / replay-clipper style view — real camera video, real telemetry, and a
radar top-down, all driven by the actual logs.

## Build the EXE (one time, on Windows)

1. Make sure Python 3.10+ is installed (https://python.org — tick
   **"Add Python to PATH"** during setup).
2. Double-click **`build.bat`**.
3. When it finishes, your program is at **`dist\Comma4Visualizer.exe`**.

That's the only time you touch anything build-related. Move
`Comma4Visualizer.exe` wherever you like and double-click it to run.

## Use it (no command line)

1. Double-click **`Comma4Visualizer.exe`**.
2. Click **Load Route Folder…** and pick a route you downloaded from your
   comma 4, or click **Demo Mode** to see it with sample data.

### Controls — use the menu bar at the top

- **File** — Open Route, Quit
- **Playback** — Play/Pause, Restart, Set In/Out points, Speed
- **View** — Comma 4 Screen (device view), Location Panel (privacy toggle)
- **Export** — Export Video (full options dialog)
- **Help** — Controls & info

Drag the timeline at the bottom to scrub anywhere. Keyboard shortcuts still
work (Space, ← →, +/-, I/O, E, C, M, R, Q) but everything is in the menus.
Playback speed goes from 0.25× up to 64×, so you can skim a long drive.

### Comma 4 Screen — exactly what the device showed

**View → Comma 4 Screen** (or **`C`**) swaps the dashboard for the comma 4's
own 536×240 display, rendered the way the device renders it. It's a port of
openpilot's `selfdrive/ui/mici/onroad` code, fed from your logs:

This follows the current sunnypilot comma 4 onroad UI: a black side panel on
the **left** with the driver-monitoring face, the longitudinal indicator and
the steering wheel, and the camera view on the right. Status changes
(engaged, override, MADS lateral-only / longitudinal-only, disengaged) fade
smoothly like on the device.

- **Camera**: the device's zoom (follows speed), vanishing-point centring and
  colour grade (more contrast always, desaturated while engaged). With
  openpilot longitudinal it switches to the **wide** camera below ~11 mph and
  back to the road camera above ~22 mph, like the device.
- **Model**: lane lines, road edges and the path with the exact widths and
  colours (adjacent lines green when engaged, orange under high torque; path
  tinted by planned acceleration with openpilot long). They fade out when
  disengaged. With openpilot longitudinal you also get lead bars and the
  **stop bar** where the model plans to stop (stop sign / red light).
- **Steering wheel**: **green** when engaged (and in MADS lateral-only),
  white on override / longitudinal-only, dimmed when disengaged, orange during
  a steering-required alert. It turns with the real steering angle.
- **HUD**: torque arc bar, the **MAX** set speed for 2.5 s after you change it
  or engage (no constant speed readout; the comma 4 doesn't show one), the
  driving personality name when you change it, blind-spot icons, and the
  **confidence ball** at the right edge.
- **Alerts**: same colours, sizes, lower-case text, slide/fade, blinking
  turn-signal icon (left or right) for lane changes and the blind-spot icon
  when a lane change is blocked.
- **Turn signals**: the comma 4 only shows a turn-signal icon inside the
  lane-change alerts. The visualizer also blinks the same icon on the left or
  right whenever that blinker is on, like sunnypilot's "show turn signals"
  option.
- **Side panel**: driver monitoring face, then the speed dial (stock
  longitudinal) or lead car + following-distance bars (openpilot
  longitudinal), then the steering wheel.

Fonts and icons are the device's own (see `assets/comma4/NOTICE.md`).

### Alerts / take-over

When openpilot showed an alert during the drive — *"TAKE CONTROL
IMMEDIATELY"*, a disengage prompt, etc. — it's drawn as a banner over the road
camera, colored by severity (red = critical), straight from the log's
`selfdriveState`. So you can see exactly when and why it asked you to take over.

### What it shows from your logs

- **Camera + model**: real road/wide video with the model's **path, lane lines
  and road edges** projected on top using the log's real camera calibration
  (`extrinsicsCalibration`) and the comma road/wide intrinsics — the same math
  openpilot's own UI uses, so the path lines up with the road.
- **DRIVER** (sunnypilot MADS-aware):
  - `OPENPILOT` (green) — fully engaged (lateral + longitudinal)
  - `OP LATERAL` — MADS steering only, you're on the gas/brake
  - `OP LONG` — longitudinal only, you're steering
  - `OVERRIDE` — you're overriding
  - `HUMAN` — disengaged, you're driving
- **MAX**: the set cruise speed (`vCruiseCluster`), in mph.
- **model**: the active driving model's name (sunnypilot `modelManagerSP`).

### Location / privacy

The **LOCATION** panel (bottom-right) shows where the clip was recorded on an
**OpenStreetMap** map (tiles downloaded on the fly and cached), with the drive's
GPS trace and your current position. Offline, it falls back to a trace-only
view. Press **`M`** (or View menu) to hide it, and turn it off in the export
dialog, so a shared clip doesn't reveal where you drove.

### What's on the dashboard

The dashboard (the default view) is the analysis layout: road + wide cameras
with overlays, telemetry (current speed lives here), the top-down / confidence
panel and the location map.

### Performance

Video decodes on **background threads** (GPU-accelerated) so playback doesn't
stutter, with a RAM frame cache for instant scrubbing. Export has a
**Performance** setting that cycles:

- **Balanced** — one render core, higher quality.
- **Max** — GPU encode + fast preset, decode/encode overlapped.
- **Max — ALL CORES** — renders the drive in parallel across every CPU core
  (separate worker processes) then stitches the parts. Fastest for long
  exports; your PC will be very busy. Falls back to single-core if a worker
  fails.

GPU use is **vendor-agnostic**: HEVC decode uses whatever hardware path the
system exposes (NVDEC / AMF / Quick Sync / D3D11VA / VideoToolbox) and falls
back to software automatically; the export encoder is chosen by a quick
**test-encode probe** that picks the first of NVENC / AMF / Quick Sync /
VideoToolbox that actually runs on your machine, else CPU x264 — so it works on
AMD, NVIDIA, Intel or Apple without configuration.

Note: the overlay drawing itself is CPU (pygame/SDL + OpenCV) — the GPU does
the HEVC decode and encode. Timelapse exports skip colour conversion for the
frames they don't show. "All cores" is what actually saturates the CPU. (ROCm/GPU
compute doesn't apply to 2D UI drawing.)

### Export a high-res clip

Press **`E`** during route playback (or Export menu) to open the export dialog.
Click a value to change it:

- **Content**: **Comma 4 screen** (looks like a screen recording of the
  device) or **Dashboard** (all panels).
- **Camera** (comma 4 screen): **Auto** switches road/wide exactly like the
  device, or force Road / Wide.
- **Resolution** (comma 4 screen): 1072×480 (2×), 1608×720 (3×) or
  2144×960 (4×) — drawn natively at that size, not upscaled.
- **Supersample** (dashboard): 1× or 2× (~2880×1872).
- **Range**: the whole drive, or a selection — press **`I`** and **`O`**
  during playback to set in/out points (shown on the timeline).
- **Speed**: real time, or **timelapse** 2× / 4× / 8× / 16× / 32× / 64× (the
  dialog shows the resulting video length). Each output frame is a real
  moment of the drive; the comma 4 screen's animations run at the sped-up
  rate, like fast-forwarding a recording.
- **Encoder**: **GPU** (auto-detected — AMD AMF on your 9060 XT, or NVENC/QSV)
  or CPU.
- **Performance**: Balanced / Max / Max — ALL CORES.
- **Location overlay** (dashboard): on/off (privacy).
- **File name**: click it and type a name, or build one from **tokens** that
  are filled in automatically (click a token chip to insert it, or pick a
  preset — `Tab` cycles presets). The dialog shows the final name as you type.
  An existing file is never overwritten — ` (2)` is added instead.

  | Token | Becomes |
  |---|---|
  | `{route}` | route folder name |
  | `{date}` `{time}` | when the drive started (from GPS, local time), e.g. `2025-07-04` `14-30` |
  | `{start}` `{end}` `{length}` | clip position / length, e.g. `2m00s` |
  | `{speed}` `{lapse}` | `8x` / `_timelapse8x` (empty at real time) |
  | `{content}` `{camera}` `{res}` | `comma4screen` / `auto` / `1608x720` |
  | `{n}` | next free number in the folder (`clip_1`, `clip_2`, …) |

  Presets: *Route + settings* (`{route}_{content}{lapse}`, the default),
  *Date + clip times*, *Date + number*, and *Private (no date)* (`clip_{n}`).
- **Save to folder**: pick any folder (defaults to Desktop).
- **Estimated size** is shown under the settings. It starts as a rough guess
  (shown as a range, since size depends on scenery and lighting) and gets
  more accurate after each export, because it learns from the real sizes of
  your exports. While exporting, the progress line shows the size written so
  far and the projected final size; the finished size is shown at the end.

Your file-name pattern, folder and size history are remembered in
`.comma4_viz.json` in your user folder.

**Shortened clips only show the clip.** When you export a selection, no frame
reveals the rest of the drive: the GPS trace on the map is cut to the
selection, the clock counts from the clip's start, and the header shows the
clip length instead of the drive's segment count / total time. The comma 4
screen export never shows any route info at all.

A live progress bar (with a preview for comma 4 screen exports) shows frame
count, encoder, elapsed time and ETA. `Esc` cancels. Uses a bundled ffmpeg —
no extra install.

### Command-line export (optional)

```
Comma4Visualizer.exe "D:\drives\my_drive" --export clip.mp4 --start 120 --end 300 --speed 8
```

`--export` can be a folder (uses the default name) or a name with the same
`{tokens}` as the dialog, e.g. `--export "D:\clips\{date}_{start}-{end}.mp4"`.
The estimated and final size are printed.

Options: `--content comma4|dashboard`, `--camera auto|road|wide`,
`--scale 2|3|4` (comma 4 screen), `--speed 1..64` (timelapse), `--start` /
`--end` in seconds, `--cpu` (no GPU encoder), `--all-cores`.

## Getting a route off your comma 4 (Cyberduck)

1. Connect to the device over **SFTP** in Cyberduck (the IP is on the comma
   screen). Go to `/data/media/0/realdata/`.
2. Each drive is split into numbered **segments** that share a timestamp
   prefix, e.g. `2026-11-20--17-31-42--0`, `...--1`, `...--2`, …
3. Download **all segments of one drive** into a single folder. You can leave
   the names as-is or rename them to `0`, `1`, `2`, …:

   ```
   my_drive/
     0/   (or 2026-11-20--17-31-42--0/)
       rlog.bz2
       fcamera.hevc     <- road camera
       ecamera.hevc     <- wide camera
     1/
       rlog.bz2
       fcamera.hevc
       ecamera.hevc
     ...
   ```
4. In the program, click **Load Route Folder…** and select `my_drive`.

The segments are stitched into one continuous drive automatically.

## Performance / GPU

- HEVC camera decode uses **hardware acceleration** when your GPU/driver
  exposes it (on Windows, D3D11VA/DXVA2 — works with your Radeon RX 9060 XT),
  and falls back to CPU automatically. On a Ryzen 7700X, software decode of the
  20 fps cameras is already trivial, so GPU mainly helps fast scrubbing.
- If a driver misbehaves, disable GPU decode: run from a terminal with
  `Comma4Visualizer.exe --no-gpu`, or set the env var `COMMA4_NO_HWACCEL=1`.
- A progress bar shows while logs are parsed and video is opened.

## Schema / fork

The capnp schemas in `schemas/` are taken from the **sunnypilot `sun`
branch** (spanconstant5/openpilot + spanconstant5/opendbc), so logs recorded on
your fork — including sunnypilot-specific messages — parse correctly. If you
rebase your fork and the log format changes, replace the files in `schemas/`
with your branch's `cereal/{log,custom,deprecated}.capnp`,
`cereal/include/c++.capnp` and `opendbc/car/car.capnp`, then rebuild.

## What's real vs. demo

- **Route mode** (Load Route Folder): camera panels show the actual
  `fcamera.hevc` / `ecamera.hevc` video from the device, and all telemetry
  (speed, steering, gas/brake, radar leads) comes straight from `rlog.bz2`.
- **Demo mode**: synthetic sample data, for when you just want to see the
  layout without downloading anything.

## Notes

- `rlog.bz2` is required for telemetry. If a segment is missing a camera file,
  that panel shows a "no video" placeholder but telemetry still plays.
- The `schemas/` folder next to the scripts holds the openpilot log schema and
  is bundled into the EXE automatically — keep it next to `comma4_viz.py` when
  building.
