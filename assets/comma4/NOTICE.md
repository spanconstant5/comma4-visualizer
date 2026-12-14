# comma 4 UI assets

These files are used to render the comma 4 (mici) onroad screen exactly like
the device. They are copied unmodified from openpilot / sunnypilot
(`selfdrive/assets/`).

| Path | Source | License |
| --- | --- | --- |
| `fonts/Inter-*.ttf` | Inter typeface by The Inter Project Authors, as shipped in openpilot | SIL Open Font License 1.1 — see `fonts/OFL.txt` |
| `icons/**/*.png` | openpilot `selfdrive/assets/icons_mici/` | MIT (Copyright (c) 2018, Comma.ai, Inc.) |

A few icons used by the device are not published in the openpilot repository
(turn-intent arrow, critical steering wheel, exclamation mark, green lead car,
following-distance bars). `comma4_screen.py` draws close procedural stand-ins
for those at the same size and position.
