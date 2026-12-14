"""
comma 4 (mici) onroad screen renderer.

A faithful re-implementation of what the comma 4's own 536x240 display shows
while driving, so an export looks like a screen recording of the device.
Ported from openpilot/sunnypilot `selfdrive/ui/mici/onroad/*` (MIT):

  * camera: speed-following zoom, auto road<->wide switching (openpilot long),
    vanishing-point centring and the device's engaged colour grade
    (20% saturation, +20% contrast, gamma 1/1.28; 85% brightness disengaged)
  * model: lane lines / road edges / path ribbon with the exact widths,
    colours, gradients, torque tinting and lead-distance path clipping
  * lead bars (openpilot longitudinal only), onroad fade, rounded corners
  * HUD: torque arc bar, steering wheel (+critical), turn-intent arrow,
    MAX set-speed badge (2.5 s after change/engage), blind-spot icons
  * alerts: slide/fade, status colours, lane-change turn-signal blinking,
    blind-spot (lane change blocked) icon, wrapped lower-case text
  * driver-monitoring "DMoji", longitudinal lead/personality indicator
  * side-panel confidence ball

Everything is drawn natively at `scale` x the device resolution (no blurry
upscaling). Animations use first-order filters integrated over *route* time,
so timelapse exports behave like a sped-up recording.
"""

import colorsys
import math
import os
import sys
from collections import OrderedDict
from functools import lru_cache

import numpy as np
import pygame

try:
    import cv2
except Exception:  # pragma: no cover - cv2 is a hard dependency of the app
    cv2 = None

# ── Device constants (selfdrive/ui/mici) ─────────────────────────────────────

SCREEN_W, SCREEN_H = 536, 240
SIDE_PANEL_WIDTH = 60
CONTENT_W = SCREEN_W - SIDE_PANEL_WIDTH      # 476
FONT_SCALE = 1.16                            # system/ui/lib/application.py

WIDE_CAM_MAX_SPEED = 5.0    # m/s
ROAD_CAM_MIN_SPEED = 10.0   # m/s
CAM_Y_OFFSET = 20

CLIP_MARGIN = 500
MIN_DRAW_DISTANCE = 10.0
MAX_DRAW_DISTANCE = 100.0
LEAD_BAR_LENGTH = 12.0
LEAD_BAR_WIDTH = 1.8
RADAR_TO_CAMERA = 1.52
HEIGHT_INIT = 1.22

SET_SPEED_NA = 255
KM_TO_MILE = 0.621371
SET_SPEED_PERSISTENCE = 2.5
TORQUE_ANGLE_SPAN = 12.7
DEFAULT_MAX_LAT_ACCEL = 3.0
ALERT_MARGIN = 18
TURN_SIGNAL_BLINK_PERIOD = 1 / (80 / 60)
HIGHLIGHT_TIME = 2.5
AWARENESS_UNFULL_PERCENT = 95

DISENGAGED, ENGAGED, OVERRIDE, LAT_ONLY, LONG_ONLY = (
    "disengaged", "engaged", "override", "lat_only", "long_only")

LANE_LINE_COLORS = {
    DISENGAGED: (200, 200, 200), OVERRIDE: (255, 255, 255), ENGAGED: (0, 255, 64),
    LAT_ONLY: (0, 255, 64), LONG_ONLY: (0, 255, 64),
}
STOCK_PATH_GRADIENT = ([(13, 248, 122, 102), (114, 255, 92, 89), (114, 255, 92, 0)],
                       [0.0, 0.5, 1.0])
ALERT_COLORS = {"normal": (0, 0, 0), "userPrompt": (255, 115, 0), "critical": (255, 0, 21)}
LAT_ONLY_COLOR = (0x00, 0xC8, 0xC8)
LONG_ONLY_COLOR = (0x96, 0x1C, 0xA8)
CONE_GREEN = (0, 255, 64)
CONE_ORANGE = (255, 115, 0)

PERSONALITY = {"aggressive": 0, "standard": 1, "relaxed": 2}


def asset_root():
    base = getattr(sys, "_MEIPASS", None) or os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, "assets", "comma4")


# ── Filters (common/filter_simple.py), integrated over a shared clock ────────

class _Clock:
    dt = 1 / 20


class FOF:
    """openpilot FirstOrderFilter with a variable time step."""
    __slots__ = ("x", "rc", "initialized", "clk")

    def __init__(self, clk, x0, rc, initialized=True):
        self.clk, self.x, self.rc, self.initialized = clk, x0, rc, initialized

    def update(self, x):
        if self.initialized:
            dt = self.clk.dt
            a = dt / (self.rc + dt) if dt > 0 else 0.0
            self.x = (1.0 - a) * self.x + a * x
        else:
            self.initialized = True
            self.x = x
        return self.x


class Bounce(FOF):
    """openpilot BounceFilter (spring overshoot). Plain filter for big steps."""
    __slots__ = ("vel", "bounce")

    def __init__(self, clk, x0, rc, bounce=2):
        super().__init__(clk, x0, rc)
        self.vel = FOF(clk, 0.0, 0.15)
        self.bounce = bounce

    def update(self, x):
        super().update(x)
        dt = self.clk.dt
        if dt <= 0 or dt > 0.06:  # the spring is only stable near 60/30/20 fps
            self.vel.x = 0.0
            return self.x
        self.vel.x += (x - self.x) * self.bounce * (dt * 60.0) * dt
        self.vel.update(0.0)
        if abs(self.vel.x) < 1e-3:
            self.vel.x = 0.0
        self.x += self.vel.x
        return self.x


def blend_colors(a, b, f):
    """mici blend_colors: HSV blend; raylib's ColorFromHSV returns alpha 255."""
    h0, s0, v0 = colorsys.rgb_to_hsv(a[0] / 255, a[1] / 255, a[2] / 255)
    h1, s1, v1 = colorsys.rgb_to_hsv(b[0] / 255, b[1] / 255, b[2] / 255)
    h0 *= 360.0
    h1 *= 360.0
    dh = ((h1 - h0 + 180) % 360) - 180
    r, g, bb = colorsys.hsv_to_rgb(((h0 + f * dh) % 360) / 360.0,
                                   s0 + f * (s1 - s0), v0 + f * (v1 - v0))
    return (int(r * 255), int(g * 255), int(bb * 255), 255)


def _euler2rot(e):
    phi, theta, psi = e
    cx, sx = math.cos(phi), math.sin(phi)
    cy, sy = math.cos(theta), math.sin(theta)
    cz, sz = math.cos(psi), math.sin(psi)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


VIEW_FROM_DEVICE = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=float)


@lru_cache(maxsize=512)
def _arc_bar_pts(r_mid, thickness, a0_deg, a1_deg, cap_radius=7.0,
                 max_points=100, cap_segs=10, px_per_seg=2.0):
    """torque_bar.arc_bar_pts: closed rounded thick-arc polygon around origin."""
    if a1_deg < a0_deg:
        a0_deg, a1_deg = a1_deg, a0_deg
    half = thickness * 0.5
    cap_radius = min(cap_radius, half)
    span = max(1e-3, a1_deg - a0_deg)

    def get_cap(left, a_deg):
        nx, ny = math.cos(math.radians(a_deg)), math.sin(math.radians(a_deg))
        tx, ty = -ny, nx
        mx, my = nx * r_mid, ny * r_mid
        ex, ey = mx + nx * (half - cap_radius), my + ny * (half - cap_radius)
        if not left:
            alpha = np.deg2rad(np.linspace(90, 0, cap_segs + 2))[1:-1]
        else:
            alpha = np.deg2rad(np.linspace(180, 90, cap_segs + 2))[1:-1]
        cap_end = np.c_[ex + np.cos(alpha) * cap_radius * tx + np.sin(alpha) * cap_radius * nx,
                        ey + np.cos(alpha) * cap_radius * ty + np.sin(alpha) * cap_radius * ny]
        ex2, ey2 = mx + nx * (-half + cap_radius), my + ny * (-half + cap_radius)
        if not left:
            alpha2 = np.deg2rad(np.linspace(0, -90, cap_segs + 1))[:-1]
        else:
            alpha2 = np.deg2rad(np.linspace(-180, -270, cap_segs + 1))[:-1]
        cap_bot = np.c_[ex2 + np.cos(alpha2) * cap_radius * tx + np.sin(alpha2) * cap_radius * nx,
                        ey2 + np.cos(alpha2) * cap_radius * ty + np.sin(alpha2) * cap_radius * ny]
        return np.vstack((cap_end, cap_bot)) if not left else np.vstack((cap_bot, cap_end))

    arc_len = r_mid * math.radians(span)
    arc_segs = max(6, int(arc_len / px_per_seg))
    max_arc = (max_points - (4 * cap_segs + 3)) // 2
    arc_segs = max(6, min(arc_segs, max_arc))
    ang_o = np.deg2rad(np.linspace(a0_deg, a1_deg, arc_segs + 1))
    outer = np.c_[np.cos(ang_o) * (r_mid + half), np.sin(ang_o) * (r_mid + half)]
    ang_i = np.deg2rad(np.linspace(a1_deg, a0_deg, arc_segs + 1))
    inner = np.c_[np.cos(ang_i) * (r_mid - half), np.sin(ang_i) * (r_mid - half)]
    pts = np.vstack((outer, get_cap(False, a1_deg), inner, get_cap(True, a0_deg), outer[:1]))
    return pts.astype(np.float64)


def _arc(r_mid, thickness, a0, a1, cap_radius):
    return _arc_bar_pts(round(r_mid, 1), round(thickness, 1), round(a0, 2), round(a1, 2),
                        round(cap_radius, 2))


def pick_camera(mode, op_long, v_ego, prev="road"):
    """augmented_road_view._switch_stream_if_needed: with openpilot longitudinal
    the device shows the wide camera below 5 m/s and the road camera above
    10 m/s (hysteresis between); otherwise always the road camera."""
    if mode in ("road", "wide"):
        return mode
    if not op_long:
        return "road"
    if v_ego < WIDE_CAM_MAX_SPEED:
        return "wide"
    if v_ego > ROAD_CAM_MIN_SPEED:
        return "road"
    return prev


# ── Renderer ─────────────────────────────────────────────────────────────────

class Comma4Screen:
    """Renders FrameData into a pygame Surface of (536*scale, 240*scale)."""

    def __init__(self, cam_config, calib, op_long=False, max_lat_accel=0.0,
                 scale=2.0, camera_mode="auto", is_metric=False, show_blindspot=True):
        pygame.font.init()
        self.S = float(scale)
        self.W = int(round(SCREEN_W * self.S))
        self.H = int(round(SCREEN_H * self.S))
        self.CW = int(round(CONTENT_W * self.S))
        self.cam_config = cam_config
        self.op_long = bool(op_long)
        self.max_lat_accel = float(max_lat_accel) or DEFAULT_MAX_LAT_ACCEL
        self.camera_mode = camera_mode      # auto | road | wide
        self.is_metric = is_metric
        self.show_blindspot = show_blindspot
        self.clk = _Clock()

        calib = calib or {}
        self.height = float(calib.get("height", HEIGHT_INIT) or HEIGHT_INIT)
        dfc = _euler2rot(calib.get("rpy", [0, 0, 0]))
        self.view_from_calib = VIEW_FROM_DEVICE @ dfc
        self.view_from_wide = VIEW_FROM_DEVICE @ _euler2rot(calib.get("wide", [0, 0, 0])) @ dfc

        # camera grade (cameraview.py COMMA_HARDWARE fragment shader)
        v = np.arange(256, dtype=np.float64) / 255.0
        eng = np.clip((v - 0.5) * 1.2 + 0.5, 0, 1) ** (1 / 1.28)
        self._lut_eng = np.clip(np.round(eng * 255), 0, 255).astype(np.uint8)
        self._lut_dis = np.clip(np.round(v * 0.85 * 255), 0, 255).astype(np.uint8)
        lum = np.array([0.299, 0.587, 0.114])
        self._desat = (0.8 * np.tile(lum, (3, 1)) + 0.2 * np.eye(3)).astype(np.float32)

        self._content = pygame.Surface((self.CW, self.H))
        self._out = pygame.Surface((self.W, self.H))
        self._fonts = {}
        self._font_ratio = {}
        self._text_cache = OrderedDict()
        self._tint_cache = {}
        self._load_assets()
        self._stream = "road"
        self.reset()

    # ── assets ────────────────────────────────────────────────────────────

    def _img(self, rel):
        path = os.path.join(asset_root(), rel)
        try:
            im = pygame.image.load(path)
            try:
                im = im.convert_alpha()
            except pygame.error:
                pass
            return im
        except Exception:
            return None

    def _tex(self, rel, w, h, flip_x=False):
        im = self._img(rel)
        if im is None:
            return None
        sz = (max(1, int(round(w * self.S))), max(1, int(round(h * self.S))))
        im = pygame.transform.smoothscale(im, sz)
        if flip_x:
            im = pygame.transform.flip(im, True, False)
        return im

    def _load_assets(self):
        S = self.S
        self.tx_fade = self._tex("icons/onroad/onroad_fade.png", CONTENT_W, SCREEN_H)
        self.tx_wheel = self._tex("icons/wheel.png", 50, 50)
        self.tx_wheel_crit = self._tinted(self.tx_wheel, (255, 66, 66)) if self.tx_wheel else None
        self.tx_ts_left = self._tex("icons/onroad/turn_signal_left.png", 104, 96)
        self.tx_ts_right = self._tex("icons/onroad/turn_signal_left.png", 104, 96, flip_x=True)
        self.tx_bs_alert_l = self._tex("icons/onroad/blind_spot_left.png", 134, 150)
        self.tx_bs_alert_r = self._tex("icons/onroad/blind_spot_left.png", 134, 150, flip_x=True)
        self.tx_bs_l = self._tex("icons/onroad/blind_spot_left.png", 108, 128)
        self.tx_bs_r = self._tex("icons/onroad/blind_spot_left.png", 108, 128, flip_x=True)
        self.tx_dm_bg = self._tex("icons/onroad/driver_monitoring/dm_background.png", 60, 60)
        self.tx_dm_person = self._tex("icons/onroad/driver_monitoring/dm_person.png", 52, 52)
        self.tx_dm_cone = self._tex("icons/onroad/driver_monitoring/dm_cone.png", 52, 52)
        self.tx_car = self._tex("icons/longitudinal/car.png", 35, 27)
        self.tx_car_green = self._glow_icon(self.tx_car, (0, 255, 64), 50, 42) if self.tx_car else None
        self.tx_dist = []
        for (w, h), (gw, gh) in (((32, 7), (60, 35)), ((40, 9), (68, 37)), ((48, 11), (76, 39))):
            bar = self._pill(w, h, (255, 255, 255))
            self.tx_dist.append((bar, self._glow_icon(self._pill(w, h, (255, 255, 255)),
                                                       (0, 255, 64), gw, gh)))
        self.tx_excl = self._exclamation()
        self.tx_intent_l, self.tx_intent_r = self._turn_intent_canvases()
        self._corner_mask = self._make_corner_mask()
        self._ball_cache = {}
        self._shadow = self._radial_shadow(81)

    def _tinted(self, tex, rgb):
        t = tex.copy()
        t.fill((rgb[0], rgb[1], rgb[2], 255), special_flags=pygame.BLEND_RGBA_MULT)
        return t

    def _pill(self, w, h, rgb):
        S = self.S
        W, H = max(1, int(round(w * S))), max(1, int(round(h * S)))
        a = np.zeros((H * 4, W * 4), np.uint8)
        r = H * 2
        if cv2 is not None:
            cv2.rectangle(a, (r, 0), (W * 4 - r, H * 4 - 1), 255, -1)
            cv2.circle(a, (r, r), r, 255, -1, cv2.LINE_AA)
            cv2.circle(a, (W * 4 - r, r), r, 255, -1, cv2.LINE_AA)
            a = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
        else:
            a = np.full((H, W), 255, np.uint8)
        return self._rgba_surface(a, rgb)

    def _rgba_surface(self, alpha, rgb):
        # BGRA byte order matches the usual 32-bit display format, which keeps
        # pygame on its fast (SIMD) alpha-blit path - ~10x faster than RGBA.
        h, w = alpha.shape
        bgra = np.empty((h, w, 4), np.uint8)
        bgra[..., 2], bgra[..., 1], bgra[..., 0] = rgb
        bgra[..., 3] = alpha
        return pygame.image.frombuffer(bgra.tobytes(), (w, h), "BGRA").copy()

    def _glow_icon(self, tex, rgb, w, h):
        """Green 'highlight' variant: tinted icon with a soft glow (asset not public)."""
        S = self.S
        W, H = max(1, int(round(w * S))), max(1, int(round(h * S)))
        a = np.zeros((H, W), np.float32)
        src = pygame.surfarray.pixels_alpha(tex).T.astype(np.float32)
        y0, x0 = (H - src.shape[0]) // 2, (W - src.shape[1]) // 2
        a[y0:y0 + src.shape[0], x0:x0 + src.shape[1]] = src
        glow = a
        if cv2 is not None:
            glow = cv2.GaussianBlur(a, (0, 0), 3.0 * S) * 0.9
        out = np.clip(np.maximum(a, glow), 0, 255).astype(np.uint8)
        return self._rgba_surface(out, rgb)

    def _exclamation(self):
        S = self.S
        W, H = max(1, int(round(9 * S))), max(1, int(round(44 * S)))
        a = np.zeros((H * 4, W * 4), np.uint8)
        if cv2 is not None:
            r = W * 2
            cv2.rectangle(a, (0, r), (W * 4 - 1, int(H * 4 * 0.70) - r), 255, -1)
            cv2.circle(a, (r, r), r, 255, -1, cv2.LINE_AA)
            cv2.circle(a, (r, int(H * 4 * 0.70) - r), r, 255, -1, cv2.LINE_AA)
            cv2.circle(a, (r, H * 4 - r), r, 255, -1, cv2.LINE_AA)
            a = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
        return self._rgba_surface(a, (255, 255, 255))

    def _turn_intent_canvases(self):
        """Arc arrow above the wheel (turn_intent_left.png isn't public).

        Returned as a square canvas centred on the wheel so it can be rotated
        about the wheel centre exactly like draw_texture_pro's origin."""
        S = self.S
        half = int(round(50 * S))
        n = half * 2
        ss = 4
        a = np.zeros((n * ss, n * ss), np.uint8)
        if cv2 is not None:
            c = n * ss // 2
            r = int(37 * S * ss)
            th = max(1, int(4 * S * ss))
            cv2.ellipse(a, (c, c), (r, r), 0, -90 - 34, -90 + 30, 255, th, cv2.LINE_AA)
            # arrow head at the left end, pointing along the arc (counter-clockwise)
            ang = math.radians(-90 - 34)
            tip = np.array([c + r * math.cos(ang), c + r * math.sin(ang)])
            tang = np.array([math.sin(ang), -math.cos(ang)])   # CCW direction
            norm = np.array([math.cos(ang), math.sin(ang)])
            L = 9 * S * ss
            tip2 = tip + tang * L * 0.55
            p1 = tip - tang * L * 0.45 + norm * L * 0.6
            p2 = tip - tang * L * 0.45 - norm * L * 0.6
            cv2.fillPoly(a, [np.round(np.array([tip2, p1, p2])).astype(np.int32)], 255, cv2.LINE_AA)
            a = cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA)
        left = self._rgba_surface(a, (255, 255, 255))
        return left, pygame.transform.flip(left, True, False)

    def _make_corner_mask(self):
        """Black rounded corners (draw_rectangle_rounded_lines_ex roundness 0.204)."""
        r = 0.2 * 1.02 * min(CONTENT_W, SCREEN_H) / 2 * self.S
        W, H = self.CW, self.H
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float32) + 0.5
        cx = np.clip(xs, r, W - r)
        cy = np.clip(ys, r, H - r)
        d = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
        alpha = np.clip((d - r + 0.5) * 255, 0, 255).astype(np.uint8)
        return self._rgba_surface(alpha, (0, 0, 0))

    def _radial_shadow(self, radius):
        R = radius * self.S
        n = int(math.ceil(R * 2))
        ys, xs = np.mgrid[0:n, 0:n].astype(np.float32) + 0.5
        d = np.sqrt((xs - R) ** 2 + (ys - R) ** 2) / R
        alpha = np.clip(1.0 - d, 0, 1) * 255
        return self._rgba_surface(alpha.astype(np.uint8), (0, 0, 0))

    # ── text (raylib metrics: size*FONT_SCALE px, per-glyph advance + spacing) ──

    _FONT_FILES = {"bold": "Inter-Bold.ttf", "semibold": "Inter-SemiBold.ttf",
                   "medium": "Inter-Medium.ttf", "regular": "Inter-Regular.ttf"}

    def _font(self, weight, size):
        px = size * FONT_SCALE * self.S
        key = (weight, round(px, 1))
        f = self._fonts.get(key)
        if f is not None:
            return f
        path = os.path.join(asset_root(), "fonts", self._FONT_FILES[weight])
        if weight not in self._font_ratio:
            try:
                probe = pygame.font.Font(path, 200)
                self._font_ratio[weight] = (probe.get_ascent() - probe.get_descent()) / 200.0
            except Exception:
                self._font_ratio[weight] = 1.21
        try:
            f = pygame.font.Font(path, max(1, int(round(px / self._font_ratio[weight]))))
        except Exception:
            f = pygame.font.Font(None, max(1, int(round(px))))
        self._fonts[key] = f
        return f

    def _measure(self, text, weight, size, spacing):
        f = self._font(weight, size)
        sp = spacing * self.S
        w = 0.0
        for ch in text:
            m = f.metrics(ch)
            w += (m[0][4] if m and m[0] else f.size(ch)[0]) + sp
        return max(0.0, w - sp) if text else 0.0

    def _text(self, text, weight, size, spacing=0.0):
        key = (text, weight, size, spacing, self.S)
        hit = self._text_cache.get(key)
        if hit is not None:
            self._text_cache.move_to_end(key)
            return hit
        f = self._font(weight, size)
        sp = spacing * self.S
        width = int(math.ceil(self._measure(text, weight, size, spacing))) + 4
        surf = pygame.Surface((max(1, width), f.get_height() + 2), pygame.SRCALPHA)
        x = 0.0
        for ch in text:
            m = f.metrics(ch)
            adv = m[0][4] if m and m[0] else f.size(ch)[0]
            if not ch.isspace():
                surf.blit(f.render(ch, True, (255, 255, 255)), (int(round(x)), 0))
            x += adv + sp
        self._text_cache[key] = surf
        if len(self._text_cache) > 256:
            self._text_cache.popitem(last=False)
        return surf

    def _wrap(self, text, weight, size, spacing, max_w_px):
        lines = []
        for para in text.split("\n"):
            cur = ""
            for word in para.split(" "):
                cand = word if not cur else cur + " " + word
                if not cur or self._measure(cand, weight, size, spacing) <= max_w_px:
                    cur = cand
                else:
                    lines.append(cur)
                    cur = word
            lines.append(cur)
        return lines

    # ── low-level drawing ────────────────────────────────────────────────

    def _blit(self, surf, tex, x, y, alpha=1.0):
        """Blit `tex` with its top-left at device coords (x, y)."""
        if tex is None or alpha <= 0.002:
            return
        tex.set_alpha(int(max(0, min(255, round(255 * alpha)))))
        surf.blit(tex, (int(round(x * self.S)), int(round(y * self.S))))
        tex.set_alpha(None)

    def _blit_rot(self, surf, tex, cx, cy, deg_cw, alpha=1.0):
        """Rotate `tex` about its centre (raylib degrees, clockwise) and blit at centre."""
        if tex is None or alpha <= 0.002:
            return
        r = pygame.transform.rotozoom(tex, -deg_cw, 1.0) if abs(deg_cw) > 0.05 else tex
        r.set_alpha(int(max(0, min(255, round(255 * alpha)))))
        surf.blit(r, r.get_rect(center=(int(round(cx * self.S)), int(round(cy * self.S)))))
        r.set_alpha(None)

    def _poly(self, surf, pts, color=None, grad=None):
        """Fill a polygon (device coords) with alpha; like shader_polygon.draw_polygon.

        grad = (axis, c_start, c_end, colors[rgba], stops) with the shader's
        gl_FragCoord convention (y measured from the bottom of the screen)."""
        if pts is None or len(pts) < 3 or cv2 is None:
            return
        S = self.S
        P = np.asarray(pts, dtype=np.float64) * S
        sw, sh = surf.get_size()
        x0 = max(0, int(math.floor(P[:, 0].min())) - 1)
        y0 = max(0, int(math.floor(P[:, 1].min())) - 1)
        x1 = min(sw, int(math.ceil(P[:, 0].max())) + 2)
        y1 = min(sh, int(math.ceil(P[:, 1].max())) + 2)
        if x1 <= x0 or y1 <= y0:
            return
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        q = np.round((P - (x0, y0)) * 16).astype(np.int32)
        if np.abs(q).max() > 2 ** 27:
            return
        cv2.fillPoly(mask, [q], 255, cv2.LINE_AA, 4)
        h, w = mask.shape
        rgba = np.empty((h, w, 4), np.uint8)
        if grad is None:
            r, g, b, a = color
            if a <= 0:
                return
            rgba[..., 2], rgba[..., 1], rgba[..., 0] = r, g, b
            rgba[..., 3] = (mask.astype(np.uint16) * a // 255).astype(np.uint8)
        else:
            axis, c_start, c_end, colors, stops = grad
            cols = np.asarray(colors, dtype=np.float64)
            st = np.clip(np.asarray(stops, dtype=np.float64), 0, 1)
            if axis == "y":
                coord = SCREEN_H - (np.arange(y0, y1) + 0.5) / S
            else:
                coord = (np.arange(x0, x1) + 0.5) / S
            den = (c_start - c_end)
            t = np.clip((coord - c_end) / (den if abs(den) > 1e-6 else 1e-6), 0, 1)
            lut = np.stack([np.interp(t, st, cols[:, k]) for k in range(4)], axis=-1)
            bgr = lut[:, [2, 1, 0]].astype(np.uint8)
            if axis == "y":
                rgba[..., :3] = bgr[:, None, :]
                rgba[..., 3] = (mask * (lut[:, None, 3] / 255.0)).astype(np.uint8)
            else:
                rgba[..., :3] = bgr[None, :, :]
                rgba[..., 3] = (mask * (lut[None, :, 3] / 255.0)).astype(np.uint8)
        layer = pygame.image.frombuffer(rgba.tobytes(), (w, h), "BGRA")
        surf.blit(layer, (x0, y0))

    # ── state ────────────────────────────────────────────────────────────

    def reset(self):
        """Reset all animation state (call after a seek)."""
        c = self.clk
        self._primed = False
        self.t = 0.0
        # model renderer
        self._ll_torque = FOF(c, 0.0, 0.1)
        self._leads = [self._new_lead(), self._new_lead()]
        # hud
        self._set_speed = SET_SPEED_NA
        self._engaged = False
        self._set_speed_changed = -1e9
        self._set_speed_alpha = FOF(c, 0.0, 0.1)
        self._wheel_alpha = FOF(c, 0.0, 0.05)
        self._wheel_y = FOF(c, 0.0, 0.1)
        self._intent_alpha = FOF(c, 0.0, 0.05)
        self._intent_rot = FOF(c, 0.0, 0.1)
        self._intent_pre = False
        self._intent_dir = 0
        self._tq = FOF(c, 0.0, 0.1)
        self._tq_alpha = FOF(c, 0.0, 0.1)
        self._bs_l = FOF(c, 0.0, 0.15)
        self._bs_r = FOF(c, 0.0, 0.15)
        # alerts
        self._alert_y = Bounce(c, 0.0, 0.1)
        self._alert_alpha = FOF(c, 0.0, 0.05)
        self._prev_alert = None
        self._ts_timer = 0.0
        self._ts_alpha = FOF(c, 0.0, 0.3)
        self._last_icon_side = None
        # driver monitoring
        self._dm_fade = FOF(c, 0.0, 0.05)
        self._dm_color = FOF(c, 1.0, 0.05)
        self._dm_pitch = FOF(c, 0.0, 0.05, initialized=False)
        self._dm_yaw = FOF(c, 0.0, 0.05, initialized=False)
        self._dm_rot = FOF(c, 0.0, 0.1, initialized=False)
        # long indicator
        self._li_alpha = FOF(c, 0.0, 0.05)
        self._li_car = (FOF(c, 0.0, 0.1), FOF(c, 0.0, 0.1))
        self._li_dist = [(FOF(c, 0.0, 0.1), FOF(c, 0.0, 0.1)) for _ in range(3)]
        self._personality = None
        self._personality_changed = -HIGHLIGHT_TIME
        # confidence ball
        self._conf = FOF(c, -0.5, 0.5)

    def _new_lead(self):
        c = self.clk
        return {"bar": None, "d": FOF(c, 0.0, 0.2, initialized=False),
                "y": FOF(c, 0.0, 0.2, initialized=False), "fade": FOF(c, 0.0, 0.1)}

    def choose_camera(self, f):
        """Which stream the device would show ('road' | 'wide')."""
        v = float((f.ui or {}).get("vEgo", getattr(f, "speed_ms", 0.0)))
        self._stream = pick_camera(self.camera_mode, self.op_long, v, self._stream)
        return self._stream

    # ── main entry ───────────────────────────────────────────────────────

    def render(self, f, frame_rgb=None, cam="road", dt=1 / 20):
        """Draw one frame. f: route_loader.FrameData; frame_rgb: HxWx3 uint8."""
        if dt < 0 or dt > 5.0:
            self.reset()
            dt = 1 / 20
        self.clk.dt = dt
        self.t = float(f.t)
        u = f.ui or {}
        m = f.model or {}
        status = f.engage_status or DISENGAGED
        self._status_cache = status
        wide = cam == "wide"
        v_ego = float(u.get("vEgo", getattr(f, "speed_ms", 0.0)))
        if not self._primed:
            self._prime(u)

        video, calib_T = self._transforms(wide, v_ego)
        surf = self._content
        self._camera(surf, frame_rgb, video, wide, status != DISENGAGED)
        self._model(surf, u, m, status, calib_T)
        if self.tx_fade is not None:
            surf.blit(self.tx_fade, (0, 0))

        alert = self._get_alert(u)
        alert_to_render = alert or self._prev_alert
        drawing_top = self._set_speed_alpha.x > 1e-2
        self._driver_state(surf, u, status, not drawing_top)
        self._long_indicator(surf, u, not drawing_top)
        can_draw_top = alert_to_render is None
        critical = (alert_to_render is not None and alert is not None and
                    alert_to_render.get("visual") == "steerRequired")
        self._alert(surf, u, alert)
        self._hud(surf, u, status, can_draw_top, critical, v_ego)
        surf.blit(self._corner_mask, (0, 0))

        out = self._out
        out.fill((0, 0, 0))
        out.blit(surf, (0, 0))
        self._confidence_ball(out, m, status)
        return out

    def _prime(self, u):
        """First frame after a reset: adopt current state without 'change' flashes
        (a recording that starts mid-drive doesn't show MAX / highlight pops)."""
        self._primed = True
        self._engaged = bool(u.get("enabled", False))
        self._set_speed = self._cruise(u)
        self._personality = PERSONALITY.get(str(u.get("personality", "standard")), 1)

    @staticmethod
    def _cruise(u):
        v = float(u.get("vCruise", 0.0) or 0.0)
        return v if v != 0 else SET_SPEED_NA

    # ── camera ───────────────────────────────────────────────────────────

    def _transforms(self, wide, v_ego):
        W, H, fl = self.cam_config["wide" if wide else "narrow"]
        K = np.array([[fl, 0, W / 2], [0, fl, H / 2], [0, 0, 1]], dtype=float)
        calib = self.view_from_wide if wide else self.view_from_calib
        zoom = 0.7 * 1.5 if wide else float(np.interp(v_ego, [10, 30], [0.8, 1.0]))
        calib_T = K @ calib
        kep = calib_T @ np.array([1000.0, 0.0, 0.0])
        w, h = CONTENT_W, SCREEN_H
        cx, cy = K[0, 2], K[1, 2]
        zoom = max(zoom, w / (2 * cx), h / (2 * cy))
        max_x = max(0.0, cx * zoom - w / 2 - 5)
        max_y = max(0.0, cy * zoom - h / 2 - 5)
        if abs(kep[2]) > 1e-6:
            x_off = float(np.clip((kep[0] / kep[2] - cx) * zoom, -max_x, max_x))
            y_off = float(np.clip((kep[1] / kep[2] - cy) * zoom + CAM_Y_OFFSET, -max_y, max_y))
        else:
            x_off = y_off = 0.0
        video = np.array([[zoom, 0.0, (w / 2 - x_off) - cx * zoom],
                          [0.0, zoom, (h / 2 - y_off) - cy * zoom],
                          [0.0, 0.0, 1.0]])
        return video, video @ calib_T

    def _camera(self, surf, rgb, video, wide, engaged):
        if rgb is None or cv2 is None:
            surf.fill((0, 0, 0))
            return
        W, H, _ = self.cam_config["wide" if wide else "narrow"]
        fh, fw = rgb.shape[:2]
        M = np.diag([self.S, self.S, 1.0]) @ video @ np.diag([W / fw, H / fh, 1.0])
        img = cv2.warpAffine(rgb, M[:2], (self.CW, self.H), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        if engaged:
            img = cv2.LUT(cv2.transform(img, self._desat), self._lut_eng)
        else:
            img = cv2.LUT(img, self._lut_dis)
        bgra = cv2.cvtColor(img, cv2.COLOR_RGB2BGRA)
        surf.blit(pygame.image.frombuffer(bgra.tobytes(), (self.CW, self.H), "BGRA"), (0, 0))

    # ── model renderer ───────────────────────────────────────────────────

    def _map_line(self, T, line, y_off, z_off, max_idx, allow_invert=True):
        if line is None or len(line) == 0:
            return None
        pts = np.asarray(line, dtype=np.float64)[:max_idx + 1]
        pts = pts[pts[:, 0] >= 0]
        if pts.shape[0] == 0:
            return None
        n = pts.shape[0]
        off = np.array([[0, -y_off, z_off], [0, y_off, z_off]], dtype=np.float64)
        p3 = (pts[None, :, :] + off[:, None, :]).reshape(2 * n, 3)
        proj = (T @ p3.T).reshape(3, 2, n)
        lp, rp = proj[:, 0, :], proj[:, 1, :]
        valid = (np.abs(lp[2]) >= 1e-6) & (np.abs(rp[2]) >= 1e-6)
        if not np.any(valid):
            return None
        ls = lp[:2, valid] / lp[2, valid][None, :]
        rs = rp[:2, valid] / rp[2, valid][None, :]
        xmin, xmax = -CLIP_MARGIN, CONTENT_W + CLIP_MARGIN
        ymin, ymax = -CLIP_MARGIN, SCREEN_H + CLIP_MARGIN
        inl = (ls[0] >= xmin) & (ls[0] <= xmax) & (ls[1] >= ymin) & (ls[1] <= ymax)
        inr = (rs[0] >= xmin) & (rs[0] <= xmax) & (rs[1] >= ymin) & (rs[1] <= ymax)
        both = inl & inr
        if not np.any(both):
            return None
        ls, rs = ls[:, both], rs[:, both]
        if not allow_invert and ls.shape[1] > 1:
            keep = ls[1] == np.minimum.accumulate(ls[1])
            if not np.any(keep):
                return None
            ls, rs = ls[:, keep], rs[:, keep]
        return np.vstack((ls.T, rs[:, ::-1].T))

    @staticmethod
    def _len_idx(xs, dist):
        if xs is None or len(xs) == 0:
            return 0
        idx = np.where(np.asarray(xs) <= dist)[0]
        return int(idx[-1]) if idx.size else 0

    def _ll_color(self, prob, adjacent, left, status):
        alpha = float(np.clip(prob, 0.0, 0.7))
        if adjacent:
            base = LANE_LINE_COLORS.get(status, LANE_LINE_COLORS[DISENGAGED])
            color = (base[0], base[1], base[2], int(alpha * 255))
            torque = self._ll_torque.x
            if abs(torque) > 0.6 and (left == (torque > 0)):
                color = blend_colors(color, (255, 115, 0, int(alpha * 255)),
                                     float(np.interp(abs(torque), [0.6, 0.8], [0.0, 1.0])))
        else:
            color = (255, 255, 255, int(alpha * 255))
        if status == DISENGAGED:
            color = (0, 0, 0, int(alpha * 255))
        return color

    def _model(self, surf, u, m, status, T):
        self._ll_torque.update(-float(u.get("out_torque", 0.0)))
        path = m.get("path")
        if path is None or len(path) == 0:
            self._leads = [self._new_lead(), self._new_lead()]
            return
        path = np.asarray(path, dtype=np.float64)
        lanes = m.get("lanes") or []
        edges = m.get("edges") or []
        probs = list(m.get("lane_probs") or [])
        stds = list(m.get("edge_stds") or [])
        accel = np.asarray(m.get("accel_x") or [], dtype=np.float64)

        max_dist = float(np.clip(path[-1, 0], MIN_DRAW_DISTANCE, MAX_DRAW_DISTANCE))
        ref_x = lanes[0][:, 0] if len(lanes) and len(lanes[0]) else path[:, 0]
        max_idx = self._len_idx(ref_x, max_dist)

        lane_polys = []
        lwf = 0.12
        for i, ln in enumerate(lanes[:4]):
            if i in (1, 2):
                lwf = 0.16
            p = probs[i] if i < len(probs) else 0.0
            lane_polys.append(self._map_line(T, ln, lwf * p, 0.0, max_idx))
        edge_polys = [self._map_line(T, e, lwf, 0.0, max_idx) for e in edges[:2]]

        if u.get("lead1_present"):
            lead_d = float(u.get("lead1_dRel", 0.0)) * 2.0
            max_dist = float(np.clip(lead_d - min(lead_d * 0.35, 10.0), 0.0, max_dist))
        pidx = self._len_idx(path[:, 0], max_dist)
        path_poly = self._map_line(T, path, 0.9, self.height, pidx, allow_invert=False)

        if status != DISENGAGED:
            for i, poly in enumerate(lane_polys):
                if poly is None:
                    continue
                p = probs[i] if i < len(probs) else 0.0
                self._poly(surf, poly, self._ll_color(p, i in (1, 2), i in (0, 1), status))
            for i, poly in enumerate(edge_polys):
                if poly is None:
                    continue
                sd = stds[i] if i < len(stds) else 1.0
                adj_p = probs[i + 1] if i + 1 < len(probs) else 0.0
                self._poly(surf, poly, self._ll_color(1.0 - sd, adj_p < 0.25, i == 0, status))
            self._draw_path(surf, path_poly, accel)

        if self.op_long:
            self._update_leads(u, m, path, T, status)
            for ld in self._leads:
                if ld["bar"] is not None and ld["fade"].x > 0.002:
                    self._poly(surf, ld["bar"], (255, 255, 255, int(255 * ld["fade"].x)))
        else:
            self._leads = [self._new_lead(), self._new_lead()]

    def _draw_path(self, surf, poly, accel):
        if poly is None or len(poly) == 0:
            return
        if self._status_cache == DISENGAGED:
            self._poly(surf, poly, (0, 0, 0, 90))
            return
        if not self.op_long:
            cols, stops = STOCK_PATH_GRADIENT
            self._poly(surf, poly, grad=("y", SCREEN_H, 0.0, cols, stops))
            return
        max_len = min(len(poly) // 2, len(accel))
        colors, stops = [], []
        i = 0
        while i < max_len:
            ty = poly[i][1]
            if ty < 0 or ty > SCREEN_H:
                i += 1
                continue
            lin = 1 - ty / SCREEN_H
            hue = float(np.clip(60 + accel[i] * 35, 0, 120))
            sat = min(abs(accel[i] * 1.5), 1)
            light = float(np.interp(sat, [0.0, 1.0], [0.95, 0.62]))
            a = float(np.interp(lin, [0.75 / 2.0, 0.75], [0.4, 0.0]))
            r, g, b = colorsys.hls_to_rgb(hue / 360.0, light, sat)
            colors.append((int(r * 255), int(g * 255), int(b * 255), int(a * 255)))
            stops.append(lin)
            i += 1 + (1 if (i + 2) < max_len else 0)
        if len(colors) > 1:
            self._poly(surf, poly, grad=("y", SCREEN_H, 0.0, colors[:20], stops[:20]))
        else:
            self._poly(surf, poly, (255, 255, 255, 30))

    def _update_leads(self, u, m, lane, T, status):
        leads_v3 = m.get("leads") or []
        if str(u.get("plan_source", "")) == "e2e" and len(leads_v3) > 1:
            leads = [(p > 0.5, x, -y) for (p, x, y) in leads_v3[:2]]
        else:
            leads = [(bool(u.get("lead1_present")), float(u.get("lead1_dRel", 0.0)) + RADAR_TO_CAMERA,
                      float(u.get("lead1_yRel", 0.0))),
                     (bool(u.get("lead2_present")), float(u.get("lead2_dRel", 0.0)) + RADAR_TO_CAMERA,
                      float(u.get("lead2_yRel", 0.0)))]
        if leads[0][0] and abs(leads[1][1] - leads[0][1]) < 3.0:
            leads[1] = (False, 0.0, 0.0)
        available = bool(u.get("enabled") or u.get("engageable") or u.get("brakePressed"))
        opacity = 0.4 if status == DISENGAGED else 0.8
        for ld, (present, d_rel, y_rel) in zip(self._leads, leads):
            visible = available and present and d_rel < MAX_DRAW_DISTANCE and len(lane) > 0
            if not visible or abs(y_rel - ld["y"].x) > 3.0:
                ld["d"].initialized = ld["y"].initialized = False
            ld["fade"].update(opacity if visible else 0.0)
            if visible:
                ld["bar"] = self._lead_bar(lane, T, ld["d"].update(d_rel), ld["y"].update(y_rel))

    def _lead_bar(self, lane, T, d_rel, y_rel):
        x = np.array([d_rel, d_rel - min(6.0, 0.25 * d_rel)])
        y = np.interp(x, lane[:, 0], lane[:, 1]) - np.interp(d_rel, lane[:, 0], lane[:, 1]) - y_rel
        z = np.interp(x, lane[:, 0], lane[:, 2]) + self.height
        corners = np.vstack((np.column_stack((x, y + LEAD_BAR_WIDTH / 2, z)),
                             np.column_stack((x, y - LEAD_BAR_WIDTH / 2, z))[::-1]))
        pts = T @ corners.T
        if np.any(np.abs(pts[2]) < 1e-6):
            return None
        bar = (pts[:2] / pts[2]).T
        far, near = bar[[0, 3]], bar[[1, 2]]
        length = np.linalg.norm(near.mean(axis=0) - far.mean(axis=0))
        if length > 1e-6:
            bar[[1, 2]] = far + (near - far) * np.clip(length, 3.0, LEAD_BAR_LENGTH) / length
        return bar

    # ── alerts ───────────────────────────────────────────────────────────

    def _get_alert(self, u):
        size = str(u.get("alert_size", "none"))
        if size in ("none", "", "0"):
            return None
        a = {"text1": str(u.get("alert1", "")), "text2": str(u.get("alert2", "")),
             "size": size, "status": str(u.get("alert_status", "normal")),
             "visual": str(u.get("alert_visual", "none")),
             "type": str(u.get("alert_type", ""))}
        self._prev_alert = a
        return a

    def _alert(self, surf, u, alert):
        self._alert_y.update(-50 if alert is None else 0)
        self._alert_alpha.update(0 if alert is None else 1)
        if alert is None:
            if self._alert_alpha.x > 0.01 and self._prev_alert is not None:
                alert = self._prev_alert
            else:
                self._prev_alert = None
                return
        af = self._alert_alpha.x
        event = alert["type"].split("/")[0] if alert["type"] else ""

        # background
        rgb = ALERT_COLORS.get(alert["status"], ALERT_COLORS["normal"])
        a0 = int(255 * 0.90 * af)
        if event in ("preLaneChangeLeft", "preLaneChangeRight", "laneChange"):
            bg_h = round(SCREEN_H * 0.583)
        elif event == "laneChangeBlocked":
            bg_h = round(SCREEN_H * 0.833)
        else:
            bg_h = SCREEN_H
        solid = round(bg_h * 0.2)
        S = self.S
        col_h = max(1, int(round(bg_h * S)))
        rows = (np.arange(col_h) + 0.5) / S
        alpha = np.where(rows < solid, a0, a0 * (1 - (rows - solid) / max(1, bg_h - solid)))
        alpha = np.clip(alpha, 0, 255).astype(np.uint8)
        strip = self._rgba_surface(alpha[:, None], rgb)
        surf.blit(pygame.transform.scale(strip, (self.CW, col_h)), (0, 0))

        # icon layout
        side, tex, margin_x, margin_y, fixed_alpha = None, None, 20, 18, None
        if event == "preLaneChangeLeft":
            side, tex, margin_x, margin_y = "left", self.tx_ts_left, 2, 5
        elif event == "preLaneChangeRight":
            side, tex, margin_x, margin_y = "right", self.tx_ts_right, 2, 5
        elif event == "laneChange":
            side = self._last_icon_side
            tex = self.tx_ts_left if side == "left" else self.tx_ts_right
            margin_x, margin_y = 2, 5
        elif event == "laneChangeBlocked":
            if u.get("leftBlinker"):
                side = "left"
            elif u.get("rightBlinker"):
                side = "right"
            else:
                side = self._last_icon_side
            tex = self.tx_bs_alert_l if side == "left" else self.tx_bs_alert_r
            margin_x, margin_y, fixed_alpha = 8, 0, 255.0
        else:
            self._ts_timer = 0.0
        self._last_icon_side = side
        if tex is None or side is None:
            side = None

        ts_w = 104
        text_x, text_w = ALERT_MARGIN, CONTENT_W - ALERT_MARGIN
        if side == "left":
            text_x, text_w = ts_w, CONTENT_W - ALERT_MARGIN - ts_w
        elif side == "right":
            text_x, text_w = ALERT_MARGIN, CONTENT_W - ALERT_MARGIN - ts_w
        text_y = self._alert_y.x

        # text 1
        t1 = alert["text1"].lower().replace("calibrating: ", "calibrating:\n")
        size = 82 if len(t1) <= 12 else (70 if len(t1) <= 16 else 54)
        if side is not None:
            size -= 10
        y_off = 11 if size >= 70 else 4
        align_right = side == "left"
        lh = 0.86 * 0.9
        y1 = text_y - y_off
        n1 = self._draw_lines(surf, t1, "bold", size, -0.02 * size, text_x, y1, text_w,
                              lh, 0.9 * af, align_right)
        # text 2
        t2 = alert["text2"].lower()
        if t2:
            h1 = size * FONT_SCALE
            content_h = h1 + max(0, n1 - 1) * h1 * lh if n1 else 0
            y2 = y1 + content_h - 4
            s2 = 32 if len(t2) > 24 else (36 if len(t2) > 18 else 40)
            self._draw_lines(surf, t2, "regular", s2, 0.025 * s2, text_x, y2, text_w,
                             lh, 0.65 * af, align_right)

        # icon (turn signal blinks at 80 BPM)
        if side is not None:
            if self.t - self._ts_timer > TURN_SIGNAL_BLINK_PERIOD or self.t < self._ts_timer:
                self._ts_timer = self.t
                self._ts_alpha.x = 255 * 2
            else:
                self._ts_alpha.update(255 * 0.2)
            ia = fixed_alpha if fixed_alpha is not None else min(self._ts_alpha.x, 255)
            tw = tex.get_width() / S
            x = margin_x if side == "left" else CONTENT_W - margin_x - tw
            self._blit(surf, tex, int(x), margin_y, ia / 255.0 * af)

    def _draw_lines(self, surf, text, weight, size, spacing, x, y, width, lh, alpha, right):
        S = self.S
        lines = self._wrap(text, weight, size, spacing, width * S)
        h = size * FONT_SCALE
        cy = y
        for i, ln in enumerate(lines):
            if ln:
                ts = self._text(ln, weight, size, spacing)
                lw = self._measure(ln, weight, size, spacing) / S
                lx = x + width - lw if right else x
                self._blit(surf, ts, lx, cy, alpha)
            cy += h * lh
        return len(lines)

    # ── driver monitoring (DMoji) ────────────────────────────────────────

    def _driver_state(self, surf, u, status, not_top_icons):
        has_dm = "dm_active" in u
        active = bool(u.get("dm_active", False))
        rhd = bool(u.get("dm_rhd", False))
        always_on = bool(u.get("dm_always_on", False))
        unfull = active and int(u.get("dm_awareness", 100)) < AWARENESS_UNFULL_PERCENT
        pitch_in = float(u.get("dm_pitch", 0.0)) + math.radians(6)
        yaw_in = float(u.get("dm_yaw", 0.0)) * (1 if rhd else -1)
        should = (not_top_icons and (status != DISENGAGED or always_on) and
                  str(u.get("alert_size", "none")) in ("none", "") and has_dm)

        pitch = self._dm_pitch.update(pitch_in)
        yaw = self._dm_yaw.update(yaw_in)
        rot = math.degrees(math.atan2(pitch * 2, yaw))
        diff = ((rot - self._dm_rot.x + 180) % 360) - 180
        self._dm_rot.update(self._dm_rot.x + diff)
        fade = self._dm_fade.update(0.0 if not should else (1.0 if active else 0.35))
        green = self._dm_color.update(0.0 if unfull else 1.0)
        if fade < 0.003:
            return
        x0, y0 = 16, 10
        self._blit(surf, self.tx_dm_bg, x0, y0, fade)
        self._blit(surf, self.tx_dm_person, x0 + 4, y0 + 4, 0.9 * fade)
        if active and self.tx_dm_cone is not None:
            col = tuple(int(round(CONE_GREEN[k] * green + CONE_ORANGE[k] * (1 - green))) for k in range(3))
            key = ("cone", col)
            cone = self._tint_cache.get(key)
            if cone is None:
                cone = self._tinted(self.tx_dm_cone, col)
                if len(self._tint_cache) > 64:
                    self._tint_cache.clear()
                self._tint_cache[key] = cone
            self._blit_rot(surf, cone, x0 + 30, y0 + 30, self._dm_rot.x - 90, fade)

    # ── longitudinal indicator ───────────────────────────────────────────

    def _long_indicator(self, surf, u, should_draw):
        if not u.get("enabled") or not self.op_long:
            self._personality_changed = -HIGHLIGHT_TIME
            self._li_alpha.x = 0.0
            return
        now = self.t
        visible = should_draw and str(u.get("alert_size", "none")) in ("none", "")
        alpha = self._li_alpha.update(1.0 if visible else 0.0)

        has_lead = bool(u.get("has_lead", False))
        e2e = has_lead and str(u.get("plan_source", "")) == "e2e"
        wf, gf = self._li_car
        wa = wf.update(0.0 if e2e else (0.9 if has_lead else 0.35))
        ga = gf.update(1.0 if e2e else 0.0)
        self._centered(surf, self.tx_car, 100, wa * alpha)
        self._centered(surf, self.tx_car_green, 100, ga * alpha)

        pers = PERSONALITY.get(str(u.get("personality", "standard")), 1)
        if self._personality is not None and pers != self._personality:
            self._personality_changed = now
        self._personality = pers
        if not visible and now - self._personality_changed < HIGHLIGHT_TIME:
            self._personality_changed = now
        highlight = now - self._personality_changed < HIGHLIGHT_TIME
        overriding = "gasPressedOverride" in (u.get("names") or [])
        blink = 0.35 / 0.9 if overriding and now % 0.375 > 0.1875 else 1.0
        count = pers + 1
        for i, ((white, green), y, (af, gfl)) in enumerate(zip(self.tx_dist, (122, 136, 152), self._li_dist)):
            act = af.update(1.0 if i < count else 0.0)
            ga = gfl.update(1.0 if (highlight and i == count - 1) else 0.0)
            self._centered(surf, white, y, (0.35 * (1 - act) + 0.9 * (act - ga) * blink) * alpha)
            self._centered(surf, green, y, ga * blink * alpha)

    def _centered(self, surf, tex, y, alpha):
        if tex is None:
            return
        S = self.S
        self._blit(surf, tex, 46 - tex.get_width() / S / 2, y - tex.get_height() / S / 2, alpha)

    # ── HUD ──────────────────────────────────────────────────────────────

    def _hud(self, surf, u, status, can_draw_top, critical, v_ego):
        now = self.t
        # state update (hud_renderer._update_state)
        set_speed = self._cruise(u)
        engaged = bool(u.get("enabled", False))
        if (set_speed != self._set_speed and engaged) or (engaged and not self._engaged):
            self._set_speed_changed = now
        self._engaged = engaged
        self._set_speed = set_speed
        cruise_set = 0 < set_speed < SET_SPEED_NA
        self._bs_l.update(1.0 if u.get("leftBlindspot") else 0.0)
        self._bs_r.update(1.0 if u.get("rightBlindspot") else 0.0)

        self._torque_bar(surf, u, status, v_ego)
        if cruise_set:
            self._draw_set_speed(surf, set_speed, now, can_draw_top, engaged)
        self._steering_wheel(surf, u, status, critical)
        if self.show_blindspot:
            if self._bs_l.x > 0.01:
                self._blit(surf, self.tx_bs_l, 20, 100, self._bs_l.x)
            if self._bs_r.x > 0.01 and self.tx_bs_r is not None:
                self._blit(surf, self.tx_bs_r, CONTENT_W - 20 - self.tx_bs_r.get_width() / self.S,
                           100, self._bs_r.x)

    def _draw_set_speed(self, surf, set_speed, now, can_draw_top, engaged):
        alpha = self._set_speed_alpha.update(
            1.0 if (0 < now - self._set_speed_changed < SET_SPEED_PERSISTENCE and can_draw_top and engaged)
            else 0.0)
        if alpha < 1e-2:
            return
        self._blit(surf, self._shadow, 0, 0, 0.5 * alpha)
        sp = set_speed if self.is_metric else set_speed * KM_TO_MILE
        txt = str(int(round(sp)))
        self._blit(surf, self._text(txt, "bold", 112), 17, -4, 0.9 * alpha)
        self._blit(surf, self._text("MAX", "semibold", 36), 25, 109, 0.9 * alpha)

    def _torque_value(self, u, v):
        lat = str(u.get("latType", ""))
        if lat in ("angleState", "curvatureState"):
            if not u.get("lat_active", False):
                return 0.0
            curv = float(u.get("curvature", 0.0))
            des = float(u.get("desiredCurvature", 0.0))
            actual = curv * v ** 2
            diff = des * v ** 2 - actual
            roll = float(u.get("roll", 0.0)) * 9.81 * float(np.interp(v, [5, 15], [0.0, 1.0]))
            return float(np.clip((actual - roll + diff) / self.max_lat_accel, -1, 1))
        return -float(u.get("out_torque", 0.0))

    def _torque_bar(self, surf, u, status, v):
        tq = self._tq.update(self._torque_value(u, v))
        atq = abs(tq)
        offset = float(np.interp(atq, [0.5, 1], [22, 26]))
        height = float(np.interp(atq, [0.5, 1], [14, 56]))
        la = self._tq_alpha.update(1.0 if status not in (DISENGAGED, LONG_ONLY) else 0.0)
        bg_alpha = float(np.interp(atq, [0.5, 1.0], [0.25, 0.5]))
        bg = (255, 255, 255, int(255 * bg_alpha * la))
        if status not in (ENGAGED, LAT_ONLY):
            bg = (255, 255, 255, int(255 * 0.15 * la))
        radius = 1200
        span = la * TORQUE_ANGLE_SPAN
        if span < 0.01:
            return
        mid_r = radius + height / 2
        cx = CONTENT_W / 2 + 8
        cy = SCREEN_H + radius - offset
        bg_pts = _arc(mid_r, height, -90 - span / 2, -90 + span / 2, 7.0) + (cx, cy)
        self._poly(surf, bg_pts, bg)

        a1 = -90 + span / 2 * tq
        if abs(a1 + 90) > 1e-3:
            sl_pts = _arc(mid_r, height, -90, a1, 7.0) + (cx, cy)
            if tq < 0:
                end_x = cx * (1 - 0.65) + bg_pts[:, 0].min() * 0.65
            else:
                end_x = cx * (1 - 0.65) + bg_pts[:, 0].max() * 0.65
            f = max(0.0, atq - 0.75) * 4
            c0 = blend_colors((255, 255, 255, int(255 * 0.9 * la)), (255, 200, 0, int(255 * la)), f)
            c1 = blend_colors((255, 255, 255, int(255 * 0.9 * la)), (255, 115, 0, int(255 * la)), f)
            if status not in (ENGAGED, LAT_ONLY):
                c0 = c1 = (255, 255, 255, int(255 * 0.35 * la))
            self._poly(surf, sl_pts, grad=("x", cx, end_x, [c0, c1], [0.0, 1.0]))

        if atq < 0.5:
            dot_y = SCREEN_H - offset - height / 2
            self._circle(surf, cx, dot_y, 5, (182, 182, 182, int(255 * 0.9 * la)))

    def _circle(self, surf, cx, cy, r, rgba):
        n = 24
        ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
        self._poly(surf, np.c_[cx + r * np.cos(ang), cy + r * np.sin(ang)], rgba)

    def _steering_wheel(self, surf, u, status, critical):
        bsm = self.show_blindspot and (self._bs_l.x > 0.01 or self._bs_r.x > 0.01)
        if critical:
            self._wheel_alpha.update(255)
            self._wheel_y.update(0)
        elif status == DISENGAGED or bsm:
            self._wheel_alpha.update(0)
            self._wheel_y.update(25)
        else:
            self._wheel_alpha.update(255 * 0.9)
            self._wheel_y.update(0)
        px = int(21 + 25)
        py = int(SCREEN_H - 14 - 25 + self._wheel_y.x)

        # turn intent arrow (preLaneChange)
        names = u.get("names") or []
        left = "preLaneChangeLeft" in names
        right = "preLaneChangeRight" in names
        if left or right:
            if not self._intent_pre:
                self._intent_rot.x = 30 if left else -30
            self._intent_pre = True
            self._intent_dir = -1 if left else 1
            self._intent_alpha.update(1)
            self._intent_rot.update(0)
        elif "laneChange" in names:
            self._intent_pre = False
            self._intent_alpha.update(0)
            self._intent_rot.update(0 if self._intent_dir == 0 else self._intent_dir * 30)
        else:
            self._intent_pre = False
            self._intent_dir = 0
            self._intent_alpha.update(0)
            self._intent_rot.update(0)
        if self._intent_alpha.x > 1e-2:
            tex = self.tx_intent_r if self._intent_dir == 1 else self.tx_intent_l
            self._blit_rot(surf, tex, px, py, self._intent_rot.x, self._intent_alpha.x)

        tex = self.tx_wheel_crit if critical else self.tx_wheel
        rot = -float(u.get("steeringAngleDeg", 0.0))
        self._blit_rot(surf, tex, px, py, rot, self._wheel_alpha.x / 255.0)
        if critical and self.tx_excl is not None:
            ex = px - 9 / 2 + 25 + 10
            self._blit(surf, self.tx_excl, ex, py - 22, 1.0)

    # ── confidence ball (side panel) ─────────────────────────────────────

    def _confidence_ball(self, out, m, status):
        bk = float(m.get("brake_dp", 1.0)) if m else 1.0
        so = float(m.get("steer_dp", 1.0)) if m else 1.0
        if status == DISENGAGED:
            self._conf.update(-0.5)
        elif status == LAT_ONLY:
            self._conf.update(1 - so)
        elif status == LONG_ONLY:
            self._conf.update(1 - bk)
        else:
            self._conf.update((1 - bk) * (1 - so))
        c = self._conf.x
        r = 24
        y = (1 - c) * (SCREEN_H - 2 * r) + r
        if y - r > SCREEN_H:
            return
        if status == ENGAGED:
            if c > 0.5:
                top, bot = (0, 255, 204), (0, 255, 38)
            elif c > 0.2:
                top, bot = (255, 200, 0), (255, 115, 0)
            else:
                top, bot = (255, 0, 21), (255, 0, 89)
        elif status == LAT_ONLY:
            top = bot = LAT_ONLY_COLOR
        elif status == LONG_ONLY:
            top = bot = LONG_ONLY_COLOR
        elif status == OVERRIDE:
            top, bot = (255, 255, 255), (82, 82, 82)
        else:
            top, bot = (50, 50, 50), (13, 13, 13)
        ball = self._ball_cache.get((top, bot))
        if ball is None:
            R = r * self.S
            n = int(math.ceil(2 * R)) + 2
            ys, xs = np.mgrid[0:n, 0:n].astype(np.float32) + 0.5
            ctr = n / 2
            d = np.sqrt((xs - ctr) ** 2 + (ys - ctr) ** 2)
            alpha = np.clip(R - d + 0.5, 0, 1)
            k = np.clip((ys[:, :1] - (ctr - R)) / (2 * R), 0, 1)
            rgba = np.empty((n, n, 4), np.uint8)
            for ch in range(3):
                rgba[..., 2 - ch] = np.broadcast_to(top[ch] + (bot[ch] - top[ch]) * k, (n, n)).astype(np.uint8)
            rgba[..., 3] = (alpha * 255).astype(np.uint8)
            ball = pygame.image.frombuffer(rgba.tobytes(), (n, n), "BGRA").copy()
            self._ball_cache[(top, bot)] = ball
        cx = SCREEN_W - r
        out.blit(ball, ball.get_rect(center=(int(round(cx * self.S)), int(round(y * self.S)))))
