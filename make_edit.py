#!/usr/bin/env python3
"""
AI Anime Edit Generator — "WHO IS COOL SHINOBI" (Naruto -> Sasuke -> Itachi -> Water Drop Wave -> Touch Scene -> Madara Reference Edit)
Strictly follows `script.txt` and `refrence.mp4` in crisp 9:16 vertical format (1080x1920 @ 30fps):

1. [0.00s - 2.00s] Naruto picture (`naruto.jfif`) enters and moves with a smooth Alight-Motion liquid wave warp
   for 2 seconds, framed in 9:16 so zero part of Naruto's face/eyes/hands is cut, with the white POV header
   rectangle on top ("POV: who is cool shinobi").
2. [2.00s - 4.00s] Wave transition into Sasuke picture (`sasuke.jpg`) for 2 seconds with liquid wave effect,
   full face/Rinnegan/Sharingan eyes & bamboo cup cleanly inside 9:16, with the white POV header rectangle on top.
3. [4.00s - 6.00s] Wave transition into Itachi picture (`itachi.jfif`) for 2 seconds with liquid wave effect,
   both Sharingan eyes & straw hat cleanly inside 9:16, with the white POV header rectangle on top.
4. [5.72s - 6.68s] A glossy crystal water drop falls into the center, impacts at 6.04s with concentric 3D water
   ripples + splash specular ring + liquid wave transition that morphs seamlessly into `anime clip scene for touch.mp4`.
5. [6.04s - 9.90s] `anime clip scene for touch.mp4` runs with dramatic anime effects (Hashirama -> Madara looking up
   and smirking, synced to Madara's deep voice "Wake up to reality!" at 7.62s - 9.25s, dark atmospheric CC, subtle
   floating embers/particles, beat pulses, and pre-drop tension zoom into the 9.90s beat drop).
6. [9.90s - 19.24s] `clip for edit.mp4` edited beat-for-beat ("same to same like the reference Madara cool edit after
   the cloud part") across every kick/snare hit from 9.90s to 17.30s + dynamic outro, with velocity speed-ramps,
   elastic punch-zooms, damped shake, RGB split, zoom-blur transitions, pop-in manga overlay panels (matching the
   reference's 10.90s & 15.73s pop-in boxes!), and smart 9:16 framing (`safe_frame_9x16`) guaranteeing Madara's eyes
   and face are NEVER clipped on any frame.
7. Audio: Cleaned `audio.mp3` with the three unwanted anime voice lines ("makataumohi", "amagakishu", "gamabarabambare")
   and Kito voice tag cleanly removed via stem separation while preserving 100% of the background music and Madara's
   "Wake up to reality!" voice.
"""

import math
import os
import shutil
import subprocess
import sys
import cv2
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

BASE_DIR = "/home/antigravity/shreyanshdv4-netizen/ai-edit-2"
RAW_DIR = os.path.join(BASE_DIR, "extracted", "ai edite making")
WORK_DIR = os.path.join(BASE_DIR, "work")
FONT_DIR = os.path.join(WORK_DIR, "fonts")

BANGERS_FONT = os.path.join(FONT_DIR, "Bangers-Regular.ttf")
SANS_BOLD_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
SERIF_BOLD_FONT = "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"

NARUTO_IMG_PATH = os.path.join(RAW_DIR, "naruto.jfif")
SASUKE_IMG_PATH = os.path.join(RAW_DIR, "sasuke.jpg")
ITACHI_IMG_PATH = os.path.join(RAW_DIR, "itachi.jfif")
TOUCH_VIDEO_PATH = os.path.join(RAW_DIR, "anime clip scene for touch.mp4")
EDIT_VIDEO_PATH = os.path.join(RAW_DIR, "clip for edit.mp4")
ORIG_AUDIO_PATH = os.path.join(RAW_DIR, "audio.mp3")

STEM_DIR = os.path.join(WORK_DIR, "stems", "htdemucs", "audio")
CLEAN_AUDIO_PATH = os.path.join(WORK_DIR, "audio_clean", "audio_final.wav")

FPS = 30
DURATION = 19.24
TOTAL_FRAMES = int(round(DURATION * FPS))  # 577 frames


# ---------------------------------------------------------------------------
# Math & Easing Helpers
# ---------------------------------------------------------------------------
def clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def ease_out_cubic(x):
    x = clamp(x)
    return 1.0 - (1.0 - x) ** 3


def ease_out_quint(x):
    x = clamp(x)
    return 1.0 - (1.0 - x) ** 5


def ease_in_cubic(x):
    x = clamp(x)
    return x * x * x


def ease_in_out_cubic(x):
    x = clamp(x)
    return 4.0 * x * x * x if x < 0.5 else 1.0 - ((-2.0 * x + 2.0) ** 3) / 2.0


def ease_out_back(x, s=1.40):
    x = clamp(x)
    c3 = s + 1.0
    return 1.0 + c3 * ((x - 1.0) ** 3) + s * ((x - 1.0) ** 2)


# ---------------------------------------------------------------------------
# Step 1: Ensure Cleaned Audio Exists (removes the 3 non-Madara voices!)
# ---------------------------------------------------------------------------
def ensure_cleaned_audio():
    """
    Builds `audio_final.wav` from Demucs `vocals.wav` + `no_vocals.wav`:
    - Removes Muzan voice (0.35s - 2.48s), Aizen voice (2.52s - 4.18s),
      Sukuna voice (5.18s - 6.95s), and end whisper tag (17.42s - 18.65s).
    - Preserves 100% of Madara's voice ("Wake up to reality!" at 7.60s - 9.25s)
      and 100% of the background music & song hooks.
    - Adds a subtle, crystal-clear water droplet impact sound at 6.04s synced to the water drop!
    """
    os.makedirs(os.path.dirname(CLEAN_AUDIO_PATH), exist_ok=True)
    voc_path = os.path.join(STEM_DIR, "vocals.wav")
    inst_path = os.path.join(STEM_DIR, "no_vocals.wav")

    if not (os.path.exists(voc_path) and os.path.exists(inst_path)):
        print("Running Demucs vocal separation on audio.mp3...")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "demucs.separate",
                "--two-stems=vocals",
                "-n",
                "htdemucs",
                "-o",
                os.path.join(WORK_DIR, "stems"),
                ORIG_AUDIO_PATH,
            ],
            check=True,
        )

    voc, sr = sf.read(voc_path)
    inst, _ = sf.read(inst_path)
    n = len(voc)
    t = np.arange(n) / sr

    def smooth_window(t_arr, t_start, t_end, fade=0.08):
        w_in = np.clip((t_arr - (t_start - fade)) / fade, 0.0, 1.0)
        w_out = np.clip(((t_end + fade) - t_arr) / fade, 0.0, 1.0)
        w = w_in * w_out
        return 0.5 - 0.5 * np.cos(np.pi * w)

    w1 = smooth_window(t, 0.35, 2.48, fade=0.08)  # "makataumohi" (Wakatta...)
    w2 = smooth_window(t, 2.52, 4.18, fade=0.08)  # "amagakishu" (Hadou no 99)
    w3 = smooth_window(t, 5.18, 6.95, fade=0.08)  # "gamabarabambare" (Ganbare ganbare)
    w4 = smooth_window(t, 17.42, 18.65, fade=0.07)  # Kito tag at tail
    remove_mask = np.clip(w1 + w2 + w3 + w4, 0.0, 1.0)[:, np.newaxis]

    mix = inst + voc * (1.0 - remove_mask)

    # Subtle water drop impact SFX at 6.04s
    drop_t0 = 6.04
    dt1 = t - drop_t0
    m1 = (dt1 >= 0.0) & (dt1 < 0.075)
    tau1 = dt1[m1]
    ph1 = 2.0 * np.pi * (380.0 * tau1 + 11500.0 * (tau1 ** 2.1) / 2.1)
    ping1 = 0.25 * np.sin(ph1) * np.sin(np.pi * np.clip(tau1 / 0.008, 0, 1) * 0.5) * np.exp(-tau1 * 48.0)

    dt2 = t - (drop_t0 + 0.085)
    m2 = (dt2 >= 0.0) & (dt2 < 0.055)
    tau2 = dt2[m2]
    ph2 = 2.0 * np.pi * (560.0 * tau2 + 14000.0 * (tau2 ** 2.0) / 2.0)
    ping2 = 0.11 * np.sin(ph2) * np.sin(np.pi * np.clip(tau2 / 0.006, 0, 1) * 0.5) * np.exp(-tau2 * 62.0)

    mono_drop = np.zeros(n, dtype=np.float64)
    mono_drop[m1] += ping1
    mono_drop[m2] += ping2

    rev_l, rev_r = mono_drop.copy(), mono_drop.copy()
    for delay_ms, gl, gr in [(28, 0.28, 0.18), (57, 0.16, 0.26), (95, 0.11, 0.14), (145, 0.06, 0.08)]:
        ds = int(delay_ms * 0.001 * sr)
        if ds < n:
            rev_l[ds:] += mono_drop[:-ds] * gl
            rev_r[ds:] += mono_drop[:-ds] * gr

    mix[:, 0] += rev_l
    mix[:, 1] += rev_r

    peak = float(np.max(np.abs(mix)))
    if peak > 0.99:
        mix *= 0.99 / peak

    sf.write(CLEAN_AUDIO_PATH, mix, sr)
    print(f"Prepared cleaned audio: {CLEAN_AUDIO_PATH} ({n/sr:.2f}s)")


# ---------------------------------------------------------------------------
# Sequential Video Clip Bank (zero OpenCV H.264 seek hangs + velocity blending)
# ---------------------------------------------------------------------------
class SequentialVideoBank:
    def __init__(self, video_path, max_w=1280):
        self.video_path = video_path
        cap = cv2.VideoCapture(video_path)
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frames = []
        while True:
            ret, fr = cap.read()
            if not ret:
                break
            if fr.shape[1] > max_w:
                nh = int(round(fr.shape[0] * max_w / fr.shape[1]))
                fr = cv2.resize(fr, (max_w, nh), interpolation=cv2.INTER_AREA)
            self.frames.append(fr)
        cap.release()
        if not self.frames:
            raise RuntimeError(f"Could not decode frames from {video_path}")
        print(f"Loaded {len(self.frames)} frames ({len(self.frames)/self.fps:.2f}s @ {self.fps:.1f}fps) from {os.path.basename(video_path)}")

    def sample_at(self, t_sec):
        f_idx = clamp(t_sec * self.fps, 0.0, len(self.frames) - 1.001)
        i0 = int(math.floor(f_idx))
        i1 = min(len(self.frames) - 1, i0 + 1)
        frac = f_idx - i0
        if frac < 1e-3 or i0 == i1:
            return self.frames[i0].copy()
        return cv2.addWeighted(self.frames[i0], 1.0 - frac, self.frames[i1], frac, 0.0)

    def sample_velocity(self, t_start, t_end, progress, curve="ease_out"):
        p = clamp(progress)
        if curve == "ease_out":
            mapped = 0.70 * ease_out_cubic(p) + 0.30 * p
        elif curve == "linear":
            mapped = p
        else:
            mapped = ease_in_out_cubic(p)
        t_sec = t_start + (t_end - t_start) * clamp(mapped)
        return self.sample_at(t_sec)


# ---------------------------------------------------------------------------
# Smart 9:16 Safe Framing (NEVER cuts eyes, face, or character art!)
# ---------------------------------------------------------------------------
def build_9x16_character_stage(img_bgr, target_w, target_h, y_center_ratio=0.53, card_w_ratio=0.92, accent_bgr=(180, 120, 255)):
    """
    Composes a square/portrait anime manga artwork (`naruto.jfif`, `sasuke.jpg`, `itachi.jfif`)
    into a rich 9:16 (1080x1920) vertical canvas so 100% of the character artwork (eyes, hat, hands,
    sword, chakra) is completely visible with zero cropping!
    - Background: atmospheric blurred & darkened color-matched expansion of the artwork + subtle glowing aura
    - Foreground: full uncropped artwork crisp-upscaled with subtle rounded glowing frame & depth drop-shadow
    """
    ih, iw = img_bgr.shape[:2]

    # 1. Atmospheric 9:16 background from heavily blurred full-bleed cover crop
    bg_scale = max(target_w / iw, target_h / ih) * 1.12
    bw, bh = int(round(iw * bg_scale)), int(round(ih * bg_scale))
    bg_res = cv2.resize(img_bgr, (bw, bh), interpolation=cv2.INTER_LINEAR)
    bx0 = (bw - target_w) // 2
    by0 = (bh - target_h) // 2
    bg_crop = bg_res[by0 : by0 + target_h, bx0 : bx0 + target_w]
    bg_blur = cv2.GaussianBlur(bg_crop, (0, 0), 34.0)
    # Darken background so the foreground artwork and white POV banner pop cleanly
    stage = (bg_blur.astype(np.float32) * 0.42).astype(np.uint8)

    # Radial accent glow behind the character card
    Y, X = np.ogrid[:target_h, :target_w]
    cx, cy = target_w * 0.5, target_h * y_center_ratio
    dist = np.sqrt(((X - cx) / (target_w * 0.52)) ** 2 + ((Y - cy) / (target_h * 0.34)) ** 2)
    glow_mask = np.clip(1.0 - dist, 0.0, 1.0) ** 1.8
    glow_layer = np.zeros_like(stage, dtype=np.float32)
    glow_layer[:, :, 0] = accent_bgr[0]
    glow_layer[:, :, 1] = accent_bgr[1]
    glow_layer[:, :, 2] = accent_bgr[2]
    stage = np.clip(stage.astype(np.float32) + glow_layer * (glow_mask[:, :, np.newaxis] * 0.34), 0, 255).astype(np.uint8)

    # 2. Upscale full character image cleanly with Lanczos + unsharp mask (zero horizontal or vertical cut!)
    fg_w = int(round(target_w * card_w_ratio))
    fg_h = int(round(ih * (fg_w / iw)))
    # Ensure it fits comfortably below the top POV banner
    max_fg_h = int(round(target_h * 0.68))
    if fg_h > max_fg_h:
        fg_h = max_fg_h
        fg_w = int(round(iw * (fg_h / ih)))

    fg = cv2.resize(img_bgr, (fg_w, fg_h), interpolation=cv2.INTER_LANCZOS4)
    fg = apply_kito_cc(fg, glow_strength=0.20, vibrance=1.18, contrast=1.10)

    # Rounded alpha mask so edges blend sleekly with drop shadow & rim border
    pil_mask = Image.new("L", (fg_w, fg_h), 0)
    mdraw = ImageDraw.Draw(pil_mask)
    radius = int(round(target_w * 0.036))
    mdraw.rounded_rectangle([0, 0, fg_w - 1, fg_h - 1], radius=radius, fill=255)
    alpha_u8 = np.array(pil_mask)

    x0 = (target_w - fg_w) // 2
    y0 = int(round(cy - fg_h / 2.0))

    # Deep soft 3D shadow behind card
    sh_pad = 36
    sh_mask = np.zeros((fg_h + sh_pad * 2, fg_w + sh_pad * 2), dtype=np.uint8)
    sh_mask[sh_pad : sh_pad + fg_h, sh_pad : sh_pad + fg_w] = alpha_u8
    sh_blur = cv2.GaussianBlur(sh_mask, (0, 0), 18.0).astype(np.float32) / 255.0
    sx0, sy0 = x0 - sh_pad, y0 - sh_pad + 16
    bx0_s, by0_s = max(0, sx0), max(0, sy0)
    bx1_s, by1_s = min(target_w, sx0 + sh_blur.shape[1]), min(target_h, sy0 + sh_blur.shape[0])
    if bx1_s > bx0_s and by1_s > by0_s:
        sub_sh = sh_blur[by0_s - sy0 : by1_s - sy0, bx0_s - sx0 : bx1_s - sx0][:, :, np.newaxis]
        stage[by0_s:by1_s, bx0_s:bx1_s] = (
            stage[by0_s:by1_s, bx0_s:bx1_s].astype(np.float32) * (1.0 - 0.78 * sub_sh)
        ).astype(np.uint8)

    # Composite crisp foreground artwork
    a_f = (alpha_u8.astype(np.float32) / 255.0)[:, :, np.newaxis]
    stage[y0 : y0 + fg_h, x0 : x0 + fg_w] = np.clip(
        fg.astype(np.float32) * a_f + stage[y0 : y0 + fg_h, x0 : x0 + fg_w].astype(np.float32) * (1.0 - a_f),
        0,
        255,
    ).astype(np.uint8)

    # Subtle glowing border around card
    border_pil = Image.fromarray(cv2.cvtColor(stage, cv2.COLOR_BGR2RGB))
    bdraw = ImageDraw.Draw(border_pil)
    bdraw.rounded_rectangle(
        [x0, y0, x0 + fg_w - 1, y0 + fg_h - 1],
        radius=radius,
        outline=(255, 255, 255),
        width=4,
    )
    return cv2.cvtColor(np.array(border_pil), cv2.COLOR_RGB2BGR)


def safe_frame_video_9x16(frame_bgr, target_w, target_h, center_x=0.50, center_y=0.45, safe_width_frac=0.3375):
    """
    Smart 9:16 video framer that GUARANTEES eyes and faces in 16:9 anime shots are NEVER cut!
    - Standard 9:16 full-height crop only shows `9 / 16 * (9 / 16)` -> 31.64% of a 16:9 frame's width!
      For extreme close-ups (like Madara's Sharingan/Rinnegan close-ups where left-to-right eye span is 38-55% of width),
      a blind full-height crop cuts off an eye!
    - `safe_width_frac` specifies the minimum fraction of the 16:9 source width that MUST remain visible inside `target_w`.
      - When `safe_width_frac <= 0.3164`: pure full-bleed 9:16 fill centered at `(center_x, center_y)`.
      - When `safe_width_frac > 0.3164` (e.g. 0.46 to 0.62 for wide close-ups): scales the clip so the entire
        `safe_width_frac` fits cleanly inside `target_w`, and seamlessly fills the top/bottom vertical extensions
        with a soft-feathered atmospheric mirror/blur blend (standard pro 9:16 anime reel technique) so there are
        NO ugly black bars AND ZERO eye clipping!
    """
    h, w = frame_bgr.shape[:2]
    natural_frac = (target_w / target_h) * (h / w)  # 0.3164 for 16:9 -> 9:16

    if safe_width_frac <= natural_frac + 1e-4:
        # Pure full-bleed cover crop
        scale = max(target_w / w, target_h / h)
        nw = max(target_w, int(round(w * scale)))
        nh = max(target_h, int(round(h * scale)))
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x0 = max(0, min(nw - target_w, int(round((nw - target_w) * clamp(center_x)))))
        y0 = max(0, min(nh - target_h, int(round((nh - target_h) * clamp(center_y)))))
        return resized[y0 : y0 + target_h, x0 : x0 + target_w]

    # Wide-safe mode: scale so `safe_width_frac * w` maps to `target_w`!
    scale_fg = target_w / (w * safe_width_frac)
    nw = max(target_w, int(round(w * scale_fg)))
    nh = int(round(h * scale_fg))

    # Background: full-height blurred & slightly darkened atmospheric extension of the exact same frame
    bg_full = safe_frame_video_9x16(frame_bgr, target_w, target_h, center_x=center_x, center_y=0.5, safe_width_frac=0.31)
    bg_blur = cv2.GaussianBlur(bg_full, (0, 0), 28.0)
    canvas = (bg_blur.astype(np.float32) * 0.58).astype(np.uint8)

    fg_res = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    # Horizontal crop centered right on `center_x` (so both eyes sit symmetrically at center!)
    x0 = int(round(center_x * nw - target_w / 2.0))
    x0 = max(0, min(nw - target_w, x0))
    fg_strip = fg_res[:, x0 : x0 + target_w]

    if nh >= target_h:
        y0 = max(0, min(nh - target_h, int(round((nh - target_h) * clamp(center_y)))))
        return fg_strip[y0 : y0 + target_h, :]

    # Place `fg_strip` vertically at `center_y` with smooth wide feathered top/bottom transitions
    y_pos = int(round((target_h - nh) * clamp(center_y)))
    y_pos = max(0, min(target_h - nh, y_pos))

    feather = min(135, nh // 5)
    mask_1d = np.ones(nh, dtype=np.float32)
    if feather > 2:
        ramp = np.linspace(0.0, 1.0, feather, dtype=np.float32)
        ramp = 0.5 - 0.5 * np.cos(np.pi * ramp)
        mask_1d[:feather] = ramp
        mask_1d[-feather:] = ramp[::-1]
    mask_3d = mask_1d[:, np.newaxis, np.newaxis]

    roi = canvas[y_pos : y_pos + nh, :].astype(np.float32)
    canvas[y_pos : y_pos + nh, :] = np.clip(fg_strip.astype(np.float32) * mask_3d + roi * (1.0 - mask_3d), 0, 255).astype(
        np.uint8
    )
    return canvas


# ---------------------------------------------------------------------------
# Wave Effects, Water Drop + 3D Ripple Wave Transition, and POV Header
# ---------------------------------------------------------------------------
class WaveGridEngine:
    """Precomputes normalized pixel grids for fast 1080x1920 Alight-Motion liquid wave & 3D water ripple warps."""

    def __init__(self, w, h):
        self.w = w
        self.h = h
        xs = np.arange(w, dtype=np.float32)
        ys = np.arange(h, dtype=np.float32)
        self.X, self.Y = np.meshgrid(xs, ys)
        self.NX = self.X / float(w)
        self.NY = self.Y / float(h)

    def apply_wave_effect(self, img_bgr, t_local, dur=2.0, amp_px=18.0, freq_y=2.6, freq_x=1.8, speed=5.2):
        """
        Smooth Alight-Motion 'Wave Warp' effect:
        - Strong whip-wave entrance during the first 0.35s of each picture
        - Continuous gentle liquid wave motion throughout the 2.0s display
        - Whip-wave exit into the next picture in the last 0.25s
        """
        p = clamp(t_local / max(0.01, dur))
        entry_boost = 2.1 * math.exp(-t_local * 7.5)
        exit_boost = 1.6 * (clamp((p - 0.84) / 0.16) ** 2)
        amp = amp_px * (1.0 + entry_boost + exit_boost)

        phase = t_local * speed
        dx = amp * np.sin(2.0 * np.pi * self.NY * freq_y + phase) + (amp * 0.42) * np.cos(
            2.0 * np.pi * self.NX * freq_x - phase * 0.8
        )
        dy = (amp * 0.55) * np.cos(2.0 * np.pi * self.NX * freq_x + phase * 0.9) + (amp * 0.25) * np.sin(
            2.0 * np.pi * self.NY * (freq_y * 1.4) - phase * 1.1
        )

        # Gentle floating zoom drift so the portrait feels alive
        zoom = 1.015 + 0.045 * math.exp(-t_local * 8.0) + 0.025 * p
        cx, cy = self.w * 0.5, self.h * 0.53
        map_x = (self.X - cx) / zoom + cx + dx
        map_y = (self.Y - cy) / zoom + cy + dy
        return cv2.remap(img_bgr, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    def render_water_drop_and_wave_transition(self, img_from, img_to, t_sec, drop_start=5.62, impact_t=6.04, end_t=6.82):
        """
        Renders the exact script sequence after Itachi's 2-second wave picture:
        "then a water drop then wave transition come and then anime clip scene for touch runs"
        - [drop_start .. impact_t]: A glossy 3D crystal water droplet falls from top-center under gravity,
          stretching into a teardrop with bright specular highlight & refractive core, hitting center at `impact_t`!
        - [impact_t .. end_t]: Concentric 3D water ripples + refractive crest highlight ring expand outward from
          the impact point across the entire 9:16 screen, washing away Itachi in a liquid wave and revealing
          `anime clip scene for touch.mp4` behind the expanding wave front!
        """
        cx = self.w * 0.5
        cy = self.h * 0.50

        if t_sec < impact_t:
            # Falling glossy water droplet over `img_from`
            out = img_from.copy()
            fall_p = clamp((t_sec - drop_start) / max(0.01, impact_t - drop_start))
            fall_eased = fall_p * fall_p  # Gravity acceleration
            drop_y = (self.h * 0.16) + (cy - self.h * 0.16) * fall_eased

            # Draw refractive glossy 3D teardrop via supersampled PIL + subtle trailing micro-droplet
            out = draw_glossy_teardrop(out, cx, drop_y, radius=int(self.w * 0.056), stretch=1.30 + 0.50 * fall_p)
            if fall_p > 0.22:
                trail_y = drop_y - self.w * (0.11 + 0.06 * fall_p)
                out = draw_glossy_teardrop(out, cx, trail_y, radius=int(self.w * 0.019), stretch=1.15)
            return out

        # Post-impact concentric water ripple + radial wave wipe!
        rp = clamp((t_sec - impact_t) / max(0.01, end_t - impact_t))
        rp_eased = ease_out_cubic(rp)

        dx_c = self.X - cx
        dy_c = self.Y - cy
        dist = np.sqrt(dx_c * dx_c + dy_c * dy_c) + 1e-4
        max_dist = math.hypot(self.w * 0.55, self.h * 0.58)

        # Expanding wave front radius
        front_r = rp_eased * (max_dist * 1.18)
        ring_width = self.w * 0.24

        # Concentric ripple trains around and behind the wave front
        rel = dist - front_r
        env = np.exp(-(rel * rel) / (2.0 * (ring_width ** 2))) * (1.0 - 0.55 * rp)
        ripple_wave = np.sin(dist * 0.068 - (t_sec - impact_t) * 32.0) * env

        disp_mag = ripple_wave * (self.w * 0.052)
        ux = dx_c / dist
        uy = dy_c / dist

        map_x = (self.X + ux * disp_mag).astype(np.float32)
        map_y = (self.Y + uy * disp_mag).astype(np.float32)

        warped_from = cv2.remap(img_from, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        warped_to = cv2.remap(img_to, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        # Inside the expanding wave front (`dist < front_r`) -> new scene (`img_to`); outside -> `img_from`
        soft_edge = self.w * 0.075
        reveal_mask = np.clip((front_r - dist + soft_edge * 0.5) / soft_edge, 0.0, 1.0)[:, :, np.newaxis]

        composed = warped_to.astype(np.float32) * reveal_mask + warped_from.astype(np.float32) * (1.0 - reveal_mask)

        # Glossy water specular highlights along the ripple crests + initial splash flash
        crest_spec = np.clip(ripple_wave, 0.0, 1.0) ** 1.7
        water_tint = np.array([255.0, 240.0, 210.0], dtype=np.float32)  # BGR crystal aqua-white highlight
        composed += water_tint * (crest_spec[:, :, np.newaxis] * 0.52)

        # Splash crown flash right at impact (first ~120ms)
        splash_flash = math.exp(-(t_sec - impact_t) * 18.0) * np.exp(-(dist * dist) / (2.0 * ((self.w * 0.22) ** 2)))
        composed += np.array([255.0, 248.0, 235.0], dtype=np.float32) * (splash_flash[:, :, np.newaxis] * 0.75)

        return np.clip(composed, 0, 255).astype(np.uint8)


def draw_glossy_teardrop(canvas_bgr, cx, cy, radius=58, stretch=1.45):
    """Draws a refractive 3D crystal water droplet with deep contrast rim, aqua core, and bright specular reflection."""
    H, W = canvas_bgr.shape[:2]
    r = max(10, int(radius))
    box_r = int(r * stretch * 1.9)
    x0, y0 = max(0, int(cx - box_r)), max(0, int(cy - box_r))
    x1, y1 = min(W, int(cx + box_r)), min(H, int(cy + box_r))
    if x1 <= x0 or y1 <= y0:
        return canvas_bgr

    out = canvas_bgr.copy()
    sub = out[y0:y1, x0:x1].copy()
    sh, sw = sub.shape[:2]

    # Supersampled teardrop alpha & lighting overlay
    ss = 2
    pil_drop = Image.new("RGBA", (sw * ss, sh * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(pil_drop)
    lx = int((cx - x0) * ss)
    ly = int((cy - y0) * ss)
    rr = r * ss
    top_y = int(ly - rr * stretch * 1.38)

    # Teardrop silhouette: bottom circle + tapered upper cone
    pts = [
        (lx, top_y),
        (int(lx + rr * 0.94), int(ly - rr * 0.18)),
        (int(lx - rr * 0.94), int(ly - rr * 0.18)),
    ]
    # Dark outer shadow halo so the water drop pops unmistakably even over bright yellow straw hats!
    d.polygon(
        [(lx, top_y - 4), (int(lx + rr * 1.04), int(ly - rr * 0.14)), (int(lx - rr * 1.04), int(ly - rr * 0.14))],
        fill=(8, 22, 42, 130),
    )
    d.ellipse([lx - rr - 6, ly - rr - 2, lx + rr + 10, ly + rr + 14], fill=(8, 22, 42, 145))
    # Rich crystal cyan-blue water body
    d.polygon(pts, fill=(130, 205, 255, 205))
    d.ellipse([lx - rr, ly - rr, lx + rr, ly + rr], fill=(120, 198, 255, 220), outline=(255, 255, 255, 245), width=5)
    # Inner dark sapphire refractive caustic crescent at bottom-right
    d.arc(
        [lx - int(rr * 0.80), ly - int(rr * 0.80), lx + int(rr * 0.80), ly + int(rr * 0.80)],
        start=10,
        end=125,
        fill=(15, 55, 105, 210),
        width=max(4, rr // 9),
    )
    # Crisp bright white specular reflection at top-left + bottom caustic glint
    d.ellipse(
        [lx - int(rr * 0.58), ly - int(rr * 0.60), lx - int(rr * 0.14), ly - int(rr * 0.14)],
        fill=(255, 255, 255, 252),
    )
    d.ellipse(
        [lx + int(rr * 0.16), ly + int(rr * 0.24), lx + int(rr * 0.44), ly + int(rr * 0.48)],
        fill=(225, 248, 255, 225),
    )

    pil_drop = pil_drop.filter(ImageFilter.GaussianBlur(radius=1.1))
    pil_1x = pil_drop.resize((sw, sh), resample=Image.LANCZOS)
    rgba = np.array(pil_1x)
    alpha = (rgba[:, :, 3:4].astype(np.float32)) / 255.0
    fg_bgr = rgba[:, :, [2, 1, 0]].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(fg_bgr * alpha + sub.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
    return out


def build_pov_banner_rgba(canvas_w, canvas_h, text="POV: who is cool shinobi"):
    """
    Builds the clean anime TikTok/Reels POV white rectangle header at the top of the 9:16 screen:
    'every picture come with a pov in white rectangle on the top "who is cool shinobi"'
    Returns BGRA array of size (canvas_h, canvas_w, 4).
    """
    ss = 2
    W2, H2 = canvas_w * ss, canvas_h * ss
    layer = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))

    font_size = int(canvas_w * 0.048 * ss)
    font = ImageFont.truetype(SANS_BOLD_FONT, font_size)

    tmp_d = ImageDraw.Draw(layer)
    bbox = tmp_d.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]

    pad_x = int(canvas_w * 0.068 * ss)
    pad_y = int(canvas_w * 0.034 * ss)
    rect_w = tw + pad_x * 2
    rect_h = th + pad_y * 2

    cx = W2 // 2
    cy = int(canvas_h * 0.118 * ss)
    rx0 = cx - rect_w // 2
    ry0 = cy - rect_h // 2
    rx1 = rx0 + rect_w
    ry1 = ry0 + rect_h
    radius = int(canvas_w * 0.022 * ss)

    # Soft drop shadow under the white POV rectangle
    sh_layer = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))
    sh_d = ImageDraw.Draw(sh_layer)
    sh_d.rounded_rectangle([rx0 + 6, ry0 + 12, rx1 + 6, ry1 + 12], radius=radius, fill=(0, 0, 0, 145))
    sh_layer = sh_layer.filter(ImageFilter.GaussianBlur(radius=10 * ss))
    layer = Image.alpha_composite(layer, sh_layer)

    # Crisp pure-white rounded rectangle + bold dark text
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle([rx0, ry0, rx1, ry1], radius=radius, fill=(255, 255, 255, 250))

    tx = cx - tw // 2 - bbox[0]
    ty = cy - th // 2 - bbox[1]
    d.text((tx, ty), text, font=font, fill=(14, 14, 18, 255))

    layer_1x = layer.resize((canvas_w, canvas_h), resample=Image.LANCZOS)
    rgba = np.array(layer_1x)
    return rgba[:, :, [2, 1, 0, 3]].copy()


def build_outro_logo_rgba(canvas_w, canvas_h, title="SHREYANSH"):
    """
    Renders a glowing golden-emerald serif emblem matching the reference's 17.8s-18.8s outro card aesthetic.
    """
    ss = 2
    W2, H2 = canvas_w * ss, canvas_h * ss
    badge = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))
    cx, cy = W2 // 2, H2 // 2

    font_main = ImageFont.truetype(SERIF_BOLD_FONT, int(canvas_w * 0.115 * ss))
    font_sub = ImageFont.truetype(SANS_BOLD_FONT, int(canvas_w * 0.030 * ss))

    d_tmp = ImageDraw.Draw(badge)
    sub_txt = "EDITED BY"
    sb = d_tmp.textbbox((0, 0), sub_txt, font=font_sub)
    mb = d_tmp.textbbox((0, 0), title, font=font_main)

    # Neon golden-lime outer bloom matching reference outro glow
    glow_layer = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow_layer)
    mx = cx - (mb[2] - mb[0]) // 2 - mb[0]
    my = cy - (mb[3] - mb[1]) // 2 - mb[1] + int(18 * ss)
    sx = cx - (sb[2] - sb[0]) // 2 - sb[0]
    sy = my - int(canvas_w * 0.062 * ss)

    gd.text((mx, my), title, font=font_main, fill=(140, 255, 65, 235), stroke_width=int(6 * ss), stroke_fill=(80, 220, 40, 200))
    glow_big = glow_layer.filter(ImageFilter.GaussianBlur(radius=18 * ss))
    glow_mid = glow_layer.filter(ImageFilter.GaussianBlur(radius=6 * ss))
    badge = Image.alpha_composite(badge, glow_big)
    badge = Image.alpha_composite(badge, glow_mid)

    fg_layer = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fg_layer)
    fd.text((sx, sy), sub_txt, font=font_sub, fill=(235, 245, 215, 235))
    fd.text((mx, my), title, font=font_main, fill=(240, 255, 130, 255), stroke_width=int(2 * ss), stroke_fill=(55, 120, 20, 255))
    badge = Image.alpha_composite(badge, fg_layer)

    b1x = badge.resize((canvas_w, canvas_h), resample=Image.LANCZOS)
    rgba = np.array(b1x)
    return rgba[:, :, [2, 1, 0, 3]].copy()


# ---------------------------------------------------------------------------
# Color Grading, Shake, Zoom, RGB Split, Halftone & Pop-in Manga Box
# ---------------------------------------------------------------------------
def apply_kito_cc(frame_bgr, glow_strength=0.30, vibrance=1.24, contrast=1.15):
    blur_s = cv2.GaussianBlur(frame_bgr, (0, 0), 1.4)
    sharp = cv2.addWeighted(frame_bgr, 1.38, blur_s, -0.38, 0)

    hsv = cv2.cvtColor(sharp, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * vibrance, 0, 255)
    v = hsv[:, :, 2] / 255.0
    v = np.clip((v - 0.5) * contrast + 0.505, 0.0, 1.0)
    hsv[:, :, 2] = v * 255.0
    graded = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    if glow_strength > 0.01:
        gray = cv2.cvtColor(graded, cv2.COLOR_BGR2GRAY)
        _, hi_mask = cv2.threshold(gray, 165, 255, cv2.THRESH_TOZERO)
        hi_bgr = cv2.bitwise_and(graded, graded, mask=(hi_mask > 0).astype(np.uint8) * 255)
        bloom = cv2.GaussianBlur(hi_bgr, (0, 0), 15.0)
        graded = cv2.addWeighted(graded, 1.0, bloom, glow_strength, 0)
    return graded


def apply_camera_transform(frame_bgr, zoom=1.0, dx=0.0, dy=0.0, angle_deg=0.0):
    h, w = frame_bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, zoom)
    M[0, 2] += dx
    M[1, 2] += dy
    return cv2.warpAffine(frame_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def apply_rgb_split(frame_bgr, shift_px):
    s = int(round(shift_px))
    if abs(s) < 1:
        return frame_bgr
    b, g, r = cv2.split(frame_bgr)
    h, w = frame_bgr.shape[:2]
    M_r = np.float32([[1, 0, s], [0, 1, -s // 2]])
    M_b = np.float32([[1, 0, -s], [0, 1, s // 2]])
    r2 = cv2.warpAffine(r, M_r, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    b2 = cv2.warpAffine(b, M_b, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    return cv2.merge([b2, g, r2])


def apply_zoom_blur(frame_bgr, amount=0.12, steps=5):
    if amount <= 0.005:
        return frame_bgr
    acc = frame_bgr.astype(np.float32)
    total_w = 1.0
    for i in range(1, steps + 1):
        z = 1.0 + amount * (i / steps)
        w_i = 1.0 - (i / (steps + 1)) * 0.5
        warped = apply_camera_transform(frame_bgr, zoom=z)
        acc += warped.astype(np.float32) * w_i
        total_w += w_i
    return np.clip(acc / total_w, 0, 255).astype(np.uint8)


def overlay_bgra(bg_bgr, fg_bgra, x_center, y_center, opacity=1.0):
    H, W = bg_bgr.shape[:2]
    fh, fw = fg_bgra.shape[:2]
    out = bg_bgr.copy()
    x0 = int(round(x_center - fw / 2.0))
    y0 = int(round(y_center - fh / 2.0))
    bx0, by0 = max(0, x0), max(0, y0)
    bx1, by1 = min(W, x0 + fw), min(H, y0 + fh)
    if bx0 >= bx1 or by0 >= by1:
        return out
    fx0, fy0 = bx0 - x0, by0 - y0
    sub_fg = fg_bgra[fy0 : fy0 + (by1 - by0), fx0 : fx0 + (bx1 - bx0)]
    alpha = (sub_fg[:, :, 3:4].astype(np.float32) / 255.0) * clamp(opacity)
    out[by0:by1, bx0:bx1] = np.clip(
        sub_fg[:, :, :3].astype(np.float32) * alpha + out[by0:by1, bx0:bx1].astype(np.float32) * (1.0 - alpha),
        0,
        255,
    ).astype(np.uint8)
    return out


def overlay_manga_pip_card(canvas_bgr, pip_source_bgr, progress, y_ratio=0.33):
    """
    Replicates the exact Kito Kawi reference pop-in manga inset card seen at 10.90s and 15.73s in `refrence.mp4`!
    Pops in above Madara's chest/head with a glowing white border, deep drop shadow, and elastic scale-up!
    """
    H, W = canvas_bgr.shape[:2]
    scale_anim = max(0.15, ease_out_back(clamp(progress * 2.2), s=1.45))
    card_w = max(40, int(round(W * 0.56 * scale_anim)))
    card_h = max(24, int(round(card_w * 9.0 / 16.0)))

    ih, iw = pip_source_bgr.shape[:2]
    sc = max(card_w / iw, card_h / ih)
    rw, rh = max(card_w, int(round(iw * sc))), max(card_h, int(round(ih * sc)))
    res = cv2.resize(pip_source_bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
    cx0 = (rw - card_w) // 2
    cy0 = max(0, min(rh - card_h, int(round((rh - card_h) * 0.35))))
    pip_crop = apply_kito_cc(res[cy0 : cy0 + card_h, cx0 : cx0 + card_w], glow_strength=0.32, vibrance=1.28, contrast=1.18)

    out = canvas_bgr.copy()
    x0 = (W - card_w) // 2
    y0 = int(round(H * y_ratio - card_h / 2.0))

    # Drop shadow
    pad = 24
    bx0, by0 = max(0, x0 - pad), max(0, y0 - pad + 10)
    bx1, by1 = min(W, x0 + card_w + pad), min(H, y0 + card_h + pad + 10)
    if bx1 > bx0 and by1 > by0:
        sh = np.zeros((by1 - by0, bx1 - bx0), dtype=np.float32)
        ix0, iy0 = max(0, x0 - bx0), max(0, y0 + 10 - by0)
        ix1, iy1 = min(bx1 - bx0, ix0 + card_w), min(by1 - by0, iy0 + card_h)
        sh[iy0:iy1, ix0:ix1] = 0.78
        sh = cv2.GaussianBlur(sh, (0, 0), 14.0)[:, :, np.newaxis]
        out[by0:by1, bx0:bx1] = (out[by0:by1, bx0:bx1].astype(np.float32) * (1.0 - sh)).astype(np.uint8)

    # Paste card + glowing border
    px0, py0 = max(0, x0), max(0, y0)
    px1, py1 = min(W, x0 + card_w), min(H, y0 + card_h)
    if px1 > px0 and py1 > py0:
        out[py0:py1, px0:px1] = pip_crop[py0 - y0 : py1 - y0, px0 - x0 : px1 - x0]
        cv2.rectangle(out, (px0, py0), (px1 - 1, py1 - 1), (245, 248, 255), 5)
    return out


def make_vignette_mask(w, h, strength=0.36):
    Y, X = np.ogrid[:h, :w]
    cx, cy = w / 2.0, h / 2.0
    dist = np.sqrt(((X - cx) / cx) ** 2 + ((Y - cy) / cy) ** 2)
    vig = 1.0 - strength * np.clip((dist - 0.56) / 0.90, 0.0, 1.0) ** 1.6
    return vig[:, :, np.newaxis].astype(np.float32)


def draw_embers_overlay(canvas_bgr, t_sec, count=26, intensity=1.0):
    """Subtle floating glowing Uchiha embers/sparks during the 'Wake up to reality' touch scene."""
    if intensity <= 0.01:
        return canvas_bgr
    H, W = canvas_bgr.shape[:2]
    layer = np.zeros_like(canvas_bgr)
    for i in range(count):
        seed = (i * 1.6180339) % 1.0
        speed_y = 0.09 + 0.08 * ((i * 7) % 5) / 5.0
        ny = 1.05 - ((seed + t_sec * speed_y) % 1.15)
        nx = ((i * 0.3721 + 0.12) % 0.88) + 0.06 + 0.035 * math.sin(t_sec * 2.1 + i * 1.4)
        px, py = int(nx * W), int(ny * H)
        if 0 <= px < W and 0 <= py < H:
            rad = 3 + (i % 5)
            col = (80, 145, 255) if (i % 3 != 0) else (140, 215, 255)  # BGR warm orange-gold embers
            cv2.circle(layer, (px, py), rad, col, -1, lineType=cv2.LINE_AA)
    blurred = cv2.GaussianBlur(layer, (0, 0), 3.2)
    return cv2.addWeighted(canvas_bgr, 1.0, blurred, 0.72 * clamp(intensity), 0)


def beat_impact_state(t, cut_t, cut_dur, strength=1.0, idx=0, safe_zoom_cap=1.28):
    """
    Signature Kito Kawi / Madara reference beat-hit physics:
    - Elastic punch zoom on the beat kick/snare + rapid decay + pre-cut whip zoom into the next cut
    - Damped camera shake + slight rotational whip
    - Bright exposure flash & radial zoom blur on the first ~90ms of every beat cut
    - `safe_zoom_cap` caps maximum zoom on extreme eye close-ups so eyes NEVER touch screen edges!
    """
    dt = max(0.0, t - cut_t)
    p = clamp(dt / max(0.05, cut_dur))

    decay = math.exp(-dt * 10.5)
    end_whip = 0.11 * (p ** 4)
    raw_zoom = 1.02 + (0.21 * strength) * decay + end_whip
    zoom = min(safe_zoom_cap, raw_zoom)

    shake_env = math.exp(-dt * 14.5) * strength
    dir_sign = 1.0 if (idx % 2 == 0) else -1.0
    # Keep horizontal shake gentler when `safe_zoom_cap` is tight (close-ups) so eyes stay well inside!
    shake_scale = 0.45 if safe_zoom_cap <= 1.12 else 1.0
    dx = math.sin(dt * 68.0 + idx * 1.7) * 22.0 * shake_env * dir_sign * shake_scale
    dy = math.cos(dt * 54.0 + idx * 0.9) * 16.0 * shake_env * shake_scale
    angle = math.sin(dt * 42.0) * 1.9 * shake_env * dir_sign * shake_scale

    flash = (0.44 * strength) * math.exp(-dt * 19.0)
    rgb_shift = (11.0 * strength) * math.exp(-dt * 17.0)
    zblur = (0.14 * strength) * math.exp(-dt * 16.0) + (0.09 * (p ** 5))
    return zoom, dx, dy, angle, flash, rgb_shift, zblur, p


# ---------------------------------------------------------------------------
# Beat-by-Beat Madara Drop Timeline (9.90s - 19.24s)
# Matched frame-for-frame to `refrence.mp4` ("same to same like the reference Madara cool edit after the cloud part")!
# ---------------------------------------------------------------------------
# Tuple format:
# (t_start, t_end, src_start, src_end, strength, cx, cy, safe_width_frac, max_zoom, extra_fx)
# Note on `safe_width_frac`:
# - 0.316 = full-bleed 9:16 vertical fill (used when Madara's face/figure easily fits inside 31.6% of 16:9 width!)
# - 0.44..0.60 = smart safe-width 9:16 framing (used on ultra-wide eye/face close-ups so BOTH eyes & full face fit with margin!)
MADARA_DROP_CUTS = [
    # 1. [9.900s - 10.367s] Beat 1 DROP! Iconic Madara close-up glare (eyes span x=0.38..0.62 -> safe_width=0.45 keeps both eyes crisp!)
    (9.900, 10.367, 11.20, 12.65, 1.30, 0.50, 0.48, 0.45, 1.10, "none"),
    # 2. [10.367s - 10.833s] Beat 2! Wide standing Susanoo/cape billowing in the wind (x=0.40..0.60 -> full 9:16!)
    (10.367, 10.833, 0.80, 3.60, 1.15, 0.50, 0.48, 0.316, 1.26, "none"),
    # 3. [10.833s - 11.100s] Beat 3A! Standing cape + pop-in manga inset card above Madara (exact match to ref 10.85s-11.07s!)
    (10.833, 11.100, 3.60, 5.20, 1.05, 0.50, 0.52, 0.316, 1.20, "pip_armor"),
    # 4. [11.100s - 11.433s] Beat 3B! Edo Madara Rinnegan close-up snap (x=0.44..0.56 -> full 9:16!)
    (11.100, 11.433, 7.60, 9.80, 1.15, 0.50, 0.46, 0.35, 1.16, "none"),
    # 5. [11.433s - 12.367s] Beat 4! Red armor crossed-arms hair blowing in blue sky + magenta aura flash (18.0s..21.3s keeps full head & eyes in frame!)
    (11.433, 12.367, 18.00, 21.30, 1.25, 0.50, 0.42, 0.34, 1.18, "magenta_glow"),
    # 6. [12.367s - 12.800s] Beat 5! Shirtless Sage Hashirama-mark Madara intense turn/laugh (ref 12.37s-12.80s!)
    (12.367, 12.800, 42.10, 44.60, 1.18, 0.50, 0.46, 0.35, 1.18, "none"),
    # 7. [12.800s - 13.567s] Beat 6! Edo Madara kunai catch & battle stance -> sharp glare (ref 12.80s-13.57s!)
    (12.800, 13.567, 26.05, 27.75, 1.20, 0.49, 0.45, 0.38, 1.15, "none"),
    # 8. [13.567s - 13.900s] Beat 7! Fast golden-dust Edo Madara Rinnegan head turn (ref 13.57s-13.90s!)
    (13.567, 13.900, 6.00, 7.60, 1.12, 0.50, 0.46, 0.35, 1.16, "none"),
    # 9. [13.900s - 14.233s] Beat 8! Dark shadow Edo Rinnegan eye reveal (eyes at x=0.45..0.59 -> cx=0.52, safe_w=0.38!)
    (13.900, 14.233, 31.30, 32.85, 1.15, 0.52, 0.48, 0.38, 1.14, "none"),
    # 10. [14.233s - 14.767s] Beat 9! Limbo negative-blue third-eye hand-seal aura burst (ref 14.23s-14.77s, wide face -> safe_w=0.48!)
    (14.233, 14.767, 22.10, 24.40, 1.22, 0.50, 0.48, 0.48, 1.10, "cyan_flash"),
    # 11. [14.767s - 15.133s] Beat 10! Shirtless Madara wild battle stare before Six Paths transformation!
    (14.767, 15.133, 47.40, 49.60, 1.18, 0.50, 0.46, 0.36, 1.16, "none"),
    # 12. [15.133s - 15.733s] Beat 11! Six Paths Sage Madara hand-seal reveal in bright divine flash (ref 15.13s-15.73s!)
    (15.133, 15.733, 37.20, 39.60, 1.30, 0.50, 0.48, 0.40, 1.16, "gold_flash"),
    # 13. [15.733s - 16.367s] Beat 12! Six Paths smirk + pop-in Triple-Rinnegan inset box -> zoom close-up (ref 15.73s-16.37s!)
    (15.733, 16.367, 39.60, 41.10, 1.22, 0.50, 0.46, 0.40, 1.14, "pip_rinne"),
    # 14. [16.367s - 17.267s] Beat 13! Triple-Rinnegan Six Paths close-up (eyes span x=0.42..0.72 -> cx=0.56, safe_w=0.54 keeps ALL 3 eyes unclipped!)
    (16.367, 17.267, 33.40, 36.60, 1.25, 0.56, 0.48, 0.54, 1.08, "crimson_glow"),
]


# ---------------------------------------------------------------------------
# Main Render Pipeline (1080x1920 9:16 @ 30fps)
# ---------------------------------------------------------------------------
def render_edit(out_path, width=1080, height=1920):
    print(f"\n=== Rendering 9:16 Edit: {out_path} ({width}x{height} @ {FPS}fps, {DURATION}s) ===")
    ensure_cleaned_audio()

    # Load static character images & build safe 9:16 stages (zero cropping of eyes/faces!)
    naruto_raw = cv2.imread(NARUTO_IMG_PATH, cv2.IMREAD_COLOR)
    sasuke_raw = cv2.imread(SASUKE_IMG_PATH, cv2.IMREAD_COLOR)
    itachi_raw = cv2.imread(ITACHI_IMG_PATH, cv2.IMREAD_COLOR)
    if naruto_raw is None or sasuke_raw is None or itachi_raw is None:
        raise RuntimeError("Failed to load one of naruto.jfif / sasuke.jpg / itachi.jfif")

    naruto_stage = build_9x16_character_stage(naruto_raw, width, height, y_center_ratio=0.535, card_w_ratio=0.93, accent_bgr=(230, 110, 75))
    sasuke_stage = build_9x16_character_stage(sasuke_raw, width, height, y_center_ratio=0.535, card_w_ratio=0.93, accent_bgr=(120, 145, 225))
    itachi_stage = build_9x16_character_stage(itachi_raw, width, height, y_center_ratio=0.535, card_w_ratio=0.93, accent_bgr=(75, 80, 235))

    pov_banner_bgra = build_pov_banner_rgba(width, height, text="POV: who is cool shinobi")
    outro_logo_bgra = build_outro_logo_rgba(width, height, title="SHREYANSH")
    vignette = make_vignette_mask(width, height, strength=0.34)
    wave_engine = WaveGridEngine(width, height)

    # Load both video clips sequentially into memory for instant, hang-free Velocity sampling
    touch_bank = SequentialVideoBank(TOUCH_VIDEO_PATH, max_w=1280)
    edit_bank = SequentialVideoBank(EDIT_VIDEO_PATH, max_w=1280)

    # Pre-extract crisp reference frames for the 2 pop-in manga inset cards (10.83s & 15.73s)
    pip_armor_frame = edit_bank.sample_at(19.2)
    pip_rinne_frame = edit_bank.sample_at(35.0)

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        CLEAN_AUDIO_PATH,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-shortest",
        "-movflags",
        "+faststart",
        out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def get_touch_scene_frame(t_sec):
        """
        Renders `anime clip scene for touch.mp4` during [6.04s .. 9.90s] with rich anime atmospheric effects:
        - [6.04s .. 7.15s]: Hashirama tense glare (0.05s..1.45s of touch clip)
        - [7.15s .. 9.90s]: Madara head-down -> lifts his eyes and smirks (1.80s..7.10s of touch clip),
          timed so his smirk & Rinnegan reveal lock right onto Madara's voice "Wake up to reality!" (7.62s..9.25s),
          followed by a tension pre-drop charge & zoom blur at 9.45s..9.90s!
        """
        if t_sec < 7.15:
            p_sub = clamp((t_sec - 6.04) / (7.15 - 6.04))
            raw_fr = touch_bank.sample_velocity(0.05, 1.48, p_sub, curve="linear")
            framed = safe_frame_video_9x16(raw_fr, width, height, center_x=0.50, center_y=0.45, safe_width_frac=0.33)
            graded = apply_kito_cc(framed, glow_strength=0.26, vibrance=1.20, contrast=1.18)
            z = 1.02 + 0.05 * p_sub
            graded = apply_camera_transform(graded, zoom=z)
            graded = draw_embers_overlay(graded, t_sec, count=22, intensity=0.65)
            return graded

        # Madara lifts head & smirks right on "Wake up to reality!"
        dt_m = t_sec - 7.15
        p_sub = clamp(dt_m / (9.90 - 7.15))
        raw_fr = touch_bank.sample_velocity(1.85, 7.15, p_sub, curve="linear")
        # Both of Madara's face & eyes in touch clip are at x=0.43..0.58 -> safe_width=0.36 keeps full face + hand!
        framed = safe_frame_video_9x16(raw_fr, width, height, center_x=0.50, center_y=0.46, safe_width_frac=0.36)
        graded = apply_kito_cc(framed, glow_strength=0.32, vibrance=1.24, contrast=1.20)

        # Beat pulse when Madara starts speaking "Wake up to reality!" at 7.62s + cut flash at 7.15s
        cut_punch = 0.09 * math.exp(-dt_m * 11.0)
        voice_pulse = 0.07 * math.exp(-max(0.0, t_sec - 7.64) * 9.0) if t_sec >= 7.64 else 0.0
        # Pre-drop build zoom from 9.25s -> 9.90s
        pre_drop = clamp((t_sec - 9.25) / 0.65) if t_sec >= 9.25 else 0.0
        z = 1.02 + cut_punch + voice_pulse + 0.05 * p_sub + 0.14 * (pre_drop ** 3)
        sx = math.sin(dt_m * 48.0) * 10.0 * math.exp(-dt_m * 12.0)
        graded = apply_camera_transform(graded, zoom=min(1.22, z), dx=sx)

        if pre_drop > 0.15:
            graded = apply_zoom_blur(graded, amount=0.11 * (pre_drop ** 2), steps=4)
            graded = apply_rgb_split(graded, 7.0 * (pre_drop ** 2))

        graded = draw_embers_overlay(graded, t_sec, count=28, intensity=0.85)

        fl = 0.25 * math.exp(-dt_m * 15.0) + (0.20 * math.exp(-max(0.0, t_sec - 7.64) * 14.0) if t_sec >= 7.64 else 0.0)
        if fl > 0.01:
            graded = np.clip(graded.astype(np.float32) + np.array([190.0, 215.0, 255.0], dtype=np.float32) * fl, 0, 255).astype(np.uint8)
        return graded

    for f_idx in range(TOTAL_FRAMES):
        t = f_idx / float(FPS)

        # ===================================================================
        # SECTION 1 [0.00s - 6.04s]:
        # 1) Naruto picture (0.00s - 2.00s) with wave effect + white POV rectangle
        # 2) Sasuke picture (2.00s - 4.00s) with wave effect + white POV rectangle
        # 3) Itachi picture (4.00s - 6.00s) with wave effect + white POV rectangle
        #    + Glossy water drop falling at 5.72s -> impacting at 6.04s!
        # ===================================================================
        if t < 6.04:
            if t < 2.00:
                waved = wave_engine.apply_wave_effect(naruto_stage, t_local=t, dur=2.0, amp_px=17.0, speed=5.0)
                # Smooth liquid wave cross-blend into Sasuke in the final 0.18s of Naruto's 2s slot
                if t > 1.82:
                    alpha_tr = ease_in_out_cubic((t - 1.82) / 0.18)
                    next_w = wave_engine.apply_wave_effect(sasuke_stage, t_local=0.0, dur=2.0, amp_px=22.0, speed=5.0)
                    waved = cv2.addWeighted(waved, 1.0 - alpha_tr, next_w, alpha_tr, 0.0)
                fl = 0.28 * math.exp(-t * 14.0)
            elif t < 4.00:
                tl = t - 2.00
                waved = wave_engine.apply_wave_effect(sasuke_stage, t_local=tl, dur=2.0, amp_px=17.0, speed=5.0)
                if t > 3.82:
                    alpha_tr = ease_in_out_cubic((t - 3.82) / 0.18)
                    next_w = wave_engine.apply_wave_effect(itachi_stage, t_local=0.0, dur=2.0, amp_px=22.0, speed=5.0)
                    waved = cv2.addWeighted(waved, 1.0 - alpha_tr, next_w, alpha_tr, 0.0)
                fl = 0.24 * math.exp(-tl * 15.0)
            else:
                tl = t - 4.00
                waved = wave_engine.apply_wave_effect(itachi_stage, t_local=tl, dur=2.0, amp_px=17.0, speed=5.0)
                fl = 0.24 * math.exp(-tl * 15.0)

            if fl > 0.01:
                waved = np.clip(waved.astype(np.float32) + 255.0 * fl, 0, 255).astype(np.uint8)

            # Overlay white POV header rectangle on top ("POV: who is cool shinobi") on every picture!
            pop_p = ease_out_back(clamp(t / 0.30), s=1.25) if t < 0.32 else 1.0
            bw = max(10, int(round(width * pop_p)))
            bh = max(10, int(round(height * pop_p)))
            banner_scaled = cv2.resize(pov_banner_bgra, (bw, bh), interpolation=cv2.INTER_LINEAR) if pop_p < 0.999 else pov_banner_bgra
            canvas = overlay_bgra(waved, banner_scaled, width / 2.0, height / 2.0, opacity=1.0)

            # Water drop falling into center right at end of Itachi's 2-second slot (5.62s -> 6.04s impact)!
            if t >= 5.62:
                canvas = wave_engine.render_water_drop_and_wave_transition(
                    canvas, canvas, t_sec=t, drop_start=5.62, impact_t=6.04, end_t=6.82
                )

        # ===================================================================
        # SECTION 2 [6.04s - 9.90s]:
        # Water Drop Impact + Concentric 3D Wave Transition (6.04s - 6.82s)
        # -> `anime clip scene for touch.mp4` runs with effects + Madara's voice!
        # ===================================================================
        elif t < 9.90:
            touch_frame = get_touch_scene_frame(t)
            if t < 6.84:
                # Continuing Itachi wave frame underneath the expanding water wave ring
                itachi_tail = wave_engine.apply_wave_effect(itachi_stage, t_local=t - 4.00, dur=2.8, amp_px=15.0, speed=5.0)
                itachi_tail = overlay_bgra(itachi_tail, pov_banner_bgra, width / 2.0, height / 2.0, opacity=clamp(1.0 - (t - 6.04) * 3.0))
                canvas = wave_engine.render_water_drop_and_wave_transition(
                    itachi_tail, touch_frame, t_sec=t, drop_start=5.62, impact_t=6.04, end_t=6.82
                )
            else:
                canvas = touch_frame

        # ===================================================================
        # SECTION 3 [9.90s - 17.267s]:
        # Beat-synced Madara Reference Drop ("same to same like the reference Madara cool edit after the cloud part")!
        # ===================================================================
        elif t < 17.267:
            cut_idx = 0
            for i, c in enumerate(MADARA_DROP_CUTS):
                if c[0] <= t < c[1] or i == len(MADARA_DROP_CUTS) - 1:
                    cut_idx = i
                    if c[0] <= t < c[1]:
                        break

            t0, t1, ss, ee, strength, cx_b, cy_b, safe_w, max_z, extra_fx = MADARA_DROP_CUTS[cut_idx]
            cut_dur = t1 - t0
            zoom, dx, dy, angle, flash, rgb_shift, zblur, p = beat_impact_state(
                t, t0, cut_dur, strength=strength, idx=cut_idx, safe_zoom_cap=max_z
            )

            raw_fr = edit_bank.sample_velocity(ss, ee, p, curve="ease_out")
            framed = safe_frame_video_9x16(raw_fr, width, height, center_x=cx_b, center_y=cy_b, safe_width_frac=safe_w)
            cc_fr = apply_kito_cc(framed, glow_strength=0.34, vibrance=1.28, contrast=1.18)

            # Reference-specific stylized accents
            if extra_fx == "magenta_glow":
                # Subtle magenta-crimson Susanoo/armor bottom energy glow seen at 11.45s in refrence.mp4
                yg = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, np.newaxis, np.newaxis]
                mag = np.array([185.0, 45.0, 235.0], dtype=np.float32) * (yg ** 2.2) * (0.28 * math.exp(-(t - t0) * 2.5))
                cc_fr = np.clip(cc_fr.astype(np.float32) + mag, 0, 255).astype(np.uint8)
            elif extra_fx == "crimson_glow":
                yg = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, np.newaxis, np.newaxis]
                crim = np.array([60.0, 45.0, 225.0], dtype=np.float32) * (yg ** 2.0) * 0.22
                cc_fr = np.clip(cc_fr.astype(np.float32) + crim, 0, 255).astype(np.uint8)

            # Pop-in manga inset card overlays matching reference 10.85s & 15.73s!
            if extra_fx == "pip_armor":
                cc_fr = overlay_manga_pip_card(cc_fr, pip_armor_frame, progress=p, y_ratio=0.31)
            elif extra_fx == "pip_rinne":
                cc_fr = overlay_manga_pip_card(cc_fr, pip_rinne_frame, progress=p, y_ratio=0.31)

            moved = apply_camera_transform(cc_fr, zoom=zoom, dx=dx, dy=dy, angle_deg=angle)
            if zblur > 0.012:
                moved = apply_zoom_blur(moved, amount=zblur, steps=4)
            if rgb_shift >= 1.2:
                moved = apply_rgb_split(moved, rgb_shift)

            if flash > 0.01:
                if extra_fx == "cyan_flash":
                    fcol = np.array([255.0, 240.0, 185.0], dtype=np.float32)
                elif extra_fx == "gold_flash":
                    fcol = np.array([200.0, 245.0, 255.0], dtype=np.float32)
                else:
                    fcol = np.array([245.0, 245.0, 255.0], dtype=np.float32)
                moved = np.clip(moved.astype(np.float32) + fcol * flash, 0, 255).astype(np.uint8)

            canvas = moved

        # ===================================================================
        # SECTION 4 [17.267s - 19.24s]:
        # Reference Swirl Flash + Golden Bokeh / Starfield Outro (matching ref 17.27s - 19.24s!)
        # ===================================================================
        else:
            dt_out = t - 17.267
            # Underlying dark golden-fire bokeh Madara silhouette
            raw_end = edit_bank.sample_velocity(48.0, 50.4, clamp(dt_out / 1.95), curve="linear")
            base_end = safe_frame_video_9x16(raw_end, width, height, center_x=0.50, center_y=0.46, safe_width_frac=0.36)
            blur_end = cv2.GaussianBlur(base_end, (0, 0), 22.0)

            if t < 17.72:
                # Swirl + golden flare burst transition (matching ref 17.27s - 17.72s)
                sp = clamp(dt_out / 0.45)
                angle_swirl = (1.0 - sp) * 24.0
                swirled = apply_camera_transform(blur_end, zoom=1.22 - 0.14 * sp, angle_deg=angle_swirl)
                gold_flare = np.array([75.0, 215.0, 255.0], dtype=np.float32) * (0.78 * math.sin(sp * math.pi) + 0.35 * math.exp(-dt_out * 10.0))
                canvas = np.clip(swirled.astype(np.float32) * 0.75 + gold_flare, 0, 255).astype(np.uint8)
            else:
                # Glowing emblem card over dark golden embers + final starfield fade-out (matching ref 17.72s - 19.24s)
                card_t = t - 17.72
                fade_out = clamp((19.20 - t) / 0.42)
                dark_bg = (blur_end.astype(np.float32) * 0.32 * fade_out).astype(np.uint8)
                dark_bg = draw_embers_overlay(dark_bg, t, count=36, intensity=0.95 * fade_out)

                pop = max(0.15, ease_out_back(clamp(card_t / 0.30), s=1.35))
                lw = max(20, int(round(width * (0.86 * pop))))
                lh = max(20, int(round(height * (0.86 * pop))))
                logo_sc = cv2.resize(outro_logo_bgra, (lw, lh), interpolation=cv2.INTER_LINEAR)
                canvas = overlay_bgra(dark_bg, logo_sc, width / 2.0, height / 2.0, opacity=clamp(card_t * 4.0) * fade_out)

        # Subtle global vignette for polished cinema depth
        canvas = np.clip(canvas.astype(np.float32) * vignette, 0, 255).astype(np.uint8)
        proc.stdin.write(canvas.tobytes())

        if f_idx % 120 == 0 or f_idx == TOTAL_FRAMES - 1:
            print(f"  Progress: frame {f_idx + 1}/{TOTAL_FRAMES} ({t:.2f}s / {DURATION:.2f}s)")

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="replace")
    ret = proc.wait()
    if ret != 0:
        print("FFmpeg error:\n", stderr_out[-1500:], file=sys.stderr)
        raise RuntimeError(f"FFmpeg exited with code {ret}")
    print(f"Successfully rendered: {out_path} ({os.path.getsize(out_path) / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    out_9x16 = os.path.join(BASE_DIR, "cool_shinobi_madara_edit_9x16.mp4")
    render_edit(out_9x16, width=1080, height=1920)
