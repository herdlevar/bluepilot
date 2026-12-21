#!/usr/bin/env python3
"""Stage-2 neural crop classifier training, synthetic US MUTCD bootstrapper, and ONNX opset-12 exporter.

Trains two compact CPU FP32 ONNX classifiers (`Stage2TinyNet`, < 1.5 MB, < 3 ms CPU latency on
Snapdragon 845) that are 100% compatible with BOTH `onnxruntime` AND OpenCV 4.11+ `cv2.dnn`:
  1. Traffic Light + Turn Arrow (`stage2_tl_32x64_fp32.onnx`, input `(1, 3, 64, 32)` -> 7 logits):
     `OFF, RED, YELLOW, GREEN, RED_LEFT, GREEN_LEFT, UNKNOWN`
  2. US MUTCD Speed Limit Sign (`stage2_sl_48x48_fp32.onnx`, input `(1, 3, 48, 48)` -> 14 logits):
     `0 (NONE), 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75`

CLI example:
  python -m flywheel.train_stage2 --task all --bootstrap-synthetic --output-dir models \\
    --device auto --epochs 10 --samples-per-class 300
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
import inspect
import json
from pathlib import Path
import random
import sys
import time
from typing import Any
import warnings

import numpy as np

from bluepilot.selfdrive.anticipate.model_tools import (
  DEFAULT_STAGE2_ONNX_OPSET,
  DEFAULT_STAGE2_SL_INPUT_HW,
  DEFAULT_STAGE2_SL_MODEL_NAME,
  DEFAULT_STAGE2_TL_INPUT_HW,
  DEFAULT_STAGE2_TL_MODEL_NAME,
  STAGE2_SPEED_LIMIT_CLASSES_MPH,
  STAGE2_TRAFFIC_LIGHT_CLASSES,
  ModelManifest,
  benchmark_cv2_dnn_cpu,
  benchmark_onnx_cpu,
  create_stage2_manifest_entry,
  load_manifest,
  save_manifest,
  validate_stage2_onnx,
)

try:
  import torch
  import torch.nn as nn
  from torch.utils.data import DataLoader, TensorDataset
except ImportError:  # pragma: no cover - allows importing synthetic generators without torch
  torch = None  # type: ignore[assignment]
  nn = None  # type: ignore[assignment]
  DataLoader = None  # type: ignore[assignment,misc]
  TensorDataset = None  # type: ignore[assignment,misc]


_IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})

# Compact 5x7 bold bitmap glyphs for zero-dependency digit/letter fallback when no TTF font is found
_BITMAP_FONT_5X7: dict[str, tuple[str, ...]] = {
  "0": ("01110", "11011", "11011", "11011", "11011", "11011", "01110"),
  "1": ("00110", "01110", "00110", "00110", "00110", "00110", "01111"),
  "2": ("01110", "11011", "00011", "00110", "01100", "11000", "11111"),
  "3": ("01110", "11011", "00011", "00110", "00011", "11011", "01110"),
  "4": ("00011", "00111", "01111", "11011", "11111", "00011", "00011"),
  "5": ("11111", "11000", "11110", "00011", "00011", "11011", "01110"),
  "6": ("01110", "11000", "11110", "11011", "11011", "11011", "01110"),
  "7": ("11111", "11011", "00011", "00110", "01100", "01100", "01100"),
  "8": ("01110", "11011", "11011", "01110", "11011", "11011", "01110"),
  "9": ("01110", "11011", "11011", "01111", "00011", "00011", "01110"),
  "S": ("01111", "11000", "01110", "00011", "00011", "11011", "01110"),
  "P": ("11110", "11011", "11011", "11110", "11000", "11000", "11000"),
  "E": ("11111", "11000", "11110", "11000", "11000", "11000", "11111"),
  "D": ("11110", "11011", "11011", "11011", "11011", "11011", "11110"),
  "L": ("11000", "11000", "11000", "11000", "11000", "11000", "11111"),
  "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
  "M": ("11011", "11111", "11111", "11011", "11011", "11011", "11011"),
  "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
  "O": ("01110", "11011", "11011", "11011", "11011", "11011", "01110"),
  "N": ("11011", "11111", "11111", "11111", "11011", "11011", "11011"),
  "W": ("11011", "11011", "11011", "11011", "11111", "11111", "11011"),
  "A": ("01110", "11011", "11011", "11111", "11011", "11011", "11011"),
  "Y": ("11011", "11011", "01110", "00100", "00100", "00100", "00100"),
  " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}

_FONT_CACHE: dict[int, Any] = {}
_RESOLVED_TTF_PATH: str | None = None
_TTF_SEARCHED: bool = False


def _find_bold_ttf() -> str | None:
  """Locate a clean bold sans-serif TrueType font on Windows or Linux (cached)."""
  global _RESOLVED_TTF_PATH, _TTF_SEARCHED
  if _TTF_SEARCHED:
    return _RESOLVED_TTF_PATH
  _TTF_SEARCHED = True

  candidates = (
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
    r"C:\Windows\Fonts\verdanab.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
  )
  for cand in candidates:
    if Path(cand).is_file():
      _RESOLVED_TTF_PATH = cand
      return _RESOLVED_TTF_PATH
  return None


def _get_pil_font(size: int) -> Any:
  if size in _FONT_CACHE:
    return _FONT_CACHE[size]
  ttf = _find_bold_ttf()
  if ttf is None:
    _FONT_CACHE[size] = None
    return None
  try:
    from PIL import ImageFont  # type: ignore[import-not-found]
    font = ImageFont.truetype(ttf, size=max(6, int(size)))
    _FONT_CACHE[size] = font
    return font
  except Exception:
    _FONT_CACHE[size] = None
    return None


def _resize_rgb(img: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
  out_h, out_w = int(out_hw[0]), int(out_hw[1])
  if img.shape[0] == out_h and img.shape[1] == out_w:
    return img
  try:
    import cv2  # type: ignore[import-not-found]
    return cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
  except ImportError:
    pass
  try:
    from PIL import Image  # type: ignore[import-not-found]
    return np.asarray(Image.fromarray(img).resize((out_w, out_h), Image.Resampling.BILINEAR), dtype=np.uint8)
  except ImportError:
    pass
  y_idx = np.linspace(0, img.shape[0] - 1, out_h).astype(np.int32)
  x_idx = np.linspace(0, img.shape[1] - 1, out_w).astype(np.int32)
  return img[np.ix_(y_idx, x_idx)]


def _draw_bitmap_text(
  canvas: np.ndarray,
  text: str,
  cx: int,
  cy: int,
  scale_x: int,
  scale_y: int,
  color: tuple[int, int, int],
) -> None:
  """Render crisp bitmap glyphs centered at `(cx, cy)` when TrueType fonts/PIL are unavailable."""
  h, w = canvas.shape[:2]
  glyph_w = 5 * scale_x
  glyph_h = 7 * scale_y
  gap = max(1, scale_x)
  total_w = len(text) * glyph_w + max(0, len(text) - 1) * gap
  x0 = cx - total_w // 2
  y0 = cy - glyph_h // 2

  for idx, ch in enumerate(text.upper()):
    pattern = _BITMAP_FONT_5X7.get(ch, _BITMAP_FONT_5X7[" "])
    gx = x0 + idx * (glyph_w + gap)
    for r, row_bits in enumerate(pattern):
      for c, bit in enumerate(row_bits):
        if bit != "1":
          continue
        px1 = max(0, gx + c * scale_x)
        px2 = min(w, gx + (c + 1) * scale_x)
        py1 = max(0, y0 + r * scale_y)
        py2 = min(h, y0 + (r + 1) * scale_y)
        if px2 > px1 and py2 > py1:
          canvas[py1:py2, px1:px2] = color


def _apply_common_augmentations(
  img: np.ndarray,
  rng: np.random.Generator,
  *,
  night_prob: float = 0.28,
  blur_prob: float = 0.30,
  lowres_prob: float = 0.35,
  rotate_deg: float = 7.0,
  perspective_prob: float = 0.25,
) -> np.ndarray:
  """Apply realistic WA road-camera optical degradations (night, rain blur, distance downscale, jitter)."""
  h, w = img.shape[:2]
  work = img

  # Perspective / affine / rotation jitter using PIL or cv2 when available
  try:
    from PIL import Image, ImageFilter  # type: ignore[import-not-found]
    pil = Image.fromarray(work)

    if rotate_deg > 0.0 and rng.random() < 0.65:
      angle = float(rng.uniform(-rotate_deg, rotate_deg))
      fill = tuple(int(v) for v in work[0, 0])
      pil = pil.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=fill)

    if perspective_prob > 0.0 and rng.random() < perspective_prob:
      # Mild horizontal yaw foreshortening + vertical shear simulating roadside viewing angle
      shear_x = float(rng.uniform(-0.14, 0.14))
      scale_x = float(rng.uniform(0.84, 1.12))
      shift_x = float(rng.uniform(-w * 0.07, w * 0.07))
      shift_y = float(rng.uniform(-h * 0.07, h * 0.07))
      pil = pil.transform(
        (w, h),
        Image.Transform.AFFINE,
        (scale_x, shear_x, shift_x, 0.0, 1.0, shift_y),
        resample=Image.Resampling.BILINEAR,
        fillcolor=tuple(int(v) for v in work[0, 0]),
      )

    if rng.random() < blur_prob:
      radius = float(rng.uniform(0.5, 1.6))
      pil = pil.filter(ImageFilter.GaussianBlur(radius=radius))

    work = np.array(pil, dtype=np.uint8, copy=True)
  except ImportError:
    pass

  # Distance low-res sensor simulation (100-180 m narrow-cam crops are only ~10-24 px before resize)
  if rng.random() < lowres_prob:
    shrink = float(rng.uniform(0.28, 0.65))
    sh = max(8, int(round(h * shrink)))
    sw = max(8, int(round(w * shrink)))
    work = _resize_rgb(_resize_rgb(work, (sh, sw)), (h, w))

  arr = work.astype(np.float32)

  # Night / overcast / warm streetlight tint & contrast jitter
  if rng.random() < night_prob:
    dark_gain = float(rng.uniform(0.45, 0.78))
    arr *= dark_gain
    # Preserve bright active light pixels (HDR sensor bloom effect)
    bright = arr > 100.0
    arr = np.where(bright, np.clip(arr * float(rng.uniform(1.15, 1.45)), 0.0, 255.0), arr)
  else:
    contrast = float(rng.uniform(0.80, 1.20))
    brightness = float(rng.uniform(-22.0, 22.0))
    mean_val = float(np.mean(arr))
    arr = (arr - mean_val) * contrast + mean_val + brightness

  # Mild RGB color-temperature shift (cool WA rain vs warm sodium vapor streetlights)
  tint = rng.uniform(0.92, 1.08, size=(1, 1, 3)).astype(np.float32)
  arr *= tint

  # Additive sensor read noise
  noise_std = float(rng.uniform(2.0, 11.0))
  arr += rng.normal(0.0, noise_std, size=arr.shape).astype(np.float32)
  return np.clip(arr, 0.0, 255.0).astype(np.uint8)


def _draw_glowing_circle(
  arr: np.ndarray,
  cx: float,
  cy: float,
  radius: float,
  color_rgb: tuple[float, float, float],
  *,
  bloom_strength: float = 0.55,
  core_white: float = 0.45,
) -> None:
  """Render a realistic LED traffic-light lens with white-hot core and colored halo."""
  h, w = arr.shape[:2]
  yy, xx = np.ogrid[:h, :w]
  dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
  r = max(1.5, float(radius))

  # Soft outer bloom halo
  halo = np.exp(-0.5 * (dist / (r * 1.45)) ** 2) * bloom_strength
  # Crisp lens body
  lens = np.clip((r * 1.05 - dist) / max(1.0, r * 0.25), 0.0, 1.0)
  # Bright white-tinted center core (os04c10 HDR saturation bloom)
  core = np.exp(-0.5 * (dist / (r * 0.48)) ** 2) * core_white

  c = np.asarray(color_rgb, dtype=np.float32)
  for ch in range(3):
    add = c[ch] * np.maximum(lens, halo) + 255.0 * core
    arr[..., ch] = np.clip(arr[..., ch] * (1.0 - 0.85 * lens) + add, 0.0, 255.0)


def _draw_left_arrow_lens(
  arr: np.ndarray,
  cx: float,
  cy: float,
  radius: float,
  color_rgb: tuple[float, float, float],
  *,
  bloom_strength: float = 0.35,
) -> None:
  """Render a crisp US MUTCD left-pointing turn arrow (`<--`) inside a dark circular signal bezel."""
  h, w = arr.shape[:2]
  r = max(4.0, float(radius))
  yy, xx = np.mgrid[:h, :w]
  dx = (xx - cx) / r
  dy = (yy - cy) / r
  dist_norm = np.sqrt(dx * dx + dy * dy)

  # Dark circular bezel background behind arrow
  bezel = dist_norm <= 1.0
  arr[bezel] *= 0.25

  # Left-pointing arrow geometry in normalized lens coordinates [-1, 1]:
  # - Horizontal shaft: x in [-0.15, 0.72], |y| <= 0.19
  # - Left arrowhead triangle: x in [-0.78, 0.02], |y| <= 0.75 * (x + 0.78) / 0.80
  # - Diagonal chevrons cut cleanly so silhouette is unmistakable vs a solid circle
  shaft = (dx >= -0.22) & (dx <= 0.74) & (np.abs(dy) <= 0.18)
  tip_progress = (dx + 0.80) / 0.78
  head = (dx >= -0.80) & (dx <= -0.02) & (np.abs(dy) <= (0.76 * tip_progress)) & (np.abs(dy) >= (0.34 * np.maximum(0.0, dx + 0.32)))
  arrow_mask = (shaft | head) & (dist_norm <= 0.96)

  # Subtle colored glow tightly hugging the arrow strokes
  glow = np.exp(-0.5 * (dist_norm / 1.15) ** 2) * bloom_strength
  c = np.asarray(color_rgb, dtype=np.float32)
  for ch in range(3):
    arr[..., ch] = np.clip(arr[..., ch] + c[ch] * glow * 0.45, 0.0, 255.0)
    # Bright crisp arrow stroke with slight white-hot core
    stroke_val = min(255.0, c[ch] * 0.88 + 55.0)
    arr[..., ch] = np.where(arrow_mask, stroke_val, arr[..., ch])


def generate_synthetic_tl_crop(
  label_name: str,
  rng: np.random.Generator,
  out_hw: tuple[int, int] = DEFAULT_STAGE2_TL_INPUT_HW,
) -> np.ndarray:
  """Generate one realistic US/WA synthetic traffic-light RGB crop (`uint8`, shape `(H, W, 3)`)."""
  cls = label_name.upper()
  if cls not in STAGE2_TRAFFIC_LIGHT_CLASSES:
    raise ValueError(f"Unknown traffic light class '{label_name}'")

  # UNKNOWN class: non-signal distractors (sky, trees, taillights, clipped/glare blobs)
  if cls == "UNKNOWN":
    raw_h, raw_w = int(out_hw[0]), int(out_hw[1])
    mode = int(rng.integers(0, 4))
    if mode == 0:
      # Sky / foliage / building gradient patch
      top = rng.uniform(20, 210, size=(1, 1, 3))
      bot = rng.uniform(15, 160, size=(1, 1, 3))
      t = np.linspace(0.0, 1.0, raw_h, dtype=np.float32)[:, None, None]
      bg = (top * (1.0 - t) + bot * t).repeat(raw_w, axis=1)
      # Add random horizontal/vertical bar (pole / wire / branch)
      if rng.random() < 0.6:
        px = int(rng.integers(2, max(3, raw_w - 4)))
        bg[:, px:px + int(rng.integers(2, 6))] = rng.uniform(20, 70, size=(3,))
      img = np.clip(bg, 0, 255).astype(np.uint8)
    elif mode == 1:
      # Washed-out headlight / sun glare blob
      bg = np.full((raw_h, raw_w, 3), rng.uniform(10, 60, size=(3,)), dtype=np.float32)
      _draw_glowing_circle(
        bg,
        cx=float(rng.uniform(raw_w * 0.2, raw_w * 0.8)),
        cy=float(rng.uniform(raw_h * 0.2, raw_h * 0.8)),
        radius=float(rng.uniform(5.0, 14.0)),
        color_rgb=(float(rng.uniform(210, 255)), float(rng.uniform(200, 255)), float(rng.uniform(180, 255))),
        bloom_strength=0.9,
        core_white=0.85,
      )
      img = np.clip(bg, 0, 255).astype(np.uint8)
    elif mode == 2:
      # Random noisy dark/mid texture
      base = rng.uniform(30, 140, size=(3,))
      patch = rng.normal(base, rng.uniform(15, 45), size=(raw_h, raw_w, 3))
      img = np.clip(patch, 0, 255).astype(np.uint8)
    else:
      # Heavily occluded/clipped housing edge with ambiguous faint colors
      bg = np.full((raw_h, raw_w, 3), rng.uniform(60, 180, size=(3,)), dtype=np.float32)
      hx = int(rng.integers(raw_w // 2, raw_w - 2))
      bg[:, hx:] = rng.uniform(25, 55, size=(3,))
      img = np.clip(bg, 0, 255).astype(np.uint8)
    return _apply_common_augmentations(img, rng, night_prob=0.30, blur_prob=0.35, lowres_prob=0.25, rotate_deg=12.0)

  # Choose housing layout: WA uses vertical 3/4/5-lens AND horizontal 3/4-lens mast-arm housings
  is_arrow = cls in ("RED_LEFT", "GREEN_LEFT")
  horizontal_prob = 0.30 if not is_arrow else 0.25
  is_horizontal = bool(rng.random() < horizontal_prob)

  if is_horizontal:
    num_lenses = 4 if (is_arrow and rng.random() < 0.65) else 3
    raw_h = 44
    raw_w = 34 * num_lenses + 16
  else:
    num_lenses = 4 if (is_arrow and rng.random() < 0.60) else 3
    raw_w = 48
    raw_h = 34 * num_lenses + 16

  # Sky / background (overcast WA gray, blue sky, twilight, or dark night)
  is_night = bool(rng.random() < 0.32)
  if is_night:
    bg_rgb = rng.uniform(6, 28, size=(3,)).astype(np.float32)
  else:
    sky_palette = (
      rng.uniform(145, 215, size=(3,)),  # overcast WA gray
      np.array([rng.uniform(95, 140), rng.uniform(145, 195), rng.uniform(200, 245)]),  # blue sky
      np.array([rng.uniform(45, 85), rng.uniform(65, 110), rng.uniform(40, 75)]),  # conifer trees
    )
    bg_rgb = sky_palette[int(rng.integers(0, len(sky_palette)))].astype(np.float32)

  arr = np.broadcast_to(bg_rgb, (raw_h, raw_w, 3)).copy()
  # Subtle vertical sky gradient
  grad = np.linspace(-14.0, 14.0, raw_h, dtype=np.float32)[:, None, None]
  arr = np.clip(arr + grad, 0.0, 255.0)

  # Draw signal housing rectangle with slight crop padding jitter
  pad_x = int(rng.integers(3, max(4, raw_w // 7)))
  pad_y = int(rng.integers(3, max(4, raw_h // 8)))
  hx1, hx2 = pad_x, raw_w - pad_x
  hy1, hy2 = pad_y, raw_h - pad_y

  # Optional WSDOT yellow reflective backplate border (very common in Washington!)
  if rng.random() < 0.35:
    bp_x1 = max(0, hx1 - 2)
    bp_x2 = min(raw_w, hx2 + 2)
    bp_y1 = max(0, hy1 - 2)
    bp_y2 = min(raw_h, hy2 + 2)
    arr[bp_y1:bp_y2, bp_x1:bp_x2] = (
      (220.0, 185.0, 35.0) if not is_night else (140.0, 115.0, 20.0)
    )

  housing_styles = (
    np.array([22.0, 24.0, 26.0]),    # black aluminum
    np.array([42.0, 44.0, 48.0]),    # charcoal
    np.array([185.0, 145.0, 25.0]),  # classic yellow housing
    np.array([28.0, 52.0, 36.0]),    # dark green housing
  )
  housing_rgb = housing_styles[int(rng.integers(0, len(housing_styles)))]
  if is_night:
    housing_rgb = housing_rgb * 0.45
  arr[hy1:hy2, hx1:hx2] = housing_rgb

  # Compute lens center coordinates
  centers: list[tuple[float, float]] = []
  if is_horizontal:
    step = (hx2 - hx1) / float(num_lenses)
    radius = min((hy2 - hy1) * 0.36, step * 0.38)
    cy = 0.5 * (hy1 + hy2)
    for i in range(num_lenses):
      centers.append((hx1 + (i + 0.5) * step, cy))
  else:
    step = (hy2 - hy1) / float(num_lenses)
    radius = min((hx2 - hx1) * 0.36, step * 0.38)
    cx = 0.5 * (hx1 + hx2)
    for i in range(num_lenses):
      centers.append((cx, hy1 + (i + 0.5) * step))

  # Draw dark unlit circular lenses for every slot first
  yy, xx = np.ogrid[:raw_h, :raw_w]
  for lx, ly in centers:
    d2 = (xx - lx) ** 2 + (yy - ly) ** 2
    in_lens = d2 <= (radius * 1.02) ** 2
    dim_glass = rng.uniform(12.0, 34.0) if not is_night else rng.uniform(4.0, 14.0)
    arr[in_lens] = dim_glass

  # Vivid LED signal colors (with realistic spectral jitter)
  red_rgb = (float(rng.uniform(235, 255)), float(rng.uniform(18, 48)), float(rng.uniform(15, 42)))
  yellow_rgb = (float(rng.uniform(240, 255)), float(rng.uniform(175, 225)), float(rng.uniform(12, 42)))
  green_rgb = (float(rng.uniform(15, 70)), float(rng.uniform(225, 255)), float(rng.uniform(115, 195)))

  bloom = float(rng.uniform(0.45, 0.85) if is_night else rng.uniform(0.20, 0.48))

  if cls == "RED":
    lx, ly = centers[0]
    _draw_glowing_circle(arr, lx, ly, radius, red_rgb, bloom_strength=bloom, core_white=0.45)
  elif cls == "YELLOW":
    lx, ly = centers[1]
    _draw_glowing_circle(arr, lx, ly, radius, yellow_rgb, bloom_strength=bloom, core_white=0.40)
  elif cls == "GREEN":
    lx, ly = centers[2]
    _draw_glowing_circle(arr, lx, ly, radius, green_rgb, bloom_strength=bloom, core_white=0.40)
  elif cls == "RED_LEFT":
    slot = 0 if (is_horizontal or num_lenses == 3) else int(rng.choice([0, 3]))
    lx, ly = centers[slot]
    _draw_left_arrow_lens(arr, lx, ly, radius * 1.05, red_rgb, bloom_strength=bloom * 0.7)
  elif cls == "GREEN_LEFT":
    slot = (num_lenses - 1) if not is_horizontal else (0 if num_lenses == 4 else 2)
    lx, ly = centers[slot]
    _draw_left_arrow_lens(arr, lx, ly, radius * 1.05, green_rgb, bloom_strength=bloom * 0.7)
  elif cls == "OFF":
    # Optional subtle specular reflection on unlit glass
    if rng.random() < 0.4:
      lx, ly = centers[int(rng.integers(0, len(centers)))]
      _draw_glowing_circle(arr, lx, ly, radius * 0.65, (65.0, 68.0, 72.0), bloom_strength=0.1, core_white=0.05)

  resized = _resize_rgb(np.clip(arr, 0, 255).astype(np.uint8), out_hw)
  return _apply_common_augmentations(
    resized,
    rng,
    night_prob=0.18,
    blur_prob=0.30,
    lowres_prob=0.35,
    rotate_deg=7.5,
    perspective_prob=0.20,
  )


def generate_synthetic_sl_crop(
  mph: int,
  rng: np.random.Generator,
  out_hw: tuple[int, int] = DEFAULT_STAGE2_SL_INPUT_HW,
) -> np.ndarray:
  """Generate one realistic US MUTCD R2-1 Speed Limit sign crop (`mph=0` generates non-sign negatives)."""
  if mph not in STAGE2_SPEED_LIMIT_CLASSES_MPH:
    raise ValueError(f"Unsupported speed limit class {mph}")

  raw_h, raw_w = 72, 60
  is_night = bool(rng.random() < 0.25)

  # Background behind sign (sky, WA evergreens, dark night roadside, urban gray)
  if is_night:
    bg = rng.uniform(5, 25, size=(3,)).astype(np.uint8)
  else:
    bg_choices = (
      rng.uniform(135, 210, size=(3,)),
      np.array([rng.uniform(35, 75), rng.uniform(60, 105), rng.uniform(35, 68)]),
      np.array([rng.uniform(80, 130), rng.uniform(85, 130), rng.uniform(90, 135)]),
    )
    bg = np.clip(bg_choices[int(rng.integers(0, len(bg_choices)))], 0, 255).astype(np.uint8)

  canvas = np.broadcast_to(bg, (raw_h, raw_w, 3)).copy()

  if mph == 0:
    # Hard negatives: non-speed signs (STOP, ONE WAY, yellow diamond, highway shields) & road/tree clutter
    neg_type = int(rng.integers(0, 5))
    if neg_type == 0:
      # Red octagon/square STOP-like sign
      canvas[10:62, 8:52] = (int(rng.integers(175, 235)), int(rng.integers(18, 45)), int(rng.integers(18, 45)))
      _draw_bitmap_text(canvas, "STOP", raw_w // 2, raw_h // 2, 2, 2, (240, 240, 240))
    elif neg_type == 1:
      # Yellow diamond warning sign (W3-1 / curve)
      yy, xx = np.mgrid[:raw_h, :raw_w]
      diamond = (np.abs(xx - raw_w * 0.5) / 24.0 + np.abs(yy - raw_h * 0.5) / 28.0) <= 1.0
      canvas[diamond] = (int(rng.integers(220, 250)), int(rng.integers(175, 215)), int(rng.integers(10, 40)))
      inner = (np.abs(xx - raw_w * 0.5) / 20.0 + np.abs(yy - raw_h * 0.5) / 24.0) <= 1.0
      border = diamond & (~inner)
      canvas[border] = (20, 20, 20)
    elif neg_type == 2:
      # White non-speed regulatory sign (ONE WAY / NO / blank)
      white = int(rng.integers(200, 245))
      canvas[8:64, 6:54] = (white, white, white)
      canvas[10:62, 8:52] = (white, white, white)
      canvas[10:12, 8:52] = (25, 25, 25)
      canvas[60:62, 8:52] = (25, 25, 25)
      canvas[10:62, 8:10] = (25, 25, 25)
      canvas[10:62, 50:52] = (25, 25, 25)
      word = str(rng.choice(["ONE", "WAY", "NO", "STOP"]))
      _draw_bitmap_text(canvas, word, raw_w // 2, raw_h // 2, 2, 2, (20, 20, 20))
    elif neg_type == 3:
      # Green guide sign with unrelated white digits
      canvas[12:60, 6:54] = (18, int(rng.integers(105, 155)), int(rng.integers(55, 95)))
      _draw_bitmap_text(canvas, str(rng.choice(["5", "90", "405", "520"])), raw_w // 2, raw_h // 2, 2, 2, (240, 240, 240))
    else:
      # Random outdoor foliage / asphalt / building noise
      noise = rng.normal(bg.astype(np.float32), rng.uniform(18.0, 50.0), size=canvas.shape)
      canvas = np.clip(noise, 0, 255).astype(np.uint8)

    resized = _resize_rgb(canvas, out_hw)
    return _apply_common_augmentations(resized, rng, night_prob=0.25, blur_prob=0.30, lowres_prob=0.35, rotate_deg=12.0)

  # Positive US MUTCD R2-1 Speed Limit sign (white retroreflective plate, black border, SPEED LIMIT + digits)
  pad_x = int(rng.integers(3, 10))
  pad_y = int(rng.integers(3, 10))
  sx1, sx2 = pad_x, raw_w - pad_x
  sy1, sy2 = pad_y, raw_h - pad_y

  plate_tone = int(rng.integers(215, 252)) if not is_night else int(rng.integers(185, 245))
  plate_rgb = (
    max(0, min(255, plate_tone + int(rng.integers(-6, 6)))),
    max(0, min(255, plate_tone + int(rng.integers(-6, 6)))),
    max(0, min(255, plate_tone + int(rng.integers(-10, 6)))),
  )
  ink = int(rng.integers(8, 42))
  ink_rgb = (ink, ink, ink)

  used_pil_text = False
  try:
    from PIL import Image, ImageDraw  # type: ignore[import-not-found]
    pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil)
    sign_w = sx2 - sx1
    sign_h = sy2 - sy1

    # Outer white rounded rectangle + crisp black MUTCD border
    draw.rounded_rectangle([sx1, sy1, sx2, sy2], radius=4, fill=plate_rgb, outline=ink_rgb, width=1)
    draw.rounded_rectangle([sx1 + 2, sy1 + 2, sx2 - 2, sy2 - 2], radius=3, outline=ink_rgb, width=2)

    hdr_font = _get_pil_font(max(7, int(sign_h * 0.16)))
    num_font = _get_pil_font(max(18, int(sign_h * 0.48)))
    cx = (sx1 + sx2) * 0.5

    if hdr_font is not None and num_font is not None:
      draw.text((cx, sy1 + sign_h * 0.16), "SPEED", fill=ink_rgb, font=hdr_font, anchor="mm")
      draw.text((cx, sy1 + sign_h * 0.32), "LIMIT", fill=ink_rgb, font=hdr_font, anchor="mm")
      draw.text((cx, sy1 + sign_h * 0.68), str(mph), fill=ink_rgb, font=num_font, anchor="mm")
      used_pil_text = True
      canvas = np.array(pil, dtype=np.uint8, copy=True)
  except ImportError:
    pass

  if not used_pil_text:
    canvas[sy1:sy2, sx1:sx2] = plate_rgb
    canvas[sy1 + 2:sy1 + 4, sx1 + 2:sx2 - 2] = ink_rgb
    canvas[sy2 - 4:sy2 - 2, sx1 + 2:sx2 - 2] = ink_rgb
    canvas[sy1 + 2:sy2 - 2, sx1 + 2:sx1 + 4] = ink_rgb
    canvas[sy1 + 2:sy2 - 2, sx2 - 4:sx2 - 2] = ink_rgb
    cx_i = (sx1 + sx2) // 2
    sign_h = sy2 - sy1
    _draw_bitmap_text(canvas, "SPEED", cx_i, sy1 + int(sign_h * 0.17), 1, 1, ink_rgb)
    _draw_bitmap_text(canvas, "LIMIT", cx_i, sy1 + int(sign_h * 0.32), 1, 1, ink_rgb)
    _draw_bitmap_text(canvas, str(mph), cx_i, sy1 + int(sign_h * 0.69), 3, 3, ink_rgb)

  # Optional partial edge occlusion (tree branch / sign post / shadow stripe)
  if rng.random() < 0.22:
    occ_w = int(rng.integers(3, 9))
    occ_rgb = (int(rng.integers(20, 65)), int(rng.integers(30, 80)), int(rng.integers(20, 60)))
    if rng.random() < 0.5:
      canvas[:, :occ_w] = occ_rgb
    else:
      canvas[:, raw_w - occ_w:] = occ_rgb

  if rng.random() < 0.25:
    # Diagonal shadow cast across part of the sign face
    yy, xx = np.mgrid[:raw_h, :raw_w]
    offset = float(rng.uniform(-raw_w * 0.5, raw_w * 0.7))
    shadow = (xx + yy * float(rng.uniform(0.4, 1.4))) < (raw_w + offset)
    canvas = np.where(shadow[..., None], (canvas.astype(np.float32) * float(rng.uniform(0.55, 0.80))).astype(np.uint8), canvas)

  resized = _resize_rgb(canvas, out_hw)
  return _apply_common_augmentations(
    resized,
    rng,
    night_prob=0.15,
    blur_prob=0.28,
    lowres_prob=0.35,
    rotate_deg=7.0,
    perspective_prob=0.35,
  )


def _load_rgb_crop_file(path: Path, out_hw: tuple[int, int]) -> np.ndarray | None:
  try:
    from PIL import Image  # type: ignore[import-not-found]
    with Image.open(path) as im:
      arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return _resize_rgb(arr, out_hw)
  except Exception:
    pass
  try:
    import cv2  # type: ignore[import-not-found]
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
      return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return _resize_rgb(rgb, out_hw)
  except Exception:
    return None


def _parse_class_folder_name(folder_name: str, task: str) -> int | None:
  token = folder_name.strip().upper()
  if task == "tl":
    aliases = {
      "RED_ARROW": "RED_LEFT",
      "LEFT_RED": "RED_LEFT",
      "GREEN_ARROW": "GREEN_LEFT",
      "LEFT_GREEN": "GREEN_LEFT",
      "NONE": "UNKNOWN",
      "NEGATIVE": "UNKNOWN",
    }
    canon = aliases.get(token, token)
    if canon in STAGE2_TRAFFIC_LIGHT_CLASSES:
      return STAGE2_TRAFFIC_LIGHT_CLASSES.index(canon)
    return None

  # Speed limit class folder parsing ("0", "NONE", "NEGATIVE", "25", "MPH_25", "SPEED_25")
  if token in ("0", "NONE", "NEGATIVE", "NEG", "BG", "OTHER"):
    return 0
  cleaned = token.replace("MPH_", "").replace("SPEED_", "").replace("SL_", "").replace("MPH", "").strip("_ ")
  try:
    val = int(cleaned)
  except ValueError:
    return None
  if val in STAGE2_SPEED_LIMIT_CLASSES_MPH:
    return STAGE2_SPEED_LIMIT_CLASSES_MPH.index(val)
  return None


def load_real_crops(crops_dir: Path, task: str, out_hw: tuple[int, int]) -> list[tuple[np.ndarray, int]]:
  """Load real WA mined crops organized as `<crops_dir>/<tl|sl>/<class_name>/*.png` or `<crops_dir>/<class_name>/*.png`."""
  root = Path(crops_dir)
  if not root.is_dir():
    return []

  sub_candidates = (root / task, root / f"stage2_{task}", root)
  scan_dir = root
  for cand in sub_candidates:
    if cand.is_dir() and any(
      p.is_dir() and _parse_class_folder_name(p.name, task) is not None for p in cand.iterdir()
    ):
      scan_dir = cand
      break

  samples: list[tuple[np.ndarray, int]] = []
  for class_dir in sorted(scan_dir.iterdir()):
    if not class_dir.is_dir():
      continue
    class_idx = _parse_class_folder_name(class_dir.name, task)
    if class_idx is None:
      continue
    for img_path in sorted(class_dir.iterdir()):
      if img_path.suffix.lower() not in _IMAGE_EXTS:
        continue
      crop = _load_rgb_crop_file(img_path, out_hw)
      if crop is not None:
        samples.append((crop, class_idx))
  return samples


def build_stage2_dataset_arrays(
  task: str,
  *,
  bootstrap_synthetic: bool = True,
  samples_per_class: int = 300,
  crops_dir: Path | None = None,
  real_oversample: int = 3,
  seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, int, int]:
  """Build NCHW float32 `[N, 3, H, W]` in `[0..1]` and int64 labels `[N]`, returning `(X, y, n_synth, n_real)`."""
  norm_task = _normalize_task_name(task)
  out_hw = DEFAULT_STAGE2_TL_INPUT_HW if norm_task == "tl" else DEFAULT_STAGE2_SL_INPUT_HW
  rng = np.random.default_rng(seed)

  images: list[np.ndarray] = []
  labels: list[int] = []
  n_synth = 0
  n_real = 0

  if bootstrap_synthetic and samples_per_class > 0:
    if norm_task == "tl":
      for class_idx, cls_name in enumerate(STAGE2_TRAFFIC_LIGHT_CLASSES):
        for _ in range(int(samples_per_class)):
          images.append(generate_synthetic_tl_crop(cls_name, rng, out_hw=out_hw))
          labels.append(class_idx)
          n_synth += 1
    else:
      for class_idx, mph in enumerate(STAGE2_SPEED_LIMIT_CLASSES_MPH):
        for _ in range(int(samples_per_class)):
          images.append(generate_synthetic_sl_crop(mph, rng, out_hw=out_hw))
          labels.append(class_idx)
          n_synth += 1

  if crops_dir is not None:
    real_samples = load_real_crops(crops_dir, norm_task, out_hw=out_hw)
    n_real = len(real_samples)
    repeat = max(1, int(real_oversample)) if bootstrap_synthetic else 1
    for _ in range(repeat):
      for crop_rgb, cls_idx in real_samples:
        images.append(crop_rgb)
        labels.append(cls_idx)

  if not images:
    raise ValueError(f"No training samples found for task '{norm_task}' (enable --bootstrap-synthetic or pass --crops-dir)")

  arr_nhwc = np.stack(images, axis=0).astype(np.float32) * (1.0 / 255.0)
  arr_nchw = np.ascontiguousarray(np.transpose(arr_nhwc, (0, 3, 1, 2)), dtype=np.float32)
  y = np.asarray(labels, dtype=np.int64)
  return arr_nchw, y, n_synth, n_real


if nn is not None:
  class _DepthwiseSeparableBlock(nn.Module):
    """Standard MobileNetV1 depthwise-separable conv block (100% opset-12 cv2.dnn safe)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
      super().__init__()
      self.block = nn.Sequential(
        nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
        nn.BatchNorm2d(in_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
      )

    def forward(self, x: Any) -> Any:
      return self.block(x)


  class Stage2TinyNet(nn.Module):
    """Compact depthwise-separable CNN (< 0.3 MB FP32 ONNX, < 3 ms SD845 CPU) using only cv2.dnn-safe ops.

    Strictly restricted to `Conv2d`, `BatchNorm2d`, `ReLU`, `AdaptiveAvgPool2d((1, 1))`, `Flatten`,
    and `Linear` (plus train-only `Dropout`) so OpenCV 4.11+ `cv2.dnn.readNetFromONNX` and
    ONNX Runtime both execute opset-12 graphs with machine-precision parity.
    """

    def __init__(self, num_classes: int, width_mult: float = 1.0, dropout: float = 0.15) -> None:
      super().__init__()

      def _c(base: int) -> int:
        return max(8, int(round(base * width_mult / 8.0)) * 8)

      c0 = _c(24)
      c1 = _c(48)
      c2 = _c(64)
      c3 = _c(96)
      c4 = _c(128)
      c5 = _c(160)

      self.features = nn.Sequential(
        nn.Conv2d(3, c0, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(c0),
        nn.ReLU(inplace=True),
        _DepthwiseSeparableBlock(c0, c1, stride=2),
        _DepthwiseSeparableBlock(c1, c2, stride=1),
        _DepthwiseSeparableBlock(c2, c3, stride=2),
        _DepthwiseSeparableBlock(c3, c4, stride=2),
        _DepthwiseSeparableBlock(c4, c5, stride=1),
      )
      self.pool = nn.AdaptiveAvgPool2d((1, 1))
      self.flatten = nn.Flatten(1)
      self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()
      self.classifier = nn.Linear(c5, int(num_classes))

    def forward(self, x: Any) -> Any:
      x = self.features(x)
      x = self.pool(x)
      x = self.flatten(x)
      x = self.dropout(x)
      return self.classifier(x)
else:  # pragma: no cover
  class Stage2TinyNet:  # type: ignore[no-redef]
    def __init__(self, *args: Any, **kwargs: Any) -> None:
      raise RuntimeError("PyTorch (`torch`) is required to instantiate Stage2TinyNet.")


def _normalize_task_name(task: str) -> str:
  tok = task.strip().lower()
  if tok in ("tl", "stage2_tl", "traffic_light"):
    return "tl"
  if tok in ("sl", "stage2_sl", "speed_limit"):
    return "sl"
  if tok == "all":
    return "all"
  raise ValueError(f"Unsupported task '{task}'. Choose 'tl', 'sl', or 'all'.")


def resolve_torch_device(device_spec: str = "auto") -> str:
  if torch is None:
    raise RuntimeError("PyTorch (`torch`) is not installed in this environment.")
  spec = device_spec.strip().lower()
  if spec == "auto":
    return "cuda" if torch.cuda.is_available() else "cpu"
  if spec.startswith("cuda") and not torch.cuda.is_available():
    return "cpu"
  return spec


def export_stage2_to_onnx(
  model: Any,
  output_path: Path,
  input_hw: tuple[int, int],
  *,
  opset: int = DEFAULT_STAGE2_ONNX_OPSET,
) -> Path:
  """Export a trained `Stage2TinyNet` to static-shape FP32 ONNX opset 12 compatible with `cv2.dnn` and ORT."""
  if torch is None:
    raise RuntimeError("PyTorch (`torch`) is required to export ONNX models.")

  dst = Path(output_path)
  dst.parent.mkdir(parents=True, exist_ok=True)
  model_cpu = model.to("cpu").eval()
  dummy = torch.zeros((1, 3, int(input_hw[0]), int(input_hw[1])), dtype=torch.float32)

  export_kwargs: dict[str, Any] = {
    "export_params": True,
    "opset_version": int(opset),
    "do_constant_folding": True,
    "input_names": ["input"],
    "output_names": ["logits"],
  }
  if "dynamo" in inspect.signature(torch.onnx.export).parameters:
    # Legacy TorchScript exporter emits clean opset-12 static graphs with folded BatchNorms
    # that OpenCV 4.11+ `cv2.dnn.readNetFromONNX` loads with zero unsupported ops.
    export_kwargs["dynamo"] = False

  with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    torch.onnx.export(model_cpu, (dummy,), str(dst), **export_kwargs)

  return dst


@dataclass
class Stage2TrainConfig:
  task: str = "all"
  output_dir: Path = Path("models")
  bootstrap_synthetic: bool = True
  crops_dir: Path | None = None
  device: str = "auto"
  epochs: int = 10
  samples_per_class: int = 300
  batch_size: int = 64
  lr: float = 2e-3
  weight_decay: float = 1e-4
  val_split: float = 0.15
  width_mult: float = 1.0
  seed: int = 42
  bench_runs: int = 30
  update_manifest: bool = False


@dataclass
class Stage2TaskReport:
  task: str
  model_path: str
  device: str
  input_hw: list[int]
  num_classes: int
  epochs: int
  synthetic_samples: int
  real_samples: int
  train_samples: int
  val_samples: int
  best_val_acc: float
  final_train_loss: float
  train_seconds: float
  size_bytes: int
  sha256: str
  validation: dict[str, Any] = field(default_factory=dict)
  ort_bench_ms: dict[str, float] = field(default_factory=dict)
  cv2_bench_ms: dict[str, float] = field(default_factory=dict)

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)


def _stratified_train_val_split(
  y: np.ndarray,
  val_split: float,
  seed: int,
) -> tuple[np.ndarray, np.ndarray]:
  rng = np.random.default_rng(seed)
  train_idx: list[int] = []
  val_idx: list[int] = []
  for cls_id in np.unique(y):
    cls_indices = np.where(y == cls_id)[0]
    rng.shuffle(cls_indices)
    n_val = max(1, int(round(len(cls_indices) * val_split))) if len(cls_indices) >= 2 else 0
    val_idx.extend(int(i) for i in cls_indices[:n_val])
    train_idx.extend(int(i) for i in cls_indices[n_val:])
  rng.shuffle(train_idx)
  rng.shuffle(val_idx)
  return np.asarray(train_idx, dtype=np.int64), np.asarray(val_idx, dtype=np.int64)


def train_stage2_task(task: str, config: Stage2TrainConfig) -> Stage2TaskReport:
  """Train, export, validate (ORT + cv2.dnn), and benchmark one Stage-2 task (`tl` or `sl`)."""
  if torch is None or nn is None or DataLoader is None or TensorDataset is None:
    raise RuntimeError("PyTorch (`torch`) is required to train Stage-2 classifiers.")

  norm_task = _normalize_task_name(task)
  if norm_task == "all":
    raise ValueError("Pass 'tl' or 'sl' to train_stage2_task (or call train_stage2_all).")

  input_hw = DEFAULT_STAGE2_TL_INPUT_HW if norm_task == "tl" else DEFAULT_STAGE2_SL_INPUT_HW
  num_classes = len(STAGE2_TRAFFIC_LIGHT_CLASSES) if norm_task == "tl" else len(STAGE2_SPEED_LIMIT_CLASSES_MPH)
  model_name = DEFAULT_STAGE2_TL_MODEL_NAME if norm_task == "tl" else DEFAULT_STAGE2_SL_MODEL_NAME
  stage_key = "stage2_tl" if norm_task == "tl" else "stage2_sl"

  random.seed(config.seed)
  np.random.seed(config.seed)
  torch.manual_seed(config.seed)

  device_str = resolve_torch_device(config.device)
  device = torch.device(device_str)

  t_start = time.perf_counter()
  x_all, y_all, n_synth, n_real = build_stage2_dataset_arrays(
    norm_task,
    bootstrap_synthetic=config.bootstrap_synthetic,
    samples_per_class=config.samples_per_class,
    crops_dir=config.crops_dir,
    seed=config.seed,
  )

  tr_idx, va_idx = _stratified_train_val_split(y_all, config.val_split, config.seed)
  x_train = torch.from_numpy(x_all[tr_idx])
  y_train = torch.from_numpy(y_all[tr_idx])
  x_val = torch.from_numpy(x_all[va_idx]) if va_idx.size else x_train[:min(16, len(x_train))]
  y_val = torch.from_numpy(y_all[va_idx]) if va_idx.size else y_train[:min(16, len(y_train))]

  batch_size = max(1, min(int(config.batch_size), len(x_train)))
  train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True, drop_last=False)
  val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=max(1, min(128, len(x_val))), shuffle=False)

  model = Stage2TinyNet(num_classes=num_classes, width_mult=config.width_mult).to(device)
  optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.lr), weight_decay=float(config.weight_decay))
  epochs = max(1, int(config.epochs))
  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
  criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

  best_val_acc = -1.0
  best_state: dict[str, Any] | None = None
  final_train_loss = 0.0

  for _epoch in range(epochs):
    model.train()
    running_loss = 0.0
    seen = 0
    for bx, by in train_loader:
      bx = bx.to(device)
      by = by.to(device)
      optimizer.zero_grad(set_to_none=True)
      logits = model(bx)
      loss = criterion(logits, by)
      loss.backward()
      optimizer.step()
      running_loss += float(loss.item()) * int(by.shape[0])
      seen += int(by.shape[0])
    scheduler.step()
    final_train_loss = running_loss / max(1, seen)

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
      for vx, vy in val_loader:
        vx = vx.to(device)
        vy = vy.to(device)
        preds = torch.argmax(model(vx), dim=1)
        correct += int((preds == vy).sum().item())
        total += int(vy.shape[0])
    val_acc = correct / max(1, total)
    if val_acc >= best_val_acc:
      best_val_acc = val_acc
      best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

  if best_state is not None:
    model.load_state_dict(best_state)

  train_seconds = time.perf_counter() - t_start

  out_dir = Path(config.output_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  model_path = out_dir / model_name
  export_stage2_to_onnx(model, model_path, input_hw=input_hw, opset=DEFAULT_STAGE2_ONNX_OPSET)

  val_res = validate_stage2_onnx(
    model_path,
    task=stage_key,
    expected_input_hw=input_hw,
    expected_num_classes=num_classes,
    expected_opset=DEFAULT_STAGE2_ONNX_OPSET,
    require_ort=True,
    require_cv2_dnn=True,
  )
  if not val_res.ok:
    raise RuntimeError(f"Exported Stage-2 model failed validation ({model_path}): {val_res.error}")

  input_shape = (1, 3, int(input_hw[0]), int(input_hw[1]))
  ort_bench: dict[str, float] = {}
  cv2_bench: dict[str, float] = {}
  bench_runs = max(1, int(config.bench_runs))
  warmup_runs = min(5, bench_runs)
  try:
    b_ort = benchmark_onnx_cpu(model_path, input_shape=input_shape, warmup_runs=warmup_runs, bench_runs=bench_runs)
    ort_bench = {"mean_ms": round(b_ort.mean_ms, 3), "p95_ms": round(b_ort.p95_ms, 3), "fps": round(b_ort.fps, 1)}
  except Exception:
    pass
  try:
    b_cv2 = benchmark_cv2_dnn_cpu(model_path, input_shape=input_shape, warmup_runs=warmup_runs, bench_runs=bench_runs)
    cv2_bench = {"mean_ms": round(b_cv2.mean_ms, 3), "p95_ms": round(b_cv2.p95_ms, 3), "fps": round(b_cv2.fps, 1)}
  except Exception:
    pass

  if config.update_manifest:
    manifest_path = out_dir / "model_manifest.json"
    manifest = load_manifest(manifest_path) if manifest_path.is_file() else ModelManifest()
    entry = create_stage2_manifest_entry(
      model_path,
      stage_key,
      base_dir=out_dir,
      expected_latency_ms_cpu=float(cv2_bench.get("mean_ms", ort_bench.get("mean_ms", 0.0))),
    )
    manifest.upsert_artifact(entry)
    save_manifest(manifest, manifest_path)

  return Stage2TaskReport(
    task=stage_key,
    model_path=str(model_path),
    device=device_str,
    input_hw=[int(input_hw[0]), int(input_hw[1])],
    num_classes=num_classes,
    epochs=epochs,
    synthetic_samples=n_synth,
    real_samples=n_real,
    train_samples=int(len(x_train)),
    val_samples=int(len(x_val)),
    best_val_acc=round(float(best_val_acc), 4),
    final_train_loss=round(float(final_train_loss), 4),
    train_seconds=round(float(train_seconds), 3),
    size_bytes=val_res.size_bytes,
    sha256=val_res.sha256,
    validation=asdict(val_res),
    ort_bench_ms=ort_bench,
    cv2_bench_ms=cv2_bench,
  )


def train_stage2_all(config: Stage2TrainConfig) -> dict[str, Any]:
  """Train requested Stage-2 task(s) (`tl`, `sl`, or `all`) and return a JSON-serializable summary."""
  norm = _normalize_task_name(config.task)
  tasks = ("tl", "sl") if norm == "all" else (norm,)
  reports: dict[str, dict[str, Any]] = {}
  for t in tasks:
    rep = train_stage2_task(t, config)
    reports[rep.task] = rep.to_dict()
  return {
    "status": "ok",
    "device": resolve_torch_device(config.device),
    "output_dir": str(Path(config.output_dir)),
    "tasks": reports,
  }


def _build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    prog="flywheel.train_stage2",
    description="Train & export CPU FP32 opset-12 Stage-2 ONNX classifiers (Traffic Lights + US Speed Limits).",
  )
  parser.add_argument("--task", choices=("all", "tl", "sl", "stage2_tl", "stage2_sl"), default="all")
  parser.add_argument("--bootstrap-synthetic", action="store_true", help="Generate synthetic US MUTCD training crops")
  parser.add_argument("--crops-dir", type=Path, default=None, help="Optional directory of real WA mined crops")
  parser.add_argument("--output-dir", type=Path, default=Path("models"))
  parser.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda")
  parser.add_argument("--epochs", type=int, default=10)
  parser.add_argument("--samples-per-class", type=int, default=300)
  parser.add_argument("--batch-size", type=int, default=64)
  parser.add_argument("--lr", type=float, default=2e-3)
  parser.add_argument("--val-split", type=float, default=0.15)
  parser.add_argument("--width-mult", type=float, default=1.0)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--bench-runs", type=int, default=30)
  parser.add_argument("--update-manifest", action="store_true")
  parser.add_argument("--json-out", type=Path, default=None)
  return parser


def main(argv: Sequence[str] | None = None) -> int:
  parser = _build_arg_parser()
  args = parser.parse_args(argv)
  use_synth = bool(args.bootstrap_synthetic) or (args.crops_dir is None)

  cfg = Stage2TrainConfig(
    task=args.task,
    output_dir=args.output_dir,
    bootstrap_synthetic=use_synth,
    crops_dir=args.crops_dir,
    device=args.device,
    epochs=args.epochs,
    samples_per_class=args.samples_per_class,
    batch_size=args.batch_size,
    lr=args.lr,
    val_split=args.val_split,
    width_mult=args.width_mult,
    seed=args.seed,
    bench_runs=args.bench_runs,
    update_manifest=args.update_manifest,
  )
  summary = train_stage2_all(cfg)
  payload = json.dumps(summary, indent=2)
  if args.json_out is not None:
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(payload + "\n", encoding="utf-8")
  print(payload)
  return 0


if __name__ == "__main__":
  sys.exit(main())
