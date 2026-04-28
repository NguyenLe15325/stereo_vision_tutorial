#!/usr/bin/env python3
"""
generate_checkerboard.py — Generate a printable checkerboard pattern.

PURPOSE:
    Creates a checkerboard PNG that matches the CHECKERBOARD and SQUARE_SIZE
    constants in stereo_utils.py. Print this on A4/Letter paper and glue it
    to something flat and rigid (cardboard, clipboard, foam board).

USAGE:  python generate_checkerboard.py
OUTPUT: checkerboard.png
"""

import numpy as np
import cv2
from stereo_utils import CHECKERBOARD, SQUARE_SIZE

# ── Settings ─────────────────────────────────────────────────────────
# CHECKERBOARD = (9, 6) means 9x6 inner corners → 10x7 squares
COLS = CHECKERBOARD[0] + 1   # 10 squares wide
ROWS = CHECKERBOARD[1] + 1   # 7 squares tall

# Pixels per square (300 DPI, 25mm square → ~295 px; we round to 100 for simplicity)
PX_PER_SQUARE = 100

# Add a white border so corners aren't at the paper edge
BORDER = PX_PER_SQUARE

# ── Generate ─────────────────────────────────────────────────────────
width  = COLS * PX_PER_SQUARE + 2 * BORDER
height = ROWS * PX_PER_SQUARE + 2 * BORDER

img = np.ones((height, width), dtype=np.uint8) * 255  # white background

for row in range(ROWS):
    for col in range(COLS):
        if (row + col) % 2 == 0:
            x1 = BORDER + col * PX_PER_SQUARE
            y1 = BORDER + row * PX_PER_SQUARE
            x2 = x1 + PX_PER_SQUARE
            y2 = y1 + PX_PER_SQUARE
            img[y1:y2, x1:x2] = 0  # black square

# Add label text below the board
label = f"{CHECKERBOARD[0]}x{CHECKERBOARD[1]} inner corners, {int(SQUARE_SIZE*1000)}mm squares"
cv2.putText(img, label, (BORDER, height - BORDER // 3),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, 128, 1)

output = "checkerboard.png"
cv2.imwrite(output, img)

print(f"Saved: {output}  ({width}x{height} px)")
print(f"Pattern: {COLS}x{ROWS} squares = {CHECKERBOARD[0]}x{CHECKERBOARD[1]} inner corners")
print(f"Square size: {int(SQUARE_SIZE * 1000)} mm")
print()
print("IMPORTANT:")
print("  1. Print at actual size (no scaling/fit-to-page)")
print("  2. Measure a printed square — it should be exactly {:.0f} mm".format(SQUARE_SIZE * 1000))
print("  3. If it's different, update SQUARE_SIZE in stereo_utils.py to match")
print("  4. Glue it to something FLAT and RIGID (cardboard, clipboard, foam board)")
