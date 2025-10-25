"""
Detect corrosion (rust) on a metal image using HSV color segmentation.
Place your image in the project root and name it `input.jpg` (or pass a path).
Outputs: mask.png (binary mask) and overlay.png (original with red highlight).
No OpenCV required.
"""

from PIL import Image, ImageFilter
import numpy as np
import sys
import os

# --------- User parameters ---------
INPUT_FILE = sys.argv[1] if len(sys.argv) > 1 else 'input.jpg'
MASK_OUT = 'mask.png'
OVERLAY_OUT = 'overlay.png'
STATS_OUT = 'output_stats.txt'

# HSV thresholds in PIL’s 0–255 scale
H_MIN = 5 * 255 // 360   # ~5°
H_MAX = 40 * 255 // 360  # ~40°
S_MIN = 40
V_MIN = 30

MEDIAN_FILTER_RADIUS = 2  # noise removal
# -----------------------------------

def load_image(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")
    return Image.open(path).convert('RGB')

def save_mask(mask_arr, out_path):
    mask_img = Image.fromarray((mask_arr * 255).astype(np.uint8)).convert('L')
    mask_img.save(out_path)

def make_overlay(original_img, mask_arr, out_path, alpha=0.5):
    orig = original_img.convert('RGBA')
    overlay = Image.new('RGBA', orig.size, (255, 0, 0, 0))
    mask_img = Image.fromarray((mask_arr * 255).astype(np.uint8)).convert('L')
    red_layer = Image.new('RGBA', orig.size, (255, 0, 0, int(255 * alpha)))
    overlay.paste(red_layer, (0, 0), mask_img)
    combined = Image.alpha_composite(orig, overlay)
    combined.save(out_path)

def compute_stats(mask_arr):
    total = mask_arr.size
    detected = int(mask_arr.sum())
    percent = 100.0 * detected / total
    return total, detected, percent

def main():
    print(f"\\nLoading {INPUT_FILE} ...")
    img = load_image(INPUT_FILE)
    hsv = img.convert('HSV')
    h, s, v = hsv.split()
    h_np, s_np, v_np = map(np.array, (h, s, v))

    # Threshold for rust colors
    mask = (h_np >= H_MIN) & (h_np <= H_MAX) & (s_np >= S_MIN) & (v_np >= V_MIN)
    mask_img = Image.fromarray((mask * 255).astype(np.uint8))
    mask_img = mask_img.filter(ImageFilter.MedianFilter(size=MEDIAN_FILTER_RADIUS * 2 + 1))
    mask_arr = np.array(mask_img) > 128

    save_mask(mask_arr, MASK_OUT)
    make_overlay(img, mask_arr, OVERLAY_OUT)

    total, detected, percent = compute_stats(mask_arr)
    with open(STATS_OUT, 'w') as f:
        f.write(f"Total pixels: {total}\\nDetected corrosion pixels: {detected}\\nPercent area: {percent:.4f}%\\n")

    print(f"Saved mask: {MASK_OUT}")
    print(f"Saved overlay: {OVERLAY_OUT}")
    print(f"Stats saved: {STATS_OUT}")
    print(f"Detected corrosion area: {percent:.4f}%")

if __name__ == "__main__":
    main()
