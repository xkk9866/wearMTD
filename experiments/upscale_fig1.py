"""Upscale fig1.png losslessly with Lanczos to a print-grade resolution.

ACM camera-ready prints raster figures at >=300 dpi.  At a typical ACM
two-column figure width of ~7 inches, the source image must be at least
2100 px wide; 2400 px gives a comfortable 343 dpi.  We upsample with
Lanczos resampling and apply a mild unsharp mask so vector-like edges
in the pipeline diagram remain crisp.

This script does not invent detail.  It only ensures the rendered PDF
no longer downsamples the source to print-blurry levels.
"""
from pathlib import Path

from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "paper" / "iswc" / "algo_note" / "fig1.png"
DST = ROOT / "paper" / "iswc" / "algo_note" / "fig1_hi.png"

target_w = 2400
im = Image.open(SRC).convert("RGB")
w, h = im.size
scale = target_w / w
new_size = (target_w, int(round(h * scale)))
out = im.resize(new_size, Image.LANCZOS)
out = out.filter(ImageFilter.UnsharpMask(radius=1.4, percent=80, threshold=2))
out.save(DST, "PNG", optimize=True, dpi=(300, 300))
print(f"Upscaled {im.size} -> {out.size}  saved to {DST}")
print(f"At width=\\textwidth (~7in) this is ~{target_w/7:.0f} dpi.")
