"""Checks the plugin's glare against a reference convolution.

Usage: tools/.venv/bin/python tools/validate.py <input.hdr16> <output.hdr16> <psf.f32> <name>

<input> is the scene rendered without the lens flare and <output> with it (ghosts off), both
linear before tonemapping. <psf> is the plugin's glare PSF on its FFT grid (the `dump_psf` test).
Two references are built with `scipy.signal.fftconvolve`:

- full: the exact convolution at full resolution, with the PSF scaled up from grid texels to
  screen pixels. The difference from it is the plugin's whole error, including computing the
  glare at grid resolution.
- grid: the plugin's own steps on the CPU in float64: an area-average downsample to the grid's
  image region, the linear convolution there, and a cubic B-spline upsample. The difference from it is
  the GPU's arithmetic: the FFT, the channel packing, half floats.

Prints the error relative to the glare term, and writes error maps and crops to out/.
"""

import sys

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.signal import fftconvolve



def load_hdr16(path):
    raw = open(path, "rb").read()
    w, h = np.frombuffer(raw[:8], "<u4")
    rgba = np.frombuffer(raw[8:], "<f2").reshape(h, w, 4)
    return rgba[..., :3].astype(np.float64)


def load_psf(path):
    raw = open(path, "rb").read()
    n, rx, ry = np.frombuffer(raw[:12], "<u4")
    (intensity,) = np.frombuffer(raw[12:16], "<f4")
    psf = np.frombuffer(raw[16:], "<f4").reshape(n, n, 3).astype(np.float64)
    return np.fft.fftshift(psf, axes=(0, 1)), int(rx), int(ry), float(intensity)


def area_downsample(img, rx, ry):
    h, w, _ = img.shape
    out = np.empty((ry, rx, 3))
    for c in range(3):
        out[..., c] = np.asarray(
            Image.fromarray(img[..., c].astype(np.float32), "F").resize((rx, ry), Image.BOX)
        )
    return out


def bspline(img, w, h):
    """Samples `img` at the centres of a w x h grid covering the same area through a cubic
    B-spline, as the composite does: the texels are the spline's coefficients, unfiltered."""
    gh, gw, _ = img.shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    gy = (y + 0.5) * gh / h - 0.5
    gx = (x + 0.5) * gw / w - 0.5
    return np.stack(
        [
            map_coordinates(img[..., c], [gy, gx], order=3, prefilter=False, mode="nearest")
            for c in range(3)
        ],
        -1,
    )


def convolve(img, psf):
    return np.stack([fftconvolve(img[..., c], psf[..., c], mode="same") for c in range(3)], -1)


def luminance(img):
    return img @ np.array([0.2126, 0.7152, 0.0722])


def main():
    src, out, psf_path, name = sys.argv[1:5]
    image = load_hdr16(src)
    plugin = load_hdr16(out)
    psf, rx, ry, intensity = load_psf(psf_path)
    h, w, _ = image.shape
    n = psf.shape[0]
    f = w / rx

    # The PSF in screen pixels: its value at screen offset x is the grid PSF's at x / f, over f².
    half = int(np.ceil(n / 2 * f))
    y, x = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float64)
    coords = [y / f + n / 2, x / f + n / 2]
    psf_full = np.stack(
        [map_coordinates(psf[..., c], coords, order=1, mode="constant") for c in range(3)], -1
    )
    psf_full /= f * f
    full = (1 - intensity) * image + intensity * convolve(image, psf_full)

    small = area_downsample(image, rx, ry)
    # Odd-sized, so `mode="same"` keeps the centre in place.
    glare_small = convolve(small, psf[1:, 1:])
    grid = (1 - intensity) * image + intensity * bspline(glare_small, w, h)

    base = (1 - intensity) * image
    rows = []
    for label, ref in [("full", full), ("grid", grid)]:
        glare = luminance(ref - base)
        err = luminance(np.abs(plugin - ref))
        rel_l1 = err.sum() / np.abs(glare).sum()
        # Where the glare is the image: pixels where it adds at least 10% to what is there.
        visible = glare > 0.1 * luminance(base)
        rel_visible = err[visible].sum() / glare[visible].sum() if visible.any() else float("nan")
        rows.append((label, rel_l1, rel_visible, visible.mean()))
        lum_ref = luminance(ref)
        rel = err / np.maximum(lum_ref, 1e-6)
        img = np.clip(np.log10(np.maximum(rel, 1e-4)) / 4 + 1, 0, 1)
        Image.fromarray((img * 255).astype(np.uint8)).save(f"out/val-{name}-error-{label}.png")

    energy = luminance(plugin).sum() / luminance(image).sum()
    energy_full = luminance(full).sum() / luminance(image).sum()
    print(f"{name}: grid {n}, region {rx}x{ry}, scale {f:.2f}")
    for label, rel_l1, rel_visible, frac in rows:
        print(
            f"  vs {label}: error / glare (L1, luminance) {rel_l1:.4f}; "
            f"where glare is visible ({frac:.1%} of pixels) {rel_visible:.4f}"
        )
    print(f"  energy out / in: plugin {energy:.4f}, full reference {energy_full:.4f}")

    # Tonemapped crops around the brightest pixel: input, plugin, full reference.
    cy, cx = np.unravel_index(np.argmax(luminance(image)), (h, w))
    s = 160
    y0, x0 = np.clip(cy - s, 0, h - 2 * s), np.clip(cx - s, 0, w - 2 * s)

    def tone(img):
        crop = img[y0 : y0 + 2 * s, x0 : x0 + 2 * s]
        v = crop / (1 + crop)
        return (np.clip(v, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)

    strip = np.concatenate([tone(image), tone(plugin), tone(full), tone(grid)], 1)
    Image.fromarray(strip).save(f"out/val-{name}-crops.png")


if __name__ == "__main__":
    main()
