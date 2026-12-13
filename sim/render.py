"""Render a run (frames.pt from smoke.py --frames) to MP4: glowing smoke, fans drawn on the frame.

    python render.py frames.pt out.mp4 [--color 9fe8ff] [--size 768] [--label "GPT-6.3"] [--target target.png]
"""
import argparse, math
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

import smoke as S


def hexrgb(h):
    return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]


def blur(x, sigma):
    r = int(sigma * 3)
    k = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32, device=x.device) ** 2 / (2 * sigma * sigma))
    k = (k / k.sum())
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))


def fan_pose(row, mode):
    a, b, ang = row[0], row[1], row[2]
    if mode == "edge":
        side = min(3, max(0, int(math.floor(a)))); f = a - side
        px, py = [(f, 1.0), (1.0, 1 - f), (1 - f, 0.0), (0.0, f)][side]
        nx, ny = [(0, -1), (-1, 0), (0, 1), (1, 0)][side]
        c, s = math.cos(ang), math.sin(ang)
        return px, py, nx * c - ny * s, nx * s + ny * c
    return a, b, math.cos(ang), math.sin(ang)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames"); ap.add_argument("out")
    ap.add_argument("--color", default="9fe8ff"); ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--label", default=""); ap.add_argument("--score", default="")
    ap.add_argument("--target"); ap.add_argument("--fps", type=int, default=30); ap.add_argument("--hold", type=float, default=2.0)
    a = ap.parse_args()
    run = torch.load(a.frames)
    dens, rows, mode = run["density"], run["fans"], run["mode"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    W = a.size; pad = 40; H = W + 96
    col = torch.tensor(hexrgb(a.color), device=dev).view(3, 1, 1)
    tgt = None
    if a.target:
        tgt = S.load_target(a.target, n=W, device=dev)[0]
        tgt = (tgt - blur(tgt[None], 1.5)[0]).abs().clamp(0, 1) * 4      # faint outline
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 34)
    except OSError:
        font = ImageFont.load_default()
    wr = imageio_ffmpeg.write_frames(a.out, (W + 2 * pad, H), fps=a.fps, codec="libx264", quality=8, macro_block_size=8)
    wr.send(None)
    T = dens.shape[0]
    for t in list(range(T)) + [T - 1] * int(a.hold * a.fps):
        d = dens[t].to(dev).float()[None, None] / 255
        d = F.interpolate(d, size=(W, W), mode="bicubic", align_corners=False).clamp(0, 1)[0]
        g = blur(d[None], W / 48)[0]
        img = (d * col + 0.6 * g * col)
        if tgt is not None:
            img = img + 0.18 * tgt
        img = (1 - torch.exp(-1.6 * img)).clamp(0, 1)                    # soft tone-map
        arr = (img.permute(1, 2, 0) * 255).to(torch.uint8).cpu().numpy()
        frame = Image.new("RGB", (W + 2 * pad, H), (5, 7, 10))
        frame.paste(Image.fromarray(arr), (pad, pad))
        dr = ImageDraw.Draw(frame)
        dr.rectangle([pad - 1, pad - 1, pad + W, pad + W], outline=(40, 46, 56))
        for r in rows:
            px, py, dx, dy = fan_pose(r, mode)
            on = r[4] <= t < r[5] and t < S.CTRL_END
            ln = 14 + 40 * r[3] / S.MAX_STRENGTH
            x0, y0 = pad + px * W, pad + py * W
            if mode == "edge":
                x0, y0 = x0 - dx * 18, y0 - dy * 18                       # sit just outside the frame
            x1, y1 = x0 + dx * ln, y0 + dy * ln
            c = (255, 220, 120) if on else (70, 76, 88)
            dr.line([x0, y0, x1, y1], fill=c, width=4 if on else 2)
            hx, hy = -dy, dx
            dr.polygon([(x1 + dx * 9, y1 + dy * 9), (x1 + hx * 6, y1 + hy * 6), (x1 - hx * 6, y1 - hy * 6)], fill=c)
        lab = a.label
        if a.score and t >= T - 1:
            lab = f"{a.label}   {a.score}"
        dr.text((pad, H - 62), lab, fill=tuple(int(255 * c) for c in hexrgb(a.color)), font=font)
        dr.text((W + pad - 120, H - 62), f"t={min(t, T - 1):3d}", fill=(120, 126, 138), font=font)
        wr.send(frame.tobytes())
    wr.close()


if __name__ == "__main__":
    main()
