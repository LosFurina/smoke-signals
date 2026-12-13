"""Smoke Signals v1 — GPU smoke simulator (PyTorch), batched and differentiable.

A plume rises from a fixed source. Contestants place timed fans. After the last fan stops,
the smoke drifts on its own; the final density is compared with a target image.

    python smoke.py score controls.json target.png [--frames DIR] [--mode edge|free]
    python smoke.py plume target.png --frames DIR          # no fans, for a look at the plume

Library use (for search / gradients):
    sim = Sim(); d = sim.run(params)   # params: (B, F, 6) tensor, requires_grad OK
    s = sim.score(d, target)           # (B,) soft IoU
"""
import json, math, sys
import torch
import torch.nn.functional as F

# ---- rules (v1 draft) -------------------------------------------------------
N = 256            # grid
STEPS = 300        # simulated steps; score uses the last one
CTRL_END = 220     # fans may run only in [0, CTRL_END)
SRC_END = 80       # source emits during [0, SRC_END)
MAX_FANS = 32
BUDGET = 2400.0    # sum of strength * (t1 - t0)
MAX_STRENGTH = 40.0
# ---- physics ------------------------------------------------------------------
BUOY = 0.012       # upward accel per unit density (cells/step^2 at 256^2); was 0.035
VORT = 0.1         # vorticity confinement; was 0.25
DECAY = 0.999      # density decay per step
VISC = 0.0         # velocity diffusion per step (explicit 5-point, keep <= 0.24); 0 = off
DRAG = 1.0         # velocity multiplier per step; 1 = off (0.97-0.985 tested 12-13: plume no longer reaches the target, worse)
SRC_POS = (0.5, 0.9)
SRC_R = 0.05       # was 0.035
SRC_RATE = 0.4     # was 0.25: ~12k cells of smoke at the end vs ~6.9k target cells (was 2k: IoU capped near 0.3)
SRC_UP = 1.0       # initial upward speed in the source (cells/step)
FAN_W = 0.02       # jet half-width (fraction of domain); was 0.025
FAN_L = 0.30       # jet reach before decaying (edge mode); was 0.10
FAN_GAIN = 0.025   # strength -> accel (cells/step^2 at 256^2); was 0.004

# experiment overrides: SMOKE_OVR="BUOY=0.012,VORT=0.1"
import os as _os
for _kv in filter(None, _os.environ.get("SMOKE_OVR", "").split(",")):
    _k, _v = _kv.split("=")
    assert _k in globals(), _k
    globals()[_k] = type(globals()[_k])(float(_v))


class Sim:
    def __init__(self, n=N, steps=STEPS, device=None, mode="edge"):
        self.n, self.steps, self.mode = n, steps, mode
        self.sc = n / 256.0     # rules are stated for 256^2; velocities are cells/step, so they scale with n
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        c = (torch.arange(n, device=self.dev, dtype=torch.float32) + 0.5) / n
        self.Y, self.X = torch.meshgrid(c, c, indexing="ij")         # y down, x right, in [0,1]
        gy, gx = self.Y * 2 - 1, self.X * 2 - 1
        self.base = torch.stack([gx, gy], -1)[None]                  # (1,n,n,2) for grid_sample
        self.srcv = None
        self.src = (((self.X - SRC_POS[0]) ** 2 + (self.Y - SRC_POS[1]) ** 2) < SRC_R ** 2).float()[None, None]
        # Neumann Poisson via mirrored FFT (compact 5-point Laplacian)
        k = torch.arange(2 * n, device=self.dev, dtype=torch.float32)
        lam = 2 * torch.cos(math.pi * k / n) - 2
        L = lam[:, None] + lam[None, : n + 1]
        L[0, 0] = 1.0
        self.invL = 1.0 / L
        self.invL[0, 0] = 0.0

    # -- operators --
    def advect(self, f, u, v, pad):
        g = self.base - torch.stack([u[:, 0], v[:, 0]], -1) * (2.0 / self.n)
        return F.grid_sample(f, g, mode="bilinear", padding_mode=pad, align_corners=False)

    def project(self, u, v):
        # MAC-style: u[i] sits on the right face of cell i, v[j] on the bottom face of cell j.
        # The right/bottom wall faces are the last column/row (forced to 0); the left/top wall faces are implicit zeros.
        n = self.n
        u = torch.cat([u[..., :-1], torch.zeros_like(u[..., -1:])], -1)
        v = torch.cat([v[..., :-1, :], torch.zeros_like(v[..., -1:, :])], -2)
        div = (u - F.pad(u, (1, 0, 0, 0))[..., :, :-1]) + (v - F.pad(v, (0, 0, 1, 0))[..., :-1, :])
        m = torch.cat([div, div.flip(-1)], -1)
        m = torch.cat([m, m.flip(-2)], -2)
        p = torch.fft.irfft2(torch.fft.rfft2(m) * self.invL, s=(2 * n, 2 * n))[..., :n, :n]
        # replicate pad => zero pressure gradient on the wall faces, which therefore stay 0
        u = u - (F.pad(p, (0, 1, 0, 0), mode="replicate")[..., :, 1:] - p)
        v = v - (F.pad(p, (0, 0, 0, 1), mode="replicate")[..., 1:, :] - p)
        return u, v

    def divergence(self, u, v):
        return (u - F.pad(u, (1, 0, 0, 0))[..., :, :-1]) + (v - F.pad(v, (0, 0, 1, 0))[..., :-1, :])

    def vorticity(self, u, v):
        dx = lambda f: (F.pad(f, (0, 1, 0, 0), mode="replicate")[..., :, 1:] - F.pad(f, (1, 0, 0, 0), mode="replicate")[..., :, :-1]) * 0.5
        dy = lambda f: (F.pad(f, (0, 0, 0, 1), mode="replicate")[..., 1:, :] - F.pad(f, (0, 0, 1, 0), mode="replicate")[..., :-1, :]) * 0.5
        w = dx(v) - dy(u)
        a = w.abs()
        nx, ny = dx(a), dy(a)
        mag = torch.sqrt(nx * nx + ny * ny + 1e-8)
        return VORT * self.sc * (ny / mag) * w, -VORT * self.sc * (nx / mag) * w

    # -- fans --
    def fan_fields(self, P):
        """P: (B,F,6). Returns per-fan unit force fields fx, fy: (B,F,n,n)."""
        X, Y = self.X[None, None], self.Y[None, None]
        a, b, ang = P[..., 0], P[..., 1], P[..., 2]
        if self.mode == "edge":
            # a = position along the perimeter in [0,4): 0 bottom L->R, 1 right B->T, 2 top R->L, 3 left T->B
            # b unused (keep 0); ang = deviation from the inward normal, radians in [-1.2, 1.2]
            side = torch.clamp(a.detach().floor(), 0, 3)
            f = a - side
            px = torch.where(side == 0, f, torch.where(side == 1, torch.ones_like(f), torch.where(side == 2, 1 - f, torch.zeros_like(f))))
            py = torch.where(side == 0, torch.ones_like(f), torch.where(side == 1, 1 - f, torch.where(side == 2, torch.zeros_like(f), f)))
            nx = torch.where(side == 1, -torch.ones_like(f), torch.where(side == 3, torch.ones_like(f), torch.zeros_like(f)))
            ny = torch.where(side == 0, -torch.ones_like(f), torch.where(side == 2, torch.ones_like(f), torch.zeros_like(f)))
            ca, sa = torch.cos(ang), torch.sin(ang)
            dxr, dyr = nx * ca - ny * sa, nx * sa + ny * ca
            rx, ry = X - px[..., None, None], Y - py[..., None, None]
            along = rx * dxr[..., None, None] + ry * dyr[..., None, None]
            across = -rx * dyr[..., None, None] + ry * dxr[..., None, None]
            g = torch.exp(-across ** 2 / (2 * FAN_W ** 2)) * torch.exp(-torch.relu(along) / FAN_L) * torch.sigmoid(along * 200)
        else:
            # a, b = x, y in [0,1]; ang absolute, 0 = right, pi/2 = down
            dxr, dyr = torch.cos(ang), torch.sin(ang)
            g = torch.exp(-((X - a[..., None, None]) ** 2 + (Y - b[..., None, None]) ** 2) / (2 * FAN_W ** 2))
        return g * dxr[..., None, None], g * dyr[..., None, None]

    def run(self, P, frames=None, damp=None):
        """P: (B,F,6) = a, b, angle, strength, t0, t1 (floats; times may be fractional). Returns final density (B,1,n,n)."""
        B = P.shape[0]
        fx, fy = self.fan_fields(P)
        S, T0, T1 = P[..., 3], P[..., 4], P[..., 5]
        z = torch.zeros(B, 1, self.n, self.n, device=self.dev)
        u, v, d = z, z, z
        for t in range(self.steps):
            if t < CTRL_END:
                act = (torch.clamp(t + 1 - T0, 0, 1) * torch.clamp(T1 - t, 0, 1)) * S * (FAN_GAIN * self.sc)   # (B,F)
                u = u + (act[..., None, None] * fx).sum(1, keepdim=True)
                v = v + (act[..., None, None] * fy).sum(1, keepdim=True)
            if t < SRC_END:
                d = d + SRC_RATE * self.src
                v = v * (1 - self.src) + (-SRC_UP * self.sc) * self.src
            v = v - (BUOY * self.sc) * d
            wx, wy = self.vorticity(u, v)
            u, v = u + wx, v + wy
            u, v = self.project(u, v)
            u, v = self.advect(u, u, v, "border"), self.advect(v, u, v, "border")
            u, v = self.project(u, v)
            if VISC > 0:
                lap = lambda f: F.avg_pool2d(F.pad(f, (1, 1, 1, 1), mode="replicate"), 3, 1) * 9 - F.pad(f, (1, 1, 1, 1), mode="replicate")[..., 1:-1, 1:-1] * 9
                u, v = u + VISC / 3 * lap(u), v + VISC / 3 * lap(v)      # 9-point Laplacian (sum of 8 neighbours - 8 f) / 3
            if DRAG != 1.0:
                u, v = u * DRAG, v * DRAG
            d = self.advect(d, u, v, "zeros") * DECAY
            if damp is not None:      # soft truncated BPTT: shrink the gradient flowing back through the state
                u, v, d = (x.detach() + damp * (x - x.detach()) for x in (u, v, d))
            if frames is not None:
                frames(t, d, u, v)
        return d

    @staticmethod
    def score(d, m):
        d = d.clamp(0, 1)
        return torch.minimum(d, m).sum((1, 2, 3)) / torch.maximum(d, m).sum((1, 2, 3)).clamp_min(1e-6)


def load_target(path, n=N, device="cpu"):
    from PIL import Image
    im = Image.open(path).convert("L").resize((n, n), Image.BILINEAR)
    t = torch.tensor(list(im.getdata()), dtype=torch.float32, device=device).view(1, 1, n, n) / 255.0
    return t


def load_controls(path, mode):
    c = json.load(open(path))
    fans = c["fans"] if isinstance(c, dict) else c
    errs, used, rows = [], 0.0, []
    if len(fans) > MAX_FANS:
        errs.append(f"too many fans: {len(fans)} > {MAX_FANS}")
    for k, f in enumerate(fans):
        if mode == "edge":
            a, b, ang = float(f["s"]), 0.0, float(f["angle"])
            if not (0 <= a < 4): errs.append(f"fan {k}: s must be in [0,4)")
            if not (-1.2 <= ang <= 1.2): errs.append(f"fan {k}: angle must be in [-1.2,1.2]")
        else:
            a, b, ang = float(f["x"]), float(f["y"]), float(f["angle"])
            if not (0 <= a <= 1 and 0 <= b <= 1): errs.append(f"fan {k}: x,y must be in [0,1]")
        s, t0, t1 = float(f["strength"]), float(f["t0"]), float(f["t1"])
        if not (0 <= s <= MAX_STRENGTH): errs.append(f"fan {k}: strength must be in [0,{MAX_STRENGTH}]")
        if not (0 <= t0 < t1 <= CTRL_END): errs.append(f"fan {k}: need 0 <= t0 < t1 <= {CTRL_END}")
        if not all(map(math.isfinite, (a, b, ang, s, t0, t1))): errs.append(f"fan {k}: non-finite value")
        used += s * (t1 - t0)
        rows.append([a, b, ang, s, t0, t1])
    if used > BUDGET + 1e-6:
        errs.append(f"over budget: {used:.3f} > {BUDGET}")
    return rows, used, errs


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "plume"])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--frames"); ap.add_argument("--mode", default="edge", choices=["edge", "free"])
    a = ap.parse_args()
    sim = Sim(mode=a.mode)
    if a.cmd == "plume":
        rows, used, errs = [], 0.0, []
        tgt = load_target(a.files[0], device=sim.dev)
    else:
        rows, used, errs = load_controls(a.files[0], a.mode)
        tgt = load_target(a.files[1], device=sim.dev)
        if errs:
            print("score 0.000000"); print("\n".join(errs)); return
    P = torch.tensor(rows or [[0, 0, 0, 0, 0, 1]], dtype=torch.float32, device=sim.dev)[None]
    rec = None
    if a.frames:
        import os
        os.makedirs(a.frames, exist_ok=True)
        dens = []
        rec = lambda t, d, u, v: dens.append((d[0, 0].clamp(0, 1) * 255).to(torch.uint8).cpu())
    with torch.no_grad():
        d = sim.run(P, frames=rec)
    print(f"score {Sim.score(d, tgt).item():.6f}")
    print(f"mode {a.mode} fans {len(rows)} budget_used {used:.3f} / {BUDGET}")
    if a.frames:
        torch.save({"density": torch.stack(dens), "fans": rows, "mode": a.mode}, os.path.join(a.frames, "frames.pt"))


if __name__ == "__main__":
    main()
