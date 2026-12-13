"""Reference baselines on the batched simulator: random sampling, sep-CMA-ES, damped-gradient Adam.

    python baseline_search.py target.pgm out.json --method es   --mode edge --fans 32 --minutes 10
    python baseline_search.py target.pgm out.json --method rand --minutes 1
    python baseline_search.py target.pgm out.json --method grad --init es.json --minutes 5

es:   population of --pop candidates per generation, one batched forward each (~64 runs/s at 256^2 on an RTX 5090 GPU).
      --sched 128:0.4,256:0.6 spends the first 40% of the time on a 128^2 grid (4x cheaper), then continues at 256^2.
grad: Adam through the whole run; --damp g multiplies the back-propagated velocity/density gradient by g every step
      (soft truncated BPTT; without it the gradient norm is ~1e15 and useless).
Fitness for es/grad = (1-bw) * IoU + bw * IoU of blurred images (--blur cells at 256^2): the blurred term gives a slope
when the smoke does not overlap the target yet. The reported/kept best is always the true score.
"""
import argparse, json, math, time
import torch
import torch.nn.functional as F
import smoke as S


def blur(x, sigma):
    r = max(1, int(sigma * 3))
    k = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32, device=x.device) ** 2 / (2 * sigma * sigma))
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))


def legal(r, mode):
    """raw (…,F,6) -> legal fan rows (…,F,6); differentiable; always within budget."""
    if mode == "edge":
        p0 = torch.remainder(r[..., 0], 4.0).clamp(0, 3.9999)     # the perimeter is a loop
        p1 = torch.zeros_like(p0)
        p2 = torch.tanh(r[..., 2]) * 1.2
    else:
        p0 = torch.sigmoid(r[..., 0]); p1 = torch.sigmoid(r[..., 1]); p2 = r[..., 2] * math.pi
    st = torch.sigmoid(r[..., 3]) * S.MAX_STRENGTH
    mid = torch.sigmoid(r[..., 4]) * S.CTRL_END
    half = (0.02 + 0.48 * torch.sigmoid(r[..., 5])) * S.CTRL_END / 2
    t0 = (mid - half).clamp(0, S.CTRL_END - 1); t1 = (mid + half).clamp(1, S.CTRL_END)
    t1 = torch.maximum(t1, t0 + 1)
    used = (st * (t1 - t0)).sum(-1, keepdim=True)
    st = st * torch.clamp(S.BUDGET * 0.999 / used, max=1.0)
    return torch.stack([p0, p1, p2, st, t0, t1], -1)


def init_raw(B, Fn, mode, dev):
    r = torch.randn(B, Fn, 6, device=dev)
    if mode == "edge":
        r[..., 0] = torch.rand(B, Fn, device=dev) * 4
    r[..., 5] -= 1.0
    return r


def raw_from_rows(rows, mode, dev):
    P = torch.tensor(rows, dtype=torch.float32, device=dev)
    lg = lambda x: torch.log(x.clamp(1e-4, 1 - 1e-4) / (1 - x.clamp(1e-4, 1 - 1e-4)))
    r = torch.zeros_like(P)
    if mode == "edge":
        r[:, 0] = P[:, 0]; r[:, 2] = torch.atanh((P[:, 2] / 1.2).clamp(-0.999, 0.999))
    else:
        r[:, 0] = lg(P[:, 0]); r[:, 1] = lg(P[:, 1]); r[:, 2] = P[:, 2] / math.pi
    r[:, 3] = lg(P[:, 3] / S.MAX_STRENGTH)
    r[:, 4] = lg((P[:, 4] + P[:, 5]) / 2 / S.CTRL_END)
    r[:, 5] = lg((((P[:, 5] - P[:, 4]) / S.CTRL_END) - 0.02) / 0.48)
    return r


class Fit:
    def __init__(self, target, n, mode, blur_sigma, bw, dev):
        self.sim = S.Sim(n=n, mode=mode, device=dev)
        self.t = S.load_target(target, n=n, device=dev)
        self.sig = blur_sigma * n / 256.0
        self.tb = blur(self.t, self.sig)
        self.bw = bw

    def __call__(self, P, damp=None):
        d = self.sim.run(P, damp=damp)
        sc = S.Sim.score(d, self.t)
        if self.bw <= 0:
            return sc, sc
        db = blur(d.clamp(0, 1) if damp is None else torch.minimum(d, 1 + 0.05 * (d - 1)).clamp_min(0), self.sig)
        sb = torch.minimum(db, self.tb).sum((1, 2, 3)) / torch.maximum(db, self.tb).sum((1, 2, 3)).clamp_min(1e-6)
        return sc, (1 - self.bw) * sc + self.bw * sb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target"); ap.add_argument("out")
    ap.add_argument("--method", default="es", choices=["rand", "es", "grad"])
    ap.add_argument("--mode", default="edge"); ap.add_argument("--fans", type=int, default=32)
    ap.add_argument("--minutes", type=float, default=10); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pop", type=int, default=64); ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--sched", default="256:1"); ap.add_argument("--blur", type=float, default=6.0); ap.add_argument("--bw", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=0.02); ap.add_argument("--damp", type=float, default=0.97)
    ap.add_argument("--init"); ap.add_argument("--res", type=int, default=256, help="grid the score is computed on (contest resolution)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Fn, mode = a.fans, a.mode
    full = Fit(a.target, a.res, mode, a.blur, a.bw, dev)
    best = {"s": -1.0, "P": None}
    t_start = time.time()
    el = lambda: time.time() - t_start
    hist = []

    def keep(sc, P, tag=""):
        i = int(sc.argmax())
        if sc[i].item() > best["s"]:
            best["s"], best["P"] = sc[i].item(), P[i].detach().tolist()
            save()

    def save():
        fans = []
        for r in best["P"]:
            if mode == "edge":
                fans.append(dict(s=r[0], angle=r[2], strength=r[3], t0=r[4], t1=r[5]))
            else:
                fans.append(dict(x=r[0], y=r[1], angle=r[2], strength=r[3], t0=r[4], t1=r[5]))
        json.dump({"mode": mode, "fans": fans, "score": best["s"], "history": hist}, open(a.out, "w"), indent=1)

    init = None
    if a.init:
        c = json.load(open(a.init)); rows, _, errs = S.load_controls(a.init, mode); assert not errs, errs
        init = raw_from_rows(rows, mode, dev); Fn = init.shape[0]

    if a.method == "rand":
        it = 0
        while el() < a.minutes * 60:
            P = legal(init_raw(a.pop, Fn, mode, dev), mode)
            with torch.no_grad(): sc, _ = full(P)
            keep(sc, P); it += 1
            hist.append([round(el(), 1), best["s"]])
            print(f"it {it} t {el():.0f}s evals {it * a.pop} mean {sc.mean().item():.4f} best {best['s']:.4f}", flush=True)

    elif a.method == "es":
        N = Fn * 6; lam = a.pop; mu = lam // 2
        w = math.log(mu + 0.5) - torch.log(torch.arange(1, mu + 1, device=dev, dtype=torch.float32)); w = w / w.sum()
        mueff = 1.0 / (w ** 2).sum().item()
        cc = 4 / (N + 4); cs = (mueff + 2) / (N + mueff + 3)
        c1 = 2 / ((N + 1.3) ** 2 + mueff); cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((N + 2) ** 2 + mueff))
        c1 *= (N + 2) / 3; cmu = min(1 - c1, cmu * (N + 2) / 3)          # sep-CMA speed-up
        damps = 1 + 2 * max(0, math.sqrt((mueff - 1) / (N + 1)) - 1) + cs; chiN = math.sqrt(N) * (1 - 1 / (4 * N) + 1 / (21 * N * N))
        m = (init if init is not None else init_raw(1, Fn, mode, dev)[0]).reshape(N).clone()
        sigma = a.sigma; C = torch.ones(N, device=dev); ps = torch.zeros(N, device=dev); pc = torch.zeros(N, device=dev)
        sched = [(int(s.split(":")[0]), float(s.split(":")[1])) for s in a.sched.split(",")]
        tot = sum(f for _, f in sched); t_end, acc = [], 0.0
        for n, f in sched:
            acc += f / tot; t_end.append(acc * a.minutes * 60)
        fits = {n: (full if n == a.res else Fit(a.target, n, mode, a.blur, a.bw, dev)) for n, _ in sched}
        gen, stage = 0, 0
        while el() < a.minutes * 60:
            while el() > t_end[stage] and stage < len(sched) - 1:
                stage += 1
                sigma = max(sigma, 0.15)
            n = sched[stage][0]
            z = torch.randn(lam, N, device=dev); y = z * C.sqrt()
            x = m + sigma * y
            P = legal(x.view(lam, Fn, 6), mode)
            with torch.no_grad(): sc, fit = fits[n](P)
            if n == a.res:
                keep(sc, P)
            elif gen % 10 == 0:                                            # low-res stage: re-score the leader at 256
                i = int(fit.argmax())
                with torch.no_grad(): s2, _ = full(P[i:i + 1])
                keep(s2, P[i:i + 1])
            idx = fit.argsort(descending=True)[:mu]
            zm = (w[:, None] * z[idx]).sum(0); ym = (w[:, None] * y[idx]).sum(0)
            m = m + sigma * ym
            ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * zm
            hs = float(ps.norm().item() / math.sqrt(1 - (1 - cs) ** (2 * (gen + 1))) / chiN < 1.4 + 2 / (N + 1))
            pc = (1 - cc) * pc + hs * math.sqrt(cc * (2 - cc) * mueff) * ym
            C = (1 - c1 - cmu) * C + c1 * pc ** 2 + cmu * (w[:, None] * y[idx] ** 2).sum(0)
            sigma = min(2.0, sigma * math.exp(cs / damps * (ps.norm().item() / chiN - 1)))
            gen += 1
            if gen % 5 == 0:
                hist.append([round(el(), 1), best["s"]])
                print(f"gen {gen} t {el():.0f}s n {n} evals {gen * lam} fit max {fit.max().item():.4f} mean {fit.mean().item():.4f} score max {sc.max().item():.4f} sigma {sigma:.3f} best256 {best['s']:.4f}", flush=True)
        with torch.no_grad():                                               # the distribution mean is often better than any sample
            P = legal(m.view(1, Fn, 6), mode); sc, _ = full(P); keep(sc, P)

    else:  # grad
        raw = (init[None].clone() if init is not None else init_raw(1, Fn, mode, dev)).requires_grad_(True)
        opt = torch.optim.Adam([raw], lr=a.lr)
        it = 0
        while el() < a.minutes * 60:
            P = legal(raw, mode)
            sc, fit = full(P, damp=a.damp if a.damp < 1 else None)
            opt.zero_grad(); (-fit.sum()).backward()
            g = raw.grad; gn = g.norm().item()
            if not math.isfinite(gn): g.zero_()
            keep(sc.detach(), P); opt.step(); it += 1
            hist.append([round(el(), 1), best["s"]])
            print(f"it {it} t {el():.0f}s score {sc.max().item():.4f} fit {fit.max().item():.4f} gnorm {gn:.3g} best {best['s']:.4f}", flush=True)
    hist.append([round(el(), 1), best["s"]]); save()
    print("best", best["s"])


if __name__ == "__main__":
    main()
