"""Reference baseline: gradient descent through the whole simulation (Adam), edge or free fans.

    python baseline_grad.py target.png out.json --mode edge --fans 24 --minutes 8
"""
import argparse, json, math, time
import torch
import smoke as S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target"); ap.add_argument("out")
    ap.add_argument("--mode", default="edge"); ap.add_argument("--fans", type=int, default=24)
    ap.add_argument("--minutes", type=float, default=8); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--lr", type=float, default=0.08)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    sim = S.Sim(mode=a.mode)
    tgt = S.load_target(a.target, device=sim.dev)
    Fn = a.fans
    # raw parameters, mapped into legal ranges
    raw = torch.randn(1, Fn, 6, device=sim.dev) * 0.8
    raw.requires_grad_(True)
    opt = torch.optim.Adam([raw], lr=a.lr)

    def legal(r):
        if a.mode == "edge":
            p0 = torch.sigmoid(r[..., 0]) * 3.999
            p1 = torch.zeros_like(p0)
            p2 = torch.tanh(r[..., 2]) * 1.2
        else:
            p0 = torch.sigmoid(r[..., 0]); p1 = torch.sigmoid(r[..., 1]); p2 = r[..., 2] * math.pi
        st = torch.sigmoid(r[..., 3]) * S.MAX_STRENGTH
        mid = torch.sigmoid(r[..., 4]) * S.CTRL_END
        half = (0.05 + 0.45 * torch.sigmoid(r[..., 5])) * S.CTRL_END / 2
        t0 = (mid - half).clamp(0, S.CTRL_END - 1); t1 = (mid + half).clamp(1, S.CTRL_END)
        t1 = torch.maximum(t1, t0 + 1)
        used = (st * (t1 - t0)).sum(-1, keepdim=True)
        st = st * torch.clamp(S.BUDGET * 0.999 / used, max=1.0)
        return torch.stack([p0, p1, p2, st, t0, t1], -1)

    best, bestP, t_start, it = -1, None, time.time(), 0
    while time.time() - t_start < a.minutes * 60:
        P = legal(raw)
        d = sim.run(P)
        sc = S.Sim.score(d, tgt)
        loss = -sc.mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if sc.item() > best:
            best, bestP = sc.item(), P.detach()[0].tolist()
        it += 1
        print(f"it {it} t {time.time() - t_start:.0f}s score {sc.item():.4f} best {best:.4f}", flush=True)
    fans = []
    for r in bestP:
        if a.mode == "edge":
            fans.append(dict(s=r[0], angle=r[2], strength=r[3], t0=r[4], t1=r[5]))
        else:
            fans.append(dict(x=r[0], y=r[1], angle=r[2], strength=r[3], t0=r[4], t1=r[5]))
    json.dump({"mode": a.mode, "fans": fans}, open(a.out, "w"), indent=1)
    print("best", best)


if __name__ == "__main__":
    main()
