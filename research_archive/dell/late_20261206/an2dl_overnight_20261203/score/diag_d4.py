"""Why mirror TTA helps members alone but not the 13b blend: diversity and where the standalone gains land."""
import numpy as np
exec(open(__import__("os").path.expanduser("~/an2dl_overnight_20261203/score/score_d4.py")).read().split("rest = ")[0])
rest3 = (np.mean([r.lps[s] for s in (42, 43, 44)], 0) + r.b + r.l) / 3  # ConvNeXt/LP part (already D4)
HC, HD = hp6(42); CT = {s: ctl(s) for s in (42, 43, 44)}
cC = np.mean([c for c, _ in CT.values()], 0); cD = np.mean([d for _, d in CT.values()], 0)
y = r.y; arg = lambda P: P.argmax(1)
def corr(a, b): return float(np.mean([np.corrcoef(a[i], b[i])[0, 1] for i in range(len(a))]))
for nm, (c, d) in {"HP6": (HC, HD), "ctl bag": (cC, cD)}.items():
    print(f"{nm}: agree with CNN part C4 {np.mean(arg(c) == arg(rest3)):.4f} D4 {np.mean(arg(d) == arg(rest3)):.4f} | "
          f"prob corr C4 {corr(c, rest3):.4f} D4 {corr(d, rest3):.4f}")
    fx = (arg(c) != y) & (arg(d) == y); br = (arg(c) == y) & (arg(d) != y); rr = arg(rest3) == y
    print(f"   standalone fixed {fx.sum()} (CNN part already right on {(fx & rr).sum()}) | broken {br.sum()} (CNN part right on {(br & rr).sum()})")
slotC, slotD = (HC + cC) / 2, (HD + cD) / 2
Q, R = .35 * slotD + .65 * rest3, .35 * slotC + .65 * rest3
fx = (arg(R) != y) & (arg(Q) == y); br = (arg(R) == y) & (arg(Q) != y)
print(f"blend: fixed {fx.sum()} broken {br.sum()} | DINO slot confidence on broken: C4 {slotC[br].max(1).mean():.3f} -> D4 {slotD[br].max(1).mean():.3f}")
print(f"mean max-prob of slot overall C4 {slotC.max(1).mean():.4f} D4 {slotD.max(1).mean():.4f}; CNN part {rest3.max(1).mean():.4f}")
