"""Figures for main.tex. Run from this folder: python make_figs.py"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from scipy.linalg import eigh_tridiagonal

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 10,
    "axes.linewidth": 0.6, "hatch.linewidth": 0.6, "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(name, bbox_inches="tight", pad_inches=0.02,
                metadata={"CreationDate": None})
    plt.close(fig)


def delone():
    rng = np.random.default_rng(7)
    pts = []
    for i in range(-1, 8):
        for j in range(-1, 6):
            pts.append((i + 0.5 * (j % 2) + rng.uniform(-.17, .17),
                        0.9 * j + rng.uniform(-.17, .17)))
    pts = np.array(pts)
    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.hypot(diff[..., 0], diff[..., 1])
    np.fill_diagonal(dist, np.inf)
    r = dist.min()
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.75))
    for ax in (a, b):
        ax.set_aspect("equal")
        ax.set_xlim(0.2, 5.8)
        ax.set_ylim(0.0, 3.8)
        ax.set_xticks([])
        ax.set_yticks([])
    for p in pts:
        a.add_patch(Circle(p, r / 2, fill=False, lw=0.6))
    a.plot(pts[:, 0], pts[:, 1], "k.", ms=5)
    mids = []
    n = len(pts)
    for i in range(n):
        for j in range(i + 1, n):
            if dist[i, j] < 2.3:
                mids.append((pts[i] + pts[j]) / 2)
    mids = np.array(mids)
    b.plot(mids[:, 0], mids[:, 1], "k.", ms=2.2)
    b.plot(pts[:, 0], pts[:, 1], "o", ms=4.5, mfc="white", mec="black", mew=0.7)
    a.set_title(r"$\mathcal{L}_0$ and balls of radius $r/2$", fontsize=10)
    b.set_title("centres of mass of nearby pairs", fontsize=10)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "delone.pdf")


def bump():
    pts = [0.0, 1.35, 2.3, 3.75, 4.8]
    gaps = np.diff(pts)
    r = gaps.min()
    x = np.linspace(-0.7, 5.5, 4000)

    def phi(t):
        s = t / (r / 2)
        out = np.zeros_like(t)
        m = np.abs(s) < 1
        out[m] = np.exp(-1.0 / (1 - s[m] ** 2))
        return out

    t = np.linspace(-r / 2, r / 2, 4001)
    norm = np.sqrt(np.sum(phi(t) ** 2) * (t[1] - t[0]))
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.0, 2.6), sharex=True)
    for p in pts:
        m = np.abs(x - p) <= r / 2
        a.plot(x[m], phi(x[m] - p) / norm, "k", lw=1.0)
        b.plot(x[m], (x[m] - p) * phi(x[m] - p) / norm, "k", lw=1.0)
    for ax in (a, b):
        ax.axhline(0, color="black", lw=0.5)
        ax.plot(pts, np.zeros(len(pts)), "k.", ms=6)
        ax.set_yticks([])
        ax.set_xticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    a.text(5.55, 0.5, r"$\varphi(x-p)$", va="center")
    b.text(5.55, 0.0, r"$(x-p)\,\varphi(x-p)$", va="center")
    save(fig, "bump.pdf")


def winding():
    k = np.array([0.95, 0.40])
    g = np.linspace(0, 6, 700)
    h = np.linspace(0, 3.6, 420)
    X, Y = np.meshgrid(g, h)
    s2, s3 = np.sqrt(2), np.sqrt(3)
    theta = (k[0] * X + k[1] * Y
             + 0.11 * np.sin(2 * np.pi * (s2 * X - 0.3 * Y) / 1.9)
             + 0.07 * np.sin(2 * np.pi * (0.4 * X + s3 * Y) / 1.7))
    fig, ax = plt.subplots(figsize=(5.4, 3.25))
    ax.contour(X, Y, theta, levels=np.arange(-1, 9), colors="black",
               linewidths=0.8, linestyles="solid")
    ax.annotate("", xy=(5.6, 0.55), xytext=(0.4, 0.55),
                arrowprops=dict(arrowstyle="->", lw=1.6, color="black"))
    ax.annotate("", xy=(0.4, 3.3), xytext=(0.4, 0.55),
                arrowprops=dict(arrowstyle="->", lw=1.6, color="black"))
    box = dict(boxstyle="square,pad=0.15", fc="white", ec="none")
    ax.text(5.45, 0.3, r"$\varepsilon_1$", bbox=box, ha="center")
    ax.text(0.17, 3.15, r"$\varepsilon_2$", bbox=box, ha="center")
    ax.set_aspect("equal")
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 3.6)
    ax.set_xticks([])
    ax.set_yticks([])
    save(fig, "winding.pdf")


def fibonacci():
    # word of the substitution a -> ab, b -> a
    w = "a"
    while len(w) < 2500:
        w = "".join("ab" if c == "a" else "a" for c in w)
    n = len(w)
    off = np.array([1.0 if c == "a" else 2.0 for c in w[:-1]])
    E = eigh_tridiagonal(np.zeros(n), off, eigvals_only=True)
    ids = (np.arange(n) + 0.5) / n
    tau = (1 + 5 ** 0.5) / 2
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    ax.plot(E, ids, "k", lw=1.0)
    gaps = np.diff(E)
    order = np.argsort(gaps)[::-1][:8]
    used = []
    for i in order:
        val = (i + 1) / n
        best = min(((abs((q / tau) % 1 - val), q) for q in range(-12, 13) if q),
                   key=lambda z: (round(z[0], 3), abs(z[1])))[1]
        m = int(np.floor(best / tau))
        lo, hi = E[i], E[i + 1]
        ax.plot([lo, 4.35], [val, val], color="black", lw=0.5, ls=(0, (4, 3)))
        num = {1: "", -1: "-"}.get(best, str(best))
        if m == 0:
            lab = r"$%s/\tau$" % (num if num not in ("", "-") else num + "1")
        elif best > 0:
            lab = r"$%s/\tau-%d$" % (num or "1", m)
        else:
            lab = r"$%d-%s/\tau$" % (-m, str(-best) if best != -1 else "1")
        ax.text(4.45, val, lab, va="center", fontsize=8.5)
        used.append((val, best, m, hi - lo, abs(best / tau - m - val)))
    ax.set_xlim(-3.2, 4.35)
    ax.set_ylim(0, 1)
    ax.set_xlabel("energy")
    ax.set_ylabel("integrated density of states")
    save(fig, "fibonacci.pdf")
    for u in sorted(used):
        print("gap at %.5f label q=%d m=%d width %.3f error %.2e" % u)
    print("n", n)


def cover():
    D = 8
    fig, ax = plt.subplots(figsize=(6.0, 3.9))
    for d in range(1, D + 1):
        for k in range(0, d + 1):
            m = d - k
            kw = dict(fc="white", ec="black", lw=0.8)
            if m <= 2:
                kw["fc"] = "0.62"
            elif m == 3 and d <= 5:
                kw["fc"] = "0.86"
            elif m == 3:
                kw["hatch"] = "////"
            ax.add_patch(Rectangle((d - 0.42, k - 0.42), 0.84, 0.84, **kw))
            ax.text(d, k, str(m), ha="center", va="center", fontsize=8.5,
                    color="black",
                    bbox=None if not (m == 3 and d > 5) else
                    dict(fc="white", ec="none", pad=1.0))
    ax.set_xlim(0.4, D + 0.6)
    ax.set_ylim(-0.6, D + 0.6)
    ax.set_aspect("equal")
    ax.set_xticks(range(1, D + 1))
    ax.set_yticks(range(0, D + 1))
    ax.set_xlabel(r"dimension $d$")
    ax.set_ylabel(r"degree $|J|$ of the cocycle")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    handles = [Rectangle((0, 0), 1, 1, fc="0.62", ec="black"),
               Rectangle((0, 0), 1, 1, fc="0.86", ec="black"),
               Rectangle((0, 0), 1, 1, fc="white", ec="black", hatch="////"),
               Rectangle((0, 0), 1, 1, fc="white", ec="black")]
    labels = [r"equality, $d-|J|\leq 2$", "equality if finite local\n" r"complexity, $d-|J|=3$, $d\leq5$",
              r"inclusion, $d-|J|=3$, $d\geq6$", r"formula with Chern character only"]
    ax.legend(handles, labels, loc="center left", frameon=False, fontsize=8.5,
              bbox_to_anchor=(1.01, 0.5))
    save(fig, "cover.pdf")


if __name__ == "__main__":
    delone()
    bump()
    winding()
    fibonacci()
    cover()
