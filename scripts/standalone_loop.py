from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib

import matplotlib.pyplot as plt
import numpy as np
from ConfigSpace import ConfigurationSpace, Float

from smac.acquisition.function.confidence_bound import LCB
from smac.model.random_forest.random_forest import RandomForest
from smac.utils.configspace import convert_configurations_to_array
from bbo_lp_smac import penalizer as P

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

matplotlib.use("Agg")

BATCH = 3
GRID = 400


def target(x: float) -> float:
    # Multimodal 1-D function (minimisation); three basins of differing depth.
    return float(
        -(np.sin(3 * x) + 0.7 * np.sin(5 * x) + 0.4 * np.cos(2 * x)) - 0.05 * x
    )


def main():
    cs = ConfigurationSpace(seed=0)
    cs.add(Float("x", (-3.0, 3.0)))

    rng = np.random.default_rng(1)
    obs = [cs.sample_configuration() for _ in range(8)]
    Xo = convert_configurations_to_array(obs)
    Yo = np.array([[target(c["x"])] for c in obs])

    model = RandomForest(cs, seed=0)
    model.train(Xo, Yo)

    acq = LCB(beta=4.0, update_beta=False)
    acq.update(model=model, eta=float(Yo.min()), num_data=len(obs), X=Xo)

    # Dense grid of candidate configs built exactly on the x grid (via the normalized [0,1] configspace vector representation).
    from ConfigSpace import Configuration

    xs = np.linspace(-3.0, 3.0, GRID)
    grid_cfgs = [
        Configuration(cs, vector=np.array([(x - (-3.0)) / 6.0])) for x in xs
    ]
    Xg = convert_configurations_to_array(grid_cfgs)

    alpha = P.softplus(np.asarray(acq(grid_cfgs)).ravel())
    mean, var = model.predict_marginalized(Xg)
    mean = mean.ravel()
    var = var.ravel()
    mean_max = -mean
    M = P.max_in_maximization_convention(pred_mean_costs=mean, mode="mean")
    L = P.estimate_lipschitz_grad(Xg, mean)

    fig, axes = plt.subplots(1, BATCH, figsize=(4 * BATCH, 4), sharey=True)
    a = alpha.copy()
    picks = []
    for k in range(BATCH):
        ax = axes[k]
        ax.plot(xs, a, color="green", lw=2, label="penalized α(x)" if k else "α(x)")
        i = int(np.argmax(a))
        picks.append(i)
        ax.plot(xs[i], a[i], "k*", ms=16, label="pick")
        for j in picks[:-1]:
            ax.axvline(xs[j], color="gray", ls=":", alpha=0.6)
        # penalize around the new pick
        dist = P.distances_to(Xg[i], Xg)
        phi = P.local_penalizer(dist, mu_j=mean_max[i], var_j=var[i], L=L, M=M)
        ax2 = ax.twinx()
        ax2.plot(xs, phi, color="blue", lw=1, alpha=0.7)
        ax2.set_ylim(-0.05, 1.05)
        ax2.set_ylabel("φ(x; x_k)", color="blue")
        a = a * phi
        a[i] = 0.0
        ax.set_title(f"pick {k + 1}")
        ax.set_xlabel("x")
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("acquisition value")

    out = Path(__file__).resolve().parents[1] / "analysis" / "standalone_penalization.png"
    fig.suptitle(f"Maximization–penalization loop (L̂={L:.2f}, M̂={M:.2f})")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"picked x = {[round(float(xs[i]), 3) for i in picks]}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
