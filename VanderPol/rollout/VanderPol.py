import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import AutoMinorLocator, FuncFormatter, MultipleLocator
from scipy.integrate import odeint

x1_low, x1_high = -2.5, 2.5
x2_low, x2_high = -3.0, 3.0
rng = np.random.default_rng(0)
dt = 0.01
t_end = 5.0  # rollout horizon for plots
x_init = [-1.8, -1.5]
OUTPUT = 0
eps_star = [0.0005, 0.001]  # same as main
RECOMPUTE =  False  # True: re-run rollouts; False: plot from CSV only

MODEL_PATHS = [
    "PAC_PIECE/"
    f"pieces_a0.05_b0.1_k20000_e{0.0005 if j == 0 else 0.001}_m3_sresidual_range_NPAC253_y{j}.json"
    for j in range(2)
]

def Phi(x):
    t = np.linspace(0, dt, 101)
    sol = odeint(ode_model, x, t)
    return sol[-1]

def ode_model(x, t):
    return [x[1], -x[0] + (1 - x[0]**2) * x[1]]



def sample_vanderpol(n):
   x1 = rng.uniform(x1_low, x1_high, size=n)
   x2 = rng.uniform(x2_low, x2_high, size=n)
   X = np.column_stack((x1, x2))

   Y = np.array([Phi(xi) for xi in X])
   return X, Y


def load_model(model_path):
    # zhuo: read the adaptive subdivision model from json
    with open(model_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    pieces = []
    for p in data:
        exponents = p.get("exponents")
        pieces.append({
            "bounds": [tuple(map(float, b)) for b in p["bounds"]],
            "w": np.asarray(p["w"], dtype=float),
            "degree": int(p.get("degree", 1)),
            "exponents": [tuple(e) for e in exponents] if exponents is not None else None,
            "epsilon": float(p.get("epsilon", 0.0)),
            "n_sample": int(p.get("n_sample", len(p.get("idx", [])))),
            "idx": np.asarray(p.get("idx", []), dtype=int),
        })
    return pieces


def select_piece(xs, pieces):
    # zhuo: here we select the best piece which has the minimum error for the given state xs
    #       tol is the tolerance parameter because sometimes the state will be out of the boundary we learned,
    #       and it can be adjusted to a greater number if the system throws the ValueError below (like 0.1)
    xs = np.asarray(xs, dtype=float).ravel()
    tol = 1e-5
    # tol_vec = np.asarray(tol, dtype=float).ravel()

    d = len(xs)
    models = []
    for p in pieces:
        select = True
        for i in range(d):
            lo, hi = p["bounds"][i]
            # tol = tol_vec[i]
            if not (lo - tol <= xs[i] <= hi + tol):
                select = False
                break
        if select:
            models.append(p)

    # if not models:
    #     raise ValueError(f"not able to find a matched model with the given factors: {xs}")
    if not models:
        print("\n=== DEBUG: no matched piece ===")
        print("xs:", xs)

        for p_idx, p in enumerate(pieces[:5]):
            print(f"\n-- checking piece {p_idx} --")
            for i in range(d):
                lo, hi = p["bounds"][i]
                # tol = tol_vec[i]
                if not (lo - tol <= xs[i] <= hi + tol):
                    print(f"[FAIL] dim={i}, xs={xs[i]:.6f}, "
                          f"range=[{lo:.6f},{hi:.6f}], tol={tol:.6f}")
                    break

        raise ValueError(f"not able to find a matched model with the given factors: {xs}")
    return min(models, key=lambda p: p["epsilon"])


def predict(xs, pieces):
    # Zhuo: here we use the pieces to calculate the output of the current state(y_pred) with the w
    xs = np.asarray(xs, dtype=float).ravel()
    p = select_piece(xs, pieces)

    w = p["w"]

    if p["exponents"] is not None:
        phi = np.array([np.prod(xs ** np.asarray(e)) for e in p["exponents"]], dtype=float)
        if w.size != phi.size:
            raise ValueError(f"w size ({w.size}) != feature size ({phi.size})")
        y_pred = float(np.dot(w, phi))
    else:
        if w.size != xs.size + 1:
            raise ValueError(f"w size ({w.size}) != input size + 1 ({xs.size + 1})")
        y_pred = float(w[0] + np.dot(w[1:], xs))
    return y_pred, p


def format_time_axis(value, _pos):
    second = round(value)
    if abs(value - second) < 1e-6 and second in (0, 1, 2, 3, 4, 5):
        return str(second)
    return ""


def plot_vanderpol():
    TRUE_COLOR = "#326A9F"
    PAC_COLOR = "#D97732"
    FIG_SIZE = (6.0, 4.5)

    plot_style = {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times"],
        "mathtext.fontset": "stix",
        "font.size": 24,
        "axes.labelsize": 28,
        "axes.labelpad": 8,
        "axes.edgecolor": "#202020",
        "axes.labelcolor": "#303741",
        "axes.linewidth": 1.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.color": "#202020",
        "ytick.color": "#202020",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.labelsize": 24,
        "ytick.labelsize": 24,
        "legend.fontsize": 17,
        "legend.frameon": False,
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.facecolor": "none",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }

    with plt.rc_context(plot_style):
        for j in range(2):
            fig, ax = plt.subplots(figsize=FIG_SIZE, layout="constrained")

            ax.plot(
                ts,
                true_traj[:, j],
                color=TRUE_COLOR,
                linewidth=3.0,
                label="ODE Solution",
                zorder=2,
            )
            ax.plot(
                ts,
                pac_traj[:, j],
                color=PAC_COLOR,
                linestyle="none",
                marker="o",
                markersize=1.5,
                markerfacecolor="white",
                markeredgewidth=1.2,
                label="PAC Estimation",
                zorder=3,
            )

            ax.set_xlabel(r"$t$ (s)")
            ax.set_ylabel(rf"$x_{{{j + 1}}}$")
            ax.set_xlim(0, 5.0)
            ax.margins(y=0.12)
            ax.xaxis.set_major_locator(MultipleLocator(0.5))
            ax.xaxis.set_major_formatter(FuncFormatter(format_time_axis))
            ax.yaxis.set_major_locator(MultipleLocator(1.0))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.tick_params(which="major", length=4, width=0.8)
            ax.tick_params(which="minor", length=2, width=0.6)
            ax.grid(
                which="major",
                color="#DCE1E7",
                linewidth=0.6,
                linestyle="--",
                alpha=0.8,
            )
            # if j == 1:
            #     ax.legend(
            #         loc="lower center",
            #         bbox_to_anchor=(0.5, 1.01),
            #         ncol=2,
            #         handlelength=1.3,
            #         handletextpad=0.5,
            #         columnspacing=1.0,
            #         borderaxespad=0.0,
            #     )
            fig.savefig(f"vanderpol_s{j + 1}.png", bbox_inches="tight")
            fig.savefig(f"vanderpol_s{j + 1}.pdf", bbox_inches="tight")
            plt.close(fig)

        # s1 vs s2
        fig, ax = plt.subplots(figsize=FIG_SIZE, layout="constrained")
        ax.plot(
            true_traj[:, 0],
            true_traj[:, 1],
            color=TRUE_COLOR,
            linewidth=3.0,
            label="ODE Solution",
            zorder=2,
        )
        ax.plot(
            pac_traj[:, 0],
            pac_traj[:, 1],
            color=PAC_COLOR,
            linestyle="none",
            marker="o",
            markersize=1.5,
            markerfacecolor="white",
            markeredgewidth=1.2,
            label="PAC Estimation",
            zorder=3,
        )
        ax.plot(
            true_traj[0, 0],
            true_traj[0, 1],
            color="#404040",
            linestyle="none",
            marker="o",
            markersize=8,
            zorder=4,
        )
        ax.annotate(
            r"$t = 0$",
            xy=(true_traj[0, 0], true_traj[0, 1]),
            xytext=(-40, -20),
            textcoords="offset points",
            fontsize=20,
            color="#303741",
        )
        ax.set_xlabel(r"$x_{1}$")
        ax.set_ylabel(r"$x_{2}$")
        ax.margins(0.12)
        ax.xaxis.set_major_locator(MultipleLocator(1.0))
        ax.yaxis.set_major_locator(MultipleLocator(1.0))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(which="major", length=4, width=0.8)
        ax.tick_params(which="minor", length=2, width=0.6)
        ax.grid(
            which="major",
            color="#DCE1E7",
            linewidth=0.6,
            linestyle="--",
            alpha=0.8,
        )
        # ax.legend(
        #     loc="lower center",
        #     bbox_to_anchor=(0.5, 1.01),
        #     ncol=2,
        #     handlelength=1.3,
        #     handletextpad=0.5,
        #     columnspacing=1.0,
        #     borderaxespad=0.0,
        # )
        fig.savefig("vanderpol.png", bbox_inches="tight")
        fig.savefig("vanderpol.pdf", bbox_inches="tight")
        plt.close(fig)

if RECOMPUTE:
    n_samples = 20000
    X, Y = sample_vanderpol(n_samples)
    pd.DataFrame(np.hstack((X, Y[:,0].reshape(-1,1))), columns=['x0', 'x1', 'y0']).to_csv(f"vanderpol_X_{n_samples}.csv", index=False)
    pd.DataFrame(np.hstack((X, Y[:,1].reshape(-1,1))), columns=['x0', 'x1', 'y1']).to_csv(f"vanderpol_Y_{n_samples}.csv", index=False)
    raise SystemExit


models = [load_model(path) for path in MODEL_PATHS]

print(f"len(models[0]): {len(models[0])}") 
print(f"len(models[1]): {len(models[1])}") 
n_steps = int(round(t_end / dt))
x0 = np.asarray(x_init, dtype=float).copy()
x1 = x0.copy()
pac_traj = [x0.copy()]
true_traj = [x1.copy()]
err1, eps1 = [], []
err2, eps2 = [], []
err3, eps3 = [], []

for i in range(n_steps):
    ys, epss = [], []
    for pieces in models:
        y, p = predict(x0, pieces)
        ys.append(y)
        epss.append(p["epsilon"])
    x0 = np.asarray(ys, dtype=float)
    x1 = Phi(x1)
    pac_traj.append(x0.copy())
    true_traj.append(x1.copy())

    # Same interval split as main: [0,1), [1,2), [2,3]
    t = (i + 1) * dt
    if t > 5.0:
        continue
    err = np.abs(x0 - x1)
    if t < 1.5:
        err1.append(err); eps1.append(epss)
    elif t < 3.5:
        err2.append(err); eps2.append(epss)
    else:
        err3.append(err); eps3.append(epss)

ts = dt * np.arange(n_steps + 1)
pac_traj = np.asarray(pac_traj)
true_traj = np.asarray(true_traj)

rows = []
for name, err_list, eps_list in [
    ("[0,1.5)", err1, eps1),
    ("[1.5,3.5)", err2, eps2),
    ("[3.5,5.0)", err3, eps3),
]:
    err = np.asarray(err_list)
    eps = np.asarray(eps_list)
    for j, state in enumerate(["s1", "s2"]):
        rows.append({
            "t_interval": name,
            "state": state,
            "error_mean": err[:, j].mean(),
            "error_max": err[:, j].max(),
            "epsilon_max": eps[:, j].max(),
            "exceed_eps_star_pct": 100.0 * np.mean(eps[:, j] > eps_star[j]),
        })

summary = pd.DataFrame(rows)
print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
summary.to_csv("vanderpol_summary.csv", index=False)

state_names = ["s1", "s2"]
abs_error = np.abs(pac_traj - true_traj)
trajectory = {"t": ts}
for j, name in enumerate(state_names):
    trajectory[f"ode_{name}"] = true_traj[:, j]
    trajectory[f"pac_{name}"] = pac_traj[:, j]
    trajectory[f"abs_error_{name}"] = abs_error[:, j]
pd.DataFrame(trajectory).to_csv("vanderpol_trajectory.csv", index=False)

plot_vanderpol()