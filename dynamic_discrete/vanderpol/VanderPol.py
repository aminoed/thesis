import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import AutoMinorLocator, FuncFormatter, MultipleLocator
from scipy.integrate import odeint

Range_high = 2.0
Range_low = 1.2
rng = np.random.default_rng(0)


def Phi(x, dt):
    sol = odeint(ode_model, x, [0.0, dt], rtol=1e-8, atol=1e-8)
    return sol[-1]

def ode_model(x, t):
    return [x[1], -x[0] + (1 - x[0] ** 2) * x[1]]


def load_model(model_path):
    # zhuo: read the adaptive subdivision model from json
    with open(model_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    pieces = []
    for p in data:
        exponents = p.get("exponents")
        pieces.append({
            "bounds": [tuple(map(float, b)) for b in p["bounds"]],
            "lower_open": [bool(v) for v in p["lower_open"]],
            "w": np.asarray(p["w"], dtype=float),
            "degree": int(p.get("degree", 1)),
            "exponents": [tuple(e) for e in exponents] if exponents is not None else None,
            "epsilon": float(p.get("epsilon", 0.0)),
            "n_sample": int(p.get("n_sample", len(p.get("idx", [])))),
            "idx": np.asarray(p.get("idx", []), dtype=int),
        })
    return pieces


def select_piece(xs, pieces):
    xs = np.asarray(xs, dtype=float).ravel()
    models = []

    for p in pieces:
        matched = True

        for i, value in enumerate(xs):
            lo, hi = p["bounds"][i]

            if p["lower_open"][i]:
                inside = lo < value <= hi
            else:
                inside = lo <= value <= hi

            if not inside:
                matched = False
                break

        if matched:
            models.append(p)

    if not models:
        raise ValueError(
            f"not able to find a matched model with the given factors: {xs}"
        )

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
    }

    with plt.rc_context(plot_style):
        for j in range(2):
            fig, ax = plt.subplots(figsize=FIG_SIZE, layout="constrained")

            ax.plot(
                ts,
                true_traj[:, j],
                color=TRUE_COLOR,
                linewidth=3.0,
                label="True Trajectory",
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
                label="PAC Prediction",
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
            # if j == 0:
            #     ax.legend(
            #         loc="lower center",
            #         bbox_to_anchor=(0.5, 1.01),
            #         ncol=2,
            #         handlelength=1.3,
            #         handletextpad=0.5,
            #         columnspacing=1.0,
            #         borderaxespad=0.0,
            #     )
            fig.savefig(f"vanderpol_s{j + 1}.pdf", bbox_inches="tight")
            fig.savefig(f"vanderpol_s{j + 1}.png", bbox_inches="tight")
            plt.close(fig)

        # s1 vs s2
        fig, ax = plt.subplots(figsize=FIG_SIZE, layout="constrained")
        ax.plot(
            true_traj[:, 0],
            true_traj[:, 1],
            color=TRUE_COLOR,
            linewidth=3.0,
            label="True Trajectory",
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
            label="PAC Prediction",
            zorder=3,
        )
        # Mark selected times along the ODE trajectory (skip t=3)
        # mark_offsets = {
        #     0.0: (-40, -20),
        #     1.0: (-50, 5),
        #     2.0: (-45, 12),
        # }
        # for t_mark, offset in mark_offsets.items():
        #     idx = int(np.argmin(np.abs(ts - t_mark)))
        #     xy = (true_traj[idx, 0], true_traj[idx, 1])
        #     ax.plot(
        #         *xy,
        #         color="#404040",
        #         linestyle="none",
        #         marker="o",
        #         markersize=8,
        #         zorder=4,
        #     )
        #     ax.annotate(
        #         rf"$t = {t_mark:g}$",
        #         xy=xy,
        #         xytext=offset,
        #         textcoords="offset points",
        #         fontsize=20,
        #         color="#303741",
        #     )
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
        
        fig.savefig("vanderpol.pdf", bbox_inches="tight")
        fig.savefig("vanderpol.png", bbox_inches="tight")
        plt.close(fig)


dt = 0.01       
x_init = [-1.8, -1.5]

pieces1_path = "PAC_PIECE/pieces_a0.05_b0.1_k20000_e0.05_m3_sresidual_range_NPAC293_y0.json"
pieces2_path = "PAC_PIECE/pieces_a0.05_b0.1_k20000_e0.05_m3_sresidual_range_NPAC293_y1.json"
pieces1 = load_model(pieces1_path)
pieces2 = load_model(pieces2_path)

print(f"len(pieces1): {len(pieces1)}") 
print(f"len(pieces2): {len(pieces2)}") 

# eps_star = [0.05, 0.1]  
eps_star = [0.05, 0.05]  

t_end = min(
    5.0,
    max(p["bounds"][2][1] for p in pieces1),
    max(p["bounds"][2][1] for p in pieces2),
)

query_times = np.append(np.arange(dt, t_end, dt), t_end)
ts = np.concatenate(([0.0], query_times))
true_traj = odeint(ode_model, x_init, ts, rtol=1e-8, atol=1e-8)

pac_traj = [x_init.copy()]
err1, eps1 = [], []
err2, eps2 = [], []
err3, eps3 = [], []

for i, t in enumerate(query_times):
    xs = [x_init[0], x_init[1], float(t)]
    y1, p1 = predict(xs, pieces1)
    y2, p2 = predict(xs, pieces2)
    pac_traj.append([y1, y2])

    err = np.abs([y1, y2] - true_traj[i + 1])
    eps = [p1["epsilon"], p2["epsilon"]]
    if t < 1.5:
        err1.append(err); eps1.append(eps)
    elif t < 3.5:
        err2.append(err); eps2.append(eps)
    else:
        err3.append(err); eps3.append(eps)

pac_traj = np.asarray(pac_traj)

rows = []
for name, err_list, eps_list in [
    ("[0,1.5)", err1, eps1),
    ("[1.5,3.5)", err2, eps2),
    ("[3.5,5)", err3, eps3),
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
plot_vanderpol()


