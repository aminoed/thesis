import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import AutoMinorLocator, FuncFormatter, MultipleLocator
from scipy.integrate import solve_ivp

g = 9.81
R = 0.1
l = 0.5
M_rotor = 0.1
M = 1
m = M + 4*M_rotor

Jx = Jy = 2/5 * M * (R**2) + 2 * M_rotor*(l**2)
Jz = 2/5*M*R**2 + 4*M_rotor*(l**2)

TARGET_HEIGHT = 1.0
HEIGHT_INDEX = 2


def Phi(x, dt):
    x = np.asarray(x, dtype=float)
    dt = float(dt)
    if x.shape != (12,) or not np.all(np.isfinite(x)):
        raise ValueError("x must contain 12 finite physical states")
    if dt == 0.0:
        return x.copy()

    solution = solve_ivp(
        quadrotor_ode,
        t_span=(0.0, dt),
        y0=np.append(x, 0.0),
        t_eval=[dt],
        method="RK45",
        max_step=0.01,
        rtol=1e-9,
        atol=1e-11,
    )
    if not solution.success:
        raise RuntimeError(f"Integration failed: {solution.message}")
    return solution.y[:12, -1]

def quadrotor_ode(t, state):
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, clock = state

    F, T_x, T_y = pd_controller(state)
    dx1 = np.cos(x8)*np.cos(x9)*x4 + (np.sin(x7)*np.sin(x8)*np.cos(x9) - np.cos(x7)*np.sin(x9))*x5 + (np.cos(x7)*np.sin(x8)*np.cos(x9) + np.sin(x7)*np.sin(x9))*x6
    dx2 = np.cos(x8)*np.sin(x9)*x4 + (np.sin(x7)*np.sin(x8)*np.sin(x9) + np.cos(x7)*np.cos(x9))*x5 + (np.cos(x7)*np.sin(x8)*np.sin(x9) - np.sin(x7)*np.cos(x9))*x6
    dx3 = np.sin(x8)*x4 - np.sin(x7)*np.cos(x8)*x5 - np.cos(x7)*np.cos(x8)*x6
    dx4 = x12*x5 - x11*x6 - g*np.sin(x8)    
    dx5 = x10*x6 - x12*x4 + g*np.cos(x8)*np.sin(x7)
    dx6 = x11*x4 - x10*x5 + g*np.cos(x8)*np.cos(x7) - F/m
    
    dx7 = x10 + (np.sin(x7)*(np.sin(x8)/np.cos(x8)))*x11 + (np.cos(x7)*(np.sin(x8)/np.cos(x8)))*x12
    dx8 = np.cos(x7)*x11 - np.sin(x7)*x12
    dx9 = (np.sin(x7)/np.cos(x8))*x11 + (np.cos(x7)/np.cos(x8))*x12
    
    dx10 = (Jy-Jz)/Jx*x11*x12 + T_x/Jx
    dx11 = (Jz-Jx)/Jy*x10*x12 + T_y/Jy
    dx12 = 0
    dt = 1.0

    return [dx1, dx2, dx3, dx4, dx5, dx6, dx7, dx8, dx9, dx10, dx11, dx12, dt]


def pd_controller(state, target_height=TARGET_HEIGHT, target_roll=0.0, target_pitch=0.0):
    x3= state[2]
    x6 = state[5]
    x7, x8 = state[6], state[7]
    x10, x11 = state[9], state[10]

    F = m * g - 10.0 * (x3 - target_height) + 3.0 * x6
    T_x = -(x7 - target_roll) - x10
    T_y = -(x8 - target_pitch) - x11
    return F, T_x, T_y

def load_model(model_path):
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
        raise ValueError(f"not able to find a matched model with the given factors: {xs}")
    return min(models, key=lambda p: p["epsilon"])


def predict(xs, pieces):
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


def plot_height():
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
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
    }

    with plt.rc_context(plot_style):
        fig, ax = plt.subplots(figsize=FIG_SIZE, layout="constrained")
        ax.axhline(
            TARGET_HEIGHT,
            color="#202020",
            linestyle=(0, (5, 4)),
            linewidth=1.4,
            zorder=1,
        )
        ax.plot(
            ts,
            true_height,
            color=TRUE_COLOR,
            linewidth=3.0,
            label="True Trajectory",
            zorder=2,
        )
        ax.plot(
            ts,
            pac_height,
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
        ax.set_ylabel("Height (m)")
        ax.set_xlim(0, 5.0)
        ax.margins(y=0.12)
        ax.xaxis.set_major_locator(MultipleLocator(0.5))
        ax.xaxis.set_major_formatter(FuncFormatter(format_time_axis))
        ax.yaxis.set_major_locator(MultipleLocator(0.5))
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
        fig.savefig("quadrotor_height_dt0.025.pdf", bbox_inches="tight")
        fig.savefig("quadrotor_height_dt0.025.png", bbox_inches="tight")
        plt.close(fig)


dt = 0.01
x_init = np.zeros(12)
eps_star = 0.01
pieces_path = (
    "PAC_PIECE/pieces_a0.05_b0.1_k20000_e0.01_m3_sresidual_range_NPAC693_y2_dt0.025.json"
)
pieces = load_model(pieces_path)
print(f"len(pieces): {len(pieces)}")

t_end = min(5.0, max(p["bounds"][-1][1] for p in pieces))
query_times = np.append(np.arange(dt, t_end, dt), t_end)
ts = np.concatenate(([0.0], query_times))
true_traj = np.array([x_init] + [Phi(x_init, t) for t in query_times])
true_height = true_traj[:, HEIGHT_INDEX]

pac_height = [x_init[HEIGHT_INDEX]]
err1, eps1 = [], []
err2, eps2 = [], []
err3, eps3 = [], []
for i, t in enumerate(query_times):
    xs = np.append(x_init, float(t))
    y_h, piece = predict(xs, pieces)
    pac_height.append(y_h)

    err = abs(y_h - true_height[i + 1])
    eps = piece["epsilon"]
    if t < 1.5:
        err1.append(err)
        eps1.append(eps)
    elif t < 3.5:
        err2.append(err)
        eps2.append(eps)
    else:
        err3.append(err)
        eps3.append(eps)

pac_height = np.asarray(pac_height)

rows = []
for name, err_list, eps_list in [
    ("[0,1.5)", err1, eps1),
    ("[1.5,3.5)", err2, eps2),
    ("[3.5,5)", err3, eps3),
]:
    err = np.asarray(err_list)
    eps = np.asarray(eps_list)
    rows.append({
        "t_interval": name,
        "state": "x3",
        "error_mean": err.mean(),
        "error_max": err.max(),
        "epsilon_max": eps.max(),
        "exceed_eps_star_pct": 100.0 * np.mean(eps > eps_star),
    })

summary = pd.DataFrame(rows)
print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
summary.to_csv("quadrotor_summary_dt0.025.csv", index=False)
plot_height()