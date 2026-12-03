import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator
from scipy.integrate import solve_ivp

g = 9.81
R = 0.1
l = 0.5
M_rotor = 0.1
M = 1
m = M + 4 * M_rotor

Jx = Jy = 2 / 5 * M * (R**2) + 2 * M_rotor * (l**2)
Jz = 2 / 5 * M * R**2 + 4 * M_rotor * (l**2)

TARGET_HEIGHT = 1.0
MAX_HEIGHT = 1.4
MIN_HEIGHT = 0.9
GOAL_LO, GOAL_HI = 0.97, 1.03
HEIGHT_INDEX = 2
EPS_STAR = 0.05

dt = 0.025
N_RUNS = 1000
rng = np.random.default_rng(0)
CSV_PATH = "height_trajectories.csv"
SUMMARY_PATH = "height_error_summary.csv"
RECOMPUTE = True

PIECES_PATH = (
    "PAC_PIECE/pieces_a0.05_b0.1_k20000_e0.01_m3_sresidual_range_NPAC693_y2_dt0.025.json"
)
INTERVALS = [
    ("[0,1.5)", 0.0, 1.5),
    ("[1.5,3.5)", 1.5, 3.5),
    ("[3.5,5)", 3.5, 5.0 + dt),
]


def quadrotor_ode(t, state):
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, clock = state

    F, T_x, T_y = pd_controller(state)
    dx1 = np.cos(x8) * np.cos(x9) * x4 + (np.sin(x7) * np.sin(x8) * np.cos(x9) - np.cos(x7) * np.sin(x9)) * x5 + (np.cos(x7) * np.sin(x8) * np.cos(x9) + np.sin(x7) * np.sin(x9)) * x6
    dx2 = np.cos(x8) * np.sin(x9) * x4 + (np.sin(x7) * np.sin(x8) * np.sin(x9) + np.cos(x7) * np.cos(x9)) * x5 + (np.cos(x7) * np.sin(x8) * np.sin(x9) - np.sin(x7) * np.cos(x9)) * x6
    dx3 = np.sin(x8) * x4 - np.sin(x7) * np.cos(x8) * x5 - np.cos(x7) * np.cos(x8) * x6
    dx4 = x12 * x5 - x11 * x6 - g * np.sin(x8)
    dx5 = x10 * x6 - x12 * x4 + g * np.cos(x8) * np.sin(x7)
    dx6 = x11 * x4 - x10 * x5 + g * np.cos(x8) * np.cos(x7) - F / m

    dx7 = x10 + (np.sin(x7) * (np.sin(x8) / np.cos(x8))) * x11 + (np.cos(x7) * (np.sin(x8) / np.cos(x8))) * x12
    dx8 = np.cos(x7) * x11 - np.sin(x7) * x12
    dx9 = (np.sin(x7) / np.cos(x8)) * x11 + (np.cos(x7) / np.cos(x8)) * x12

    dx10 = (Jy - Jz) / Jx * x11 * x12 + T_x / Jx
    dx11 = (Jz - Jx) / Jy * x10 * x12 + T_y / Jy
    dx12 = 0.0
    dclock = 1.0

    return [dx1, dx2, dx3, dx4, dx5, dx6, dx7, dx8, dx9, dx10, dx11, dx12, dclock]


def pd_controller(state, target_height=TARGET_HEIGHT, target_roll=0.0, target_pitch=0.0):
    x3 = state[2]
    x6 = state[5]
    x7, x8 = state[6], state[7]
    x10, x11 = state[9], state[10]

    F = m * g - 10.0 * (x3 - target_height) + 3.0 * x6
    T_x = -(x7 - target_roll) - x10
    T_y = -(x8 - target_pitch) - x11
    return F, T_x, T_y


def true_height(x, times):
    solution = solve_ivp(
        quadrotor_ode,
        t_span=(0.0, float(times[-1])),
        y0=np.append(x, 0.0),
        t_eval=times,
        method="RK45",
        max_step=0.01,
        rtol=1e-9,
        atol=1e-11,
    )
    if not solution.success:
        raise RuntimeError(f"Integration failed: {solution.message}")
    return solution.y[HEIGHT_INDEX]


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


def sample_initial_state(pieces):
    state = np.zeros(12)
    state[:6] = rng.uniform(-0.4, 0.4, size=6)
    for i in range(12):
        lo = min(p["bounds"][i][0] for p in pieces)
        hi = max(p["bounds"][i][1] for p in pieces)
        state[i] = np.clip(state[i], lo, hi)
    return state


def summarize(times, errors, epsilons):
    rows = []
    groups = list(INTERVALS) + [("[0,5)", 0.0, 5.0 + dt)]
    for name, lo, hi in groups:
        mask = (times >= lo) & (times < hi)
        err = errors[:, mask]
        eps = epsilons[:, mask]
        per_mean = err.mean(axis=1)
        per_max = err.max(axis=1)
        rows.append({
            "t_interval": name,
            "n_traj": errors.shape[0],
            "error_mean": per_mean.mean(),
            "error_max": per_max.mean(),
            "epsilon_max": eps.max(axis=1).mean(),
            "n_error_gt_0.05": int(np.sum(per_max > EPS_STAR)),
        })
    return pd.DataFrame(rows)


def plot_height(df):
    COLOR_BOUND = "#2F5F8A"
    COLOR_GOAL = "#6BA3D0"
    COLOR_TRAJ = "#E07A3D"

    ts = df["t"].to_numpy()
    run_cols = [c for c in df.columns if c.startswith("run_")]

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(6.5, 3))
    for col in run_cols:
        ax.plot(ts, df[col], color=COLOR_TRAJ, alpha=0.18, linewidth=0.7, zorder=1)

    ax.axhspan(
        GOAL_LO, GOAL_HI, color=COLOR_GOAL, alpha=0.40,
        label=r"Goal region $[0.97,\ 1.03]$", zorder=3,
    )
    ax.axhline(
        MAX_HEIGHT, color=COLOR_BOUND, linestyle="--", linewidth=1.5, zorder=4,
        label=r"$x_3 \leq 1.4$ (all $t$)",
    )
    ax.axhline(
        MIN_HEIGHT, color=COLOR_BOUND, linestyle="--", linewidth=1.5, zorder=4,
        label=r"$x_3 \geq 0.9$ ($t \geq 1$)",
    )

    for y, text, dy in [(MAX_HEIGHT, "1.4", 0), (MIN_HEIGHT, "0.9", -4)]:
        ax.annotate(
            text, xy=(0.0, y), xycoords=ax.get_yaxis_transform(),
            xytext=(-6, dy), textcoords="offset points",
            ha="right", va="center", fontsize=10, color="red",
            clip_on=False,
        )

    ax.set_xlabel(r"$t$ (s)")
    ax.set_ylabel(r"Height $x_3$ (m)")
    ax.set_xlim(0, 5)
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.subplots_adjust(left=0.14)
    fig.savefig("height_dt0.025.pdf", bbox_inches="tight")
    fig.savefig("height_dt0.025.png", dpi=300)
    plt.close(fig)


if RECOMPUTE:
    pieces = load_model(PIECES_PATH)
    print(f"len(pieces): {len(pieces)}")
    ts = dt * np.arange(int(round(5.0 / dt)) + 1)
    query_times = ts[1:]

    pac_runs = []
    errors = []
    epsilons = []
    for run in range(N_RUNS):
        x0 = sample_initial_state(pieces)
        ode_h = true_height(x0, ts)
        pac_h = [x0[HEIGHT_INDEX]]
        err = []
        eps = []
        for i, t in enumerate(query_times):
            y_h, piece = predict(np.append(x0, float(t)), pieces)
            pac_h.append(y_h)
            err.append(abs(y_h - ode_h[i + 1]))
            eps.append(piece["epsilon"])
        pac_runs.append(pac_h)
        errors.append(err)
        epsilons.append(eps)
        if (run + 1) % 100 == 0:
            print(f"finished {run + 1}/{N_RUNS}")

    columns = {"t": ts}
    for i, alt in enumerate(pac_runs):
        columns[f"run_{i}"] = alt
    df = pd.DataFrame(columns)
    df.to_csv(CSV_PATH, index=False)

    summary = summarize(query_times, np.asarray(errors), np.asarray(epsilons))
    summary.to_csv(SUMMARY_PATH, index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
else:
    df = pd.read_csv(CSV_PATH)
    summary = pd.read_csv(SUMMARY_PATH)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

plot_height(df)
