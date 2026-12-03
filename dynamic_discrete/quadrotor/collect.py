import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

rng = np.random.default_rng(0)


def Phi(x, dt):
    x = np.asarray(x, dtype=float)
    dt = float(dt)
    if x.shape != (12,) or not np.all(np.isfinite(x)):
        raise ValueError("x must contain 12 finite physical states")
    if dt == 0.0:
        return x.copy()

    solution = solve_ivp(
        ode_model,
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


def ode_model(t, state):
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
    dx12 = 0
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


def sample_quadrotor(n, dt):
    states = np.zeros((n, 12))
    states[:, :6] = rng.uniform(-0.4, 0.4, size=(n, 6))

    times = np.arange(0.0, 5.0 + dt / 2, dt)
    tau = rng.choice(times, size=n, replace=True)

    X = np.hstack((states, tau.reshape(-1, 1)))
    Y = np.array([Phi(xi[:12], xi[12]) for xi in X])
    return X, Y


dt = 0.025
n = 20000
X, Y = sample_quadrotor(n, dt)

input_columns = [f"x{i}" for i in range(12)] + ["tau"]
for j in range(12):
    pd.DataFrame(
        np.hstack((X, Y[:, j].reshape(-1, 1))),
        columns=input_columns + [f"y{j}"],
    ).to_csv(f"quadrotor_y{j}_{n}_dt{dt}.csv", index=False)

plt.scatter(X[:, 0], Y[:, 0], s=1)
plt.xlabel("x0")
plt.ylabel("y0")
plt.savefig("quadrotor_xy.png", dpi=150)
plt.show()
