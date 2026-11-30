import numpy as np
import pandas as pd
from scipy.integrate import odeint

rng = np.random.default_rng(0)
n = 20000

x1_low, x1_high = -4.6, -4.0
x2_low, x2_high = -6.8, -6.2
x3_low, x3_high = 21.2, 21.8

def ode_model(x, t):
    return [10 * (x[1] - x[0]), x[0] * (28 - x[2]) - x[1], x[0] * x[1] - 2.67 * x[2]]

def Phi(x, dt):
    if dt == 0.0:
        return np.asarray(x, dtype=float)
    sol = odeint(ode_model, x, [0.0, dt], rtol=1e-8, atol=1e-8, mxstep=5000)
    return sol[-1]


def sample_lorenz(n, dt):
    x1 = rng.uniform(x1_low, x1_high, size=n)
    x2 = rng.uniform(x2_low, x2_high, size=n)
    x3 = rng.uniform(x3_low, x3_high, size=n)
    states = np.column_stack((x1, x2, x3))
    
    times = np.arange(0.0, 5.0+dt/2, dt)
    tau = rng.choice(times, size=n, replace=True)
    
    X = np.hstack((states, tau.reshape(-1, 1)))
    Y = np.array([Phi(xi[:3], xi[3]) for xi in X])
    
    return X, Y


dt = 0.01
n = 20000
X, Y = sample_lorenz(n, dt)


pd.DataFrame(
    np.hstack((X, Y[:, 0].reshape(-1, 1))), columns=["x0", "x1", "x2", "tau", "y0"]
).to_csv(f"lorenz_X_{n}.csv", index=False)

pd.DataFrame(
    np.hstack((X, Y[:, 1].reshape(-1, 1))), columns=["x0", "x1", "x2", "tau", "y1"]
).to_csv(f"lorenz_Y_{n}.csv", index=False)

pd.DataFrame(
    np.hstack((X, Y[:, 2].reshape(-1, 1))), columns=["x0", "x1", "x2", "tau", "y2"]
).to_csv(f"lorenz_Z_{n}.csv", index=False)

