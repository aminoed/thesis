from scipy.integrate import odeint
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json

# x1 in [-2, -1.6], x2 in [-1.7, -1.3]
x1_low, x1_high = -2.0, -1.6
x2_low, x2_high = -1.7, -1.3
rng = np.random.default_rng(0)


def Phi(x, dt):
    sol = odeint(ode_model, x, [0.0, dt], rtol=1e-8, atol=1e-8)
    return sol[-1]


def ode_model(x, t):
    return [x[1], -x[0] + (1 - x[0] ** 2) * x[1]]


# def sample_vanderpol(Range, n):
#     low = np.array([-Range, -Range, 0.0])
#     high = np.array([Range, Range, 3.0])
#     X = rng.uniform(low, high, size=(n, 3))
#     Y = np.array([Phi(xi[:2], xi[2]) for xi in X])
    
#     return X, Y
def sample_vanderpol(n, dt):
    x1 = rng.uniform(x1_low, x1_high, size=n)
    x2 = rng.uniform(x2_low, x2_high, size=n)
    states = np.column_stack((x1, x2))

    times = np.arange(0.0, 5.0+dt/2, dt)
    tau = rng.choice(times, size=n, replace=True)

    X = np.hstack((states, tau.reshape(-1, 1)))
    Y = np.array([Phi(xi[:2], xi[2]) for xi in X])
    
    return X, Y

dt = 0.01
n = 20000
X, Y = sample_vanderpol(n, dt)   
pd.DataFrame(
    np.hstack((X, Y[:, 0].reshape(-1, 1))), columns=["x0", "x1", "tau", "y0"]
).to_csv(f"vanderpol_X_{n}.csv", index=False)

pd.DataFrame(
    np.hstack((X, Y[:, 1].reshape(-1, 1))), columns=["x0", "x1", "tau", "y1"]
).to_csv(f"vanderpol_Y_{n}.csv", index=False)

plt.scatter(X[:, 0], Y[:, 0], s=1)
plt.xlabel("x0")
plt.ylabel("y0")
plt.savefig("vanderpol_xy.png", dpi=150)
plt.show()
