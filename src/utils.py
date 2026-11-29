from collections.abc import Callable
from pathlib import Path
import pickle

import matplotlib.pyplot as plt

# Resolve the data folder relative to this file, so it works from any working directory.
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def rk4(rhs: Callable, x, dt, *args):
    """
    Classical Runge-Kutta 4 with additional arguments. As many other implementations, this is differentiable. 
    Returns the value + increment.
    """
    k1 = rhs(x, *args)
    k2 = rhs(x + 0.5 * dt * k1, *args)
    k3 = rhs(x + 0.5 * dt * k2, *args)
    k4 = rhs(x + dt * k3, *args)
    return x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def load_dataset(name: str):
    """
    Load the list of trajectory dicts written by system.generate_dataset in datagenerator.ipynb.
    """
    with open(DATA_DIR / f"{name}.pkl", "rb") as file:
        return pickle.load(file)


def plot_trajectory(datapoint: dict):
    t = datapoint["t"]
    q, p = datapoint["states"]
    plt.plot(t, q, t, p)
    plt.xlabel("t")
    plt.grid()
    plt.legend(["q", "p"])
    plt.title(datapoint["meta"]["system"])
    plt.show()

def 