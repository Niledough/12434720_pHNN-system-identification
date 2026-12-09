from collections.abc import Callable
from pathlib import Path
import pickle

import numpy as np
import torch

import matplotlib.pyplot as plt

# Resolve the data and runs folder relative to this file, so it works from any working directory.
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"
PLOT_DIR = Path(__file__).resolve().parent.parent / "plots"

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

def save_plot(datapoint:dict, keyword: str):
    name = datapoint["meta"]["system"]
    plt.savefig(f"{PLOT_DIR}/{name}_{keyword}.png")
    return

def plot_trajectory(datapoint: dict):
    t = datapoint["t"]
    q, p = datapoint["states"]
    plt.plot(t, q, t, p)
    plt.xlabel("t")
    plt.grid()
    plt.legend(["q", "p"])
    plt.title(datapoint["meta"]["system"])

def plot_phase(datapoint: dict, datalabel=None):
    q, p = datapoint["states"]
    plt.plot(q,p,label=datalabel)
    plt.xlabel("q")
    plt.ylabel("p")
    plt.grid()
    plt.title(datapoint["meta"]["system"])
    plt.gca().set_aspect("equal")

def plot_hamiltonian(datapoint: dict, system, datalabel=None):
    t = datapoint["t"]
    q, p = datapoint["states"]
    ham = system.hamiltonian(q,p)
    plt.plot(t, ham,label=datalabel)
    plt.xlabel("t")
    plt.grid()
    plt.title("Hamiltonian")

def unroll_model(model, datapoint: dict,additional_steps=0) -> dict:

    """
    Roll the model out from the first state of a datapoint over its full length,
    using the same forcing. Returns a datapoint dict in the same format as the data,
    so it can be passed to the plotting functions just like a ground-truth trajectory.
    If additional_steps is specified then the unrolling is extended by the specified number of steps.
    """
    states = np.array(datapoint["states"])
    num_steps = states.shape[1] - 1

    # add axis for the batches

    x0 = torch.tensor(states[:, 0], dtype=torch.float32).unsqueeze(0)
    u = torch.tensor(datapoint["u"], dtype=torch.float32).unsqueeze(0)

    model.eval()
    with torch.no_grad():
        pred = model(x0, u, horizon=num_steps+additional_steps)             # (1, T, 2)

    # remove batch axis and go back to the data layout [q, p]
    q, p = pred[0].T.numpy()
    
    # time axis with one entry per predicted state to accomodate for the additional steps
    dt = datapoint["meta"]["dt"]
    t = datapoint["t"][0] + dt * np.arange(len(q))


    return {
        "states": [q, p],
        "u": datapoint["u"],
        "t":t,
        "meta": {**datapoint["meta"], "system": f'{datapoint["meta"]["system"]}'},
    }
