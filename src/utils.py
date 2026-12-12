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

def plot_trajectory(datapoint: dict, labels=("q", "p")):
    t = datapoint["t"]
    for state in datapoint["states"]:
        plt.plot(t, state)
    plt.xlabel("t")
    plt.grid()
    plt.legend(labels)
    plt.title(datapoint["meta"]["system"])

def plot_phase(datapoint: dict, datalabel=None, idx=(0, 1), labels=("q", "p")):
    """
    idx: which two states to plot against each other, e.g. (2, 4) for (sin phi, phi_dot) of the cartpole
    """
    q, p = datapoint["states"][idx[0]], datapoint["states"][idx[1]]
    plt.plot(q,p,label=datalabel)
    plt.xlabel(labels[0])
    plt.ylabel(labels[1])
    plt.grid()
    plt.title(datapoint["meta"]["system"])
    plt.gca().set_aspect("equal")

def plot_hamiltonian(datapoint: dict, system, datalabel=None):
    t = datapoint["t"]
    ham = system.energy(datapoint["states"])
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
        pred = model(x0, u, horizon=num_steps+additional_steps)             # (1, T, n)

    # remove batch axis and go back to the data layout [state_1, ..., state_n]
    states = list(pred[0].T.numpy())

    # time axis with one entry per predicted state to accomodate for the additional steps
    dt = datapoint["meta"]["dt"]
    t = datapoint["t"][0] + dt * np.arange(len(states[0]))


    return {
        "states": states,
        "u": datapoint["u"],
        "t":t,
        "meta": {**datapoint["meta"], "system": f'{datapoint["meta"]["system"]}'},
    }

def get_MSE(datapoint_base: dict, datapoint_target:dict,N = None, use_ham = False, system=None):
    """
    Get the MSE between base and target trajectory.
    If N is specified, only the N first datapoints are considered.
    use_ham determines if the hamiltonian of the trajectory or the plain states are used, it needs the system.
    If the trajectories have different lengths (e.g. unrolled with additional_steps), the shorter length is used.
    """
    if use_ham:
        if system is None:
            raise ValueError("use_ham needs the system to evaluate the hamiltonian")
        base = system.energy(datapoint_base["states"])
        target = system.energy(datapoint_target["states"])
    else:
        base = np.array(datapoint_base["states"])       # (n_states, T)
        target = np.array(datapoint_target["states"])
    length = min(base.shape[-1], target.shape[-1])
    if N is not None:
        length = min(length, N)
    return np.mean((base[..., :length] - target[..., :length])**2)