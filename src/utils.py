from collections.abc import Callable
import csv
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


def save_plot(datapoint: dict, keyword: str):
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
    plt.plot(q, p, label=datalabel)
    plt.xlabel(labels[0])
    plt.ylabel(labels[1])
    plt.grid()
    plt.title(datapoint["meta"]["system"])
    plt.gca().set_aspect("equal")


def _unroll_sample(
    sys_name: str, runs: tuple[str, str], n: int, split: str, additional_steps: int
):
    """
    Load the system, the ground truth datapoint n of the given split and unroll both runs on it.
    runs are the run names inside runs/<sys_name>/. Returns (system, truth, [(run, prediction), ...]).
    """
    # imported here, because systems imports utils (circular import otherwise)
    from src import systems

    system = systems.load_system(sys_name)
    truth = system.load_dataset(split)[n]
    predictions = []
    for run in runs:
        loaded = systems.load_run(f"{sys_name}/{run}")
        if loaded is None:
            raise FileNotFoundError(f"run {sys_name}/{run} does not exist")
        _, model = loaded
        predictions.append((run, unroll_model(model, truth, additional_steps)))
    return system, truth, predictions


def plot_phase_sample(
    sys_name: str,
    run_1: str,
    run_2: str,
    idx=(0, 1),
    labels=None,
):
    """
    Unroll two runs on datapoint n of the dataset and plot their phase portraits against the true solution.
    sys_name: system id, e.g. "dms_mass1_spring2_damping1.0"
    run_1, run_2: run names inside runs/<sys_name>/
    idx, labels: see plot_phase. labels default to the state labels of the system.
    """
    system, truth, predictions = _unroll_sample(sys_name, (run_1, run_2), 0, "test", 0)
    if labels is None:
        labels = (system.state_labels[idx[0]], system.state_labels[idx[1]])
    for run, prediction in predictions:
        plot_phase(prediction, run, idx, labels)
    plot_phase(truth, "true", idx, labels)
    plt.legend()


def plot_hamiltonian(datapoint: dict, system, datalabel=None):
    t = datapoint["t"]
    ham = system.energy(datapoint["states"])
    plt.plot(t, ham, label=datalabel)
    plt.xlabel("t")
    plt.grid()
    plt.title("Hamiltonian")


def plot_hamiltonian_sample(
    sys_name: str, run_1: str, run_2: str, n=0, split="test", additional_steps=0
):
    """
    Unroll two runs on datapoint n of the dataset and plot the hamiltonian along their trajectories
    against the one of the true solution. Arguments see plot_phase_sample.
    """
    system, truth, predictions = _unroll_sample(
        sys_name, (run_1, run_2), n, split, additional_steps
    )
    for run, prediction in predictions:
        plot_hamiltonian(prediction, system, run)
    plot_hamiltonian(truth, system, "true")
    plt.legend()


def unroll_model(model, datapoint: dict, additional_steps=0) -> dict:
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
        pred = model(x0, u, horizon=num_steps + additional_steps)  # (1, T, n)

    # remove batch axis and go back to the data layout [state_1, ..., state_n]
    states = list(pred[0].T.numpy())

    # time axis with one entry per predicted state to accomodate for the additional steps
    dt = datapoint["meta"]["dt"]
    t = datapoint["t"][0] + dt * np.arange(len(states[0]))

    return {
        "states": states,
        "u": datapoint["u"],
        "t": t,
        "meta": {**datapoint["meta"], "system": f'{datapoint["meta"]["system"]}'},
    }


def get_MSE(
    datapoint_base: dict, datapoint_target: dict, N=None, use_ham=False, system=None
):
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
        base = np.array(datapoint_base["states"])  # (n_states, T)
        target = np.array(datapoint_target["states"])
    length = min(base.shape[-1], target.shape[-1])
    if N is not None:
        length = min(length, N)
    return np.mean((base[..., :length] - target[..., :length]) ** 2)


def save_csv(rows: list[dict], path):
    """
    Dump a dict into a csv file.
    Rows may have different keys, missing values are left empty.
    """
    fieldnames = list(
        dict.fromkeys(key for row in rows for key in row)
    )  # union of all keys, in order of appearance
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path) -> list[dict]:
    """
    Counterpart to save_csv.
    """

    def convert(value: str):
        for number_type in (int, float):
            try:
                return number_type(value)
            except ValueError:
                pass
        return value

    with open(path, newline="") as file:
        return [
            {key: convert(value) for key, value in row.items() if value != ""}
            for row in csv.DictReader(file)
        ]


def read_history(run: str) -> list[dict]:
    """
    Load the training history of a run saved by nn_gym.train.
    run: "<system id>/<run_name>", e.g. "dms_mass1_spring2_damping1.0/PHNN_w32_d2_h4_epo_100_s1"
    """
    return read_csv(RUNS_DIR / run / "history.csv")


def plot_history(history: list[dict], metrics: list[str]):
    """
    Plot the metrics of a training history (as returned by nn_gym.train) over the epochs.
    metrics: list of names to plot.
    """
    for metric in metrics:
        rows = [row for row in history if metric in row]
        plt.plot(
            [row["epoch"] for row in rows],
            [row[metric] for row in rows],
            marker="." if len(rows) < len(history) else None,
            label=metric,
        )
    plt.xlabel("epoch")
    plt.yscale("log")
    plt.grid()
    plt.legend()
    plt.title("Training history")


def get_run_name(config: dict):
    """
    run folder name of a training config, e.g. "PHNN_w32_d2_hs9x2-19x3-29x4_epo_30_s1".
    Contains everything that distinguishes the runs of a comparison, so different configs don't overwrite each other.
    The parts of the name are:
        - <model>: name of the model class in nets.py, e.g. "PHNN"
        - w<width>: width of the networks
        - d<depth>: depth of the networks
        - hs<schedule>: horizon schedule. One "<epoch>x<horizon>" entry per schedule item joined by "-".
                        See nn_gym.get_horizon.
        - epo_<number_epochs>: number of training epochs
        - s<seed>: random seed of the run
    """
    net_config = config["net_config"]
    schedule = "-".join(
        f"{epoch}x{horizon}" for epoch, horizon in config["horizon_schedule"].items()
    )

    return (
        f"{config['model']}_w{net_config['width']}_d{net_config['depth']}_hs{schedule}"
        f"_epo_{config['number_epochs']}_s{config['seed']}"
    )
