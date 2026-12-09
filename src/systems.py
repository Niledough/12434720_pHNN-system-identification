# File containing all system specific methods

import json
import pickle

import numpy as np
import scipy.integrate as integ
import matplotlib.pyplot as plt
import torch
from abc import ABC, abstractmethod

from src import nets
from src.utils import DATA_DIR, RUNS_DIR


class System(ABC):
    """
    Parent class for all systems. The subclasses only define the physics (dynamics, hamiltonian, sampling),
    everything else (data generation, saving/loading data and models) is inherited.
    The object itself only holds the parameters, all data and model weights live on disk under data/<id> and runs/<id>.
    """
    name: str

    def __init__(self, params: dict, init_range: tuple, force_range: tuple, timedata: tuple):
        """
        Arguments:
        - physical params of the system e.g. {"mass": 1, "spring": 1, "damping": 0.1}
        - init range: (min, max) for sampling the initial conditions
        - force range: (min, max) for sampling the (constant) forcing
        - time data of the format (tstart, tend, stepsize)
        """
        self.params = params
        self.init_range = init_range
        self.force_range = force_range
        self.tstart, self.tend, self.stepsize = timedata
        self.evaluate_at = np.arange(self.tstart, self.tend, self.stepsize)

    @property
    def id(self):
        """
        unique per parameter set, e.g. dms_mass1_spring1_damping0.1, so e.g models trained on
        a damped system can't be mixed up with an undamped one
        """
        return self.name + "_" + "_".join(f"{k}{v}" for k, v in self.params.items())

    def settings(self):
        """
        everything needed to rebuild the system with build_system, saved in meta.json and in the config.json of every run
        """
        return {"name": self.name, "params": self.params, "init_range": self.init_range,
                "force_range": self.force_range, "timedata": (self.tstart, self.tend, self.stepsize)}

    @abstractmethod
    def dynamics(self, t, y, u):
        """
        RHS of the ODE in (q,p) of the format f(t,y,u) for solve_ivp
        """
        pass

    @abstractmethod
    def hamiltonian(self, q, p):
        pass

    @abstractmethod
    def sample_initconditions(self, range, rng):
        pass

    def sample_forcing(self, range, rng):
        # default: constant forcing sampled uniformly, override if needed
        return rng.uniform(*range)

    #### DATA ####

    def generate_trajectory(self, seed: int, rtol=1e-10, atol=1e-10):
        rng = np.random.default_rng(seed)
        init = self.sample_initconditions(self.init_range, rng)
        forcing = self.sample_forcing(self.force_range, rng)
        sol = integ.solve_ivp(self.dynamics, [self.tstart, self.tend], init, t_eval=self.evaluate_at, args=(forcing,),rtol=rtol,atol=atol)
        q, p = sol.y
        data = {
            "states": [q, p],
            "u": [forcing,],
            "t": self.evaluate_at,
            "meta": {"dt": self.stepsize, "system": self.id, "params": self.params, "seed": seed},
        }
        return data

    def generate_dataset(self, data_size: int, percentage_train: float):
        """
        generate data_size trajectories, split them into train and test and save them to data/<id>/.
        Returns (trainingdata, testdata).
        """
        data = [self.generate_trajectory(i) for i in range(data_size)]
        split = int(data_size * percentage_train)
        trainingdata, testdata = data[:split], data[split:]

        folder = DATA_DIR / self.id
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "train.pkl", 'wb') as file:
            pickle.dump(trainingdata, file)
        with open(folder / "test.pkl", 'wb') as file:
            pickle.dump(testdata, file)
        # generation settings, so the data can be reproduced and checked against a model
        meta = {**self.settings(), "data_size": data_size, "percentage_train": percentage_train}
        with open(folder / "meta.json", 'w') as file:
            json.dump(meta, file, indent=4)
        return trainingdata, testdata

    def load_dataset(self, split: str):
        """
        split: "train" or "test"
        """
        with open(DATA_DIR / self.id / f"{split}.pkl", 'rb') as file:
            return pickle.load(file)

    def plot_instance(self, data: list[dict], n=None):
        if n is None:
            rng = np.random.default_rng()
            n = rng.integers(0, len(data))

        datapoint = data[n]

        t = datapoint["t"]
        q, p = datapoint["states"]
        plt.plot(t, q, t, p)
        plt.xlabel('t')
        plt.grid()
        plt.legend(['q', 'p'])
        plt.title(datapoint["meta"]["system"])
        plt.show()

    #### MODELS ####

    def save_model(self, model, run_name: str, config: dict):
        """
        save the weights to runs/<id>/<run_name>/weights.pt and the config to config.json.
        config: the keyword arguments the model was built with, e.g. {"width": 32, "depth": 2, "horizon": 4, "stepsize": 0.1}
        """
        folder = RUNS_DIR / self.id / run_name
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), folder / "weights.pt")
        # model class name so load_model can rebuild the right architecture, system settings so load_run can rebuild the system
        run = {"model": type(model).__name__, "config": config, "system": self.settings()}
        with open(folder / "config.json", 'w') as file:
            json.dump(run, file, indent=4)

    def load_model(self, run_name: str):
        """
        rebuild the model from config.json and load the weights.
        """
        folder = RUNS_DIR / self.id / run_name
        with open(folder / "config.json", 'r') as file:
            run = json.load(file)
        # the stepsize of the model has to match the one of the data
        if run["config"]["stepsize"] != self.stepsize:
            raise ValueError(f'model stepsize {run["config"]["stepsize"]} does not match system stepsize {self.stepsize}')
        model = getattr(nets, run["model"])(**run["config"])
        model.load_state_dict(torch.load(folder / "weights.pt", weights_only=True))
        return model


#### LOADING ####

def build_system(settings: dict) -> System:
    """
    rebuild a system from its settings (see System.settings). The subclass is found by its name.
    """
    classes = {c.name: c for c in System.__subclasses__()}
    cls = classes[settings["name"]]
    return cls(settings["params"], settings["init_range"], settings["force_range"], settings["timedata"])

def load_system(system_id: str) -> System:
    """
    rebuild a system from data/<id>/meta.json, e.g. load_system("dms_mass1_spring1_damping0.1")
    """
    with open(DATA_DIR / system_id / "meta.json", 'r') as file:
        return build_system(json.load(file))

def load_run(run_name: str):
    """
    rebuild the system and the model of a run. Returns (system, model).
    run_name is either just the run name e.g. "phnn_h4" (searched in all systems) or "<id>/<run_name>"
    if the same run name exists for multiple systems.
    """
    folders = list(RUNS_DIR.glob(f"*/{run_name}")) if "/" not in run_name else [RUNS_DIR / run_name]
    if len(folders) != 1:
        found = [str(f.relative_to(RUNS_DIR)) for f in folders]
        raise ValueError(f'run "{run_name}" has to exist exactly once, found: {found}. Use "<id>/<run_name>" to choose one.')
    with open(folders[0] / "config.json", 'r') as file:
        run = json.load(file)
    system = build_system(run["system"])
    return system, system.load_model(folders[0].name)


#### DRIVEN MASS SPRING ####

class Dms(System):
    """
    driven, damped mass spring system m*x'' = -k*x - c*x' + u, written in (q,p) with q = x, p = m*x'
    """
    name = "dms"

    def dynamics(self, t, y, u):
        m, k, c = self.params["mass"], self.params["spring"], self.params["damping"]
        q, p = y
        q_dot = p / m
        p_dot = -k * q - c * p / m + u
        return [q_dot, p_dot]

    def hamiltonian(self, q, p):
        m, k = self.params["mass"], self.params["spring"]
        return 0.5 * p**2 / m + 0.5 * k * q**2

    def sample_initconditions(self, range, rng):
        """
        sample initial condition randomly from uniform distribution such that
        p^2 + q^2 = r^2 and 1 <= r <= 4.5 (as in pHNN paper)
        """
        r = rng.uniform(*range)
        phi = rng.uniform(0, 2*np.pi)
        p = r*np.sin(phi)
        q = r*np.cos(phi)
        return [q, p]


# class DDP(System):
#     """
#     Driven double Pendulum system
#     """

