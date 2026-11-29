import numpy as np
import torch
import pickle
import os
import scipy.integrate as integ
import matplotlib.pyplot as plt
from collections.abc import Callable
import copy
import src.systems as systems
from torch.utils.data import Dataset


class system:
    def __init__(self,name: str, fun: Callable,init_condition_factory: Callable,force_factory: Callable, init_params: tuple, force_params:tuple,  constants: tuple, timedata: tuple):      
        self.name = name
        self.fun = fun
        self.init_condition_factory = init_condition_factory
        self.forcing_factory = force_factory
        self.force_params = force_params
        self.init_params = init_params
        self.constants = constants
        self.tstart = timedata[0]
        self.tend = timedata[1]
        self.stepsize = timedata[2]
        self.evaluate_at = np.arange(self.tstart,self.tend,self.stepsize)

        self.datalocation = os.path.join('data', f'data_{self.name}.pkl')
        self.trainlocation = os.path.join('data', f'train_{self.name}.pkl')
        self.testlocation = os.path.join('data', f'test_{self.name}.pkl')

        self.data = []
        self.trainingdata = []
        self.testdata = []
        return

    def generate_trajectory(self,seed:int):
        init  = self.init_condition_factory(*self.init_params,seed)
        forcing = self.forcing_factory(*self.force_params,seed)
        constants = (forcing,) + self.constants 
        sol = integ.solve_ivp(self.fun,[self.tstart,self.tend],init,t_eval=self.evaluate_at, dense_output=True,args=constants)
        q,p = sol.y
        p = self.constants[0] * p
        data = {
            "states": [q,p],
            "u":[forcing,],
            "t":self.evaluate_at,
            "meta": {"dt": self.stepsize, "system": self.name, "params": self.constants, "seed": seed},
        }
        return data
    
    def generate_dataset(self, data_size: int):
        self.data = []
        for i in range(data_size):
            self.data.append(self.generate_trajectory(i))
        return
    
    def load_dataset(self):
        with open(self.datalocation,'rb') as file:
            self.data = pickle.load(file)
        return
    
    def split_data(self,percentage_train: float):
        len_data = len(self.data)
        split = int(len_data * percentage_train)
        self.trainingdata = self.data[:split].copy()
        self.testdata = self.data[split:].copy()

        with open(self.trainlocation, 'wb') as file:
            pickle.dump(self.trainingdata, file)
        with open(self.testlocation, 'wb') as file:
            pickle.dump(self.testdata, file)
        return
        

    def plot_instance(self,n = None):
        if n is None:
            rng = np.random.default_rng()
            n = rng.integers(0, len(self.data))
        
        datapoint = self.data[n]

        t = datapoint["t"]
        q, p = datapoint["states"]
        plt.plot(t, q, t, p)
        plt.xlabel('t')
        plt.grid()
        #plt.xticks(np.arange(0,self.tend, np.pi))
        plt.legend(['q', 'p'])
        plt.title(datapoint["meta"]["system"])
        plt.show()

class SystemDataset(Dataset):
    def __init__(self,trajectories: list[dict],horizon: int):
        """
        split the trajectories into windows of length horizon.
        provide the data in the format: X,u,y where
        - X is the starting state (the same as y[0])
        - u is the (constant) forcing
        - y is the state unrolled over the horizon
        """
        self.windows = []
        self.horizon = horizon
        for t in trajectories:
            X = torch.tensor(t["states"],dtype=torch.float32)
            u = torch.tensor(t["u"],dtype=torch.float32)
            assert len(u) == len(X), "states and forcing need to have the same number of elements"
            for i in range(len(u)-horizon):
                self.windows.append(X[i:i+horizon +1])
                self.us.append(u)

    def __len__(self):
        return len(self.windows)
    
    def __getitem__(self, i):
        target = torch.as_tensor(self.windows[i])
        return target[0], torch.as_tensor(self.us[i]), target