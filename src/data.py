import numpy as np
import torch
from torch.utils.data import Dataset


class SystemDataset(Dataset):
    def __init__(self, trajectories: list[dict], horizon: int):
        """
        split the trajectories into windows of length horizon.
        provide the data in the format: X,u,y where
        - X is the starting state (the same as y[0])
        - u is the (constant) forcing
        - y is the state unrolled over the horizon
        """
        self.windows = []
        self.us = []
        self.horizon = horizon
        for t in trajectories:
            X = torch.tensor(
                np.array(t["states"]), dtype=torch.float32
            ).T  # np.array first because a list of arrays is very slow
            u = torch.tensor(t["u"], dtype=torch.float32)
            for i in range(len(X) - horizon):
                self.windows.append(X[i : i + horizon + 1])
                self.us.append(u)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        target = self.windows[i]
        return target[0], torch.as_tensor(self.us[i]), target
