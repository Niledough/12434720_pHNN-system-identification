# Run from the repo root:  python -m src.nn_gym
from src import utils
from src import data
from src import utils
from src import nets
import torch

from torch.utils.data import DataLoader

test_data = utils.load_dataset("test_dms")

utils.plot_trajectory(data[0])
