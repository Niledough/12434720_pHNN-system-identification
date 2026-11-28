# Run from the repo root:  python -m src.nn_gym
from src import utils

data = utils.load_dataset("dms")

utils.plot_trajectory(data[0])
