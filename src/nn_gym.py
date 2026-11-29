# Run from the repo root:  python -m src.nn_gym
from src import utils

test_data = utils.load_dataset("test_dms")

utils.plot_trajectory(data[0])
