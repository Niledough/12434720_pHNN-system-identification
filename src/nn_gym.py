from src import data
from src import utils
from src import nets
from src import systems
import time
import copy


import numpy as np
import torch

from torch.utils.data import DataLoader


def get_horizon(schedule: dict, current_epoch: int):
    """
    return the horizon for the current epoch from the schedule.
    schedule is dict with structure: schedule = {<epoch>: <horizon>},
    where the specified horizon is used up until the specified epoch (inclusively).
    """
    for epoch, horizon in sorted(schedule.items()):
        if current_epoch <= epoch:
            return horizon
    return max(schedule.values())


def rollout_metrics(model, trajectories: list[dict], System) -> dict:
    """
    Unroll the model over the full length of all trajectories at once and
    return the state and energy MSE as defined in utils.get_MSE.
    """
    states = np.array([t["states"] for t in trajectories])  # (N, n_states, T)
    x0 = torch.tensor(states[:, :, 0], dtype=torch.float32)
    u = torch.tensor(np.array([t["u"] for t in trajectories]), dtype=torch.float32)

    with torch.no_grad():
        pred = model(x0, u, horizon=states.shape[-1] - 1)  # (N, T, n_states)

    # bring both into the data layout [state_1, ..., state_n].
    pred = {"states": list(pred.permute(2, 0, 1).numpy())}
    true = {"states": list(states.transpose(1, 0, 2))}
    return {
        "rollout_mse": float(utils.get_MSE(pred, true)),
        "energy_mse": float(utils.get_MSE(pred, true, use_ham=True, system=System)),
    }


def train(config: dict):
    """
    Takes a list of config dictionary and runs the training.
    Parameters:\n
        - "system": name of the system/dataset to be used \n
        - "model": name of the model to be used (as specified in nets.py)\n
        - "net_config": {"width": ..., "depth":..., "horizon": ...}\n
        - "number_epochs"\n
        - "batch_size"\n
        - "learning_rate"\n,
        - "seed"\n
        - "horizon_schedule": horizon per epoch  in the format {<epoch>: <horizon>}\n
        - "evaluate_every": the rollout metrics are computed every k epochs (and in the last epoch)\n
    Saves the best model (by validation energy mse) under "{config['model']}_h{config['net_config']['horizon']}_epo_{config['number_epochs']}_s{config['seed']}.
    Also saves the last model.
    Saves the history in the run folder under 'history.csv'.

    Returns the history, a list with one dict of metrics per epoch.
    """
    torch.manual_seed(config["seed"])

    # Build/load the system and model from the config
    System = systems.load_system(config["system"])
    # pass all of net_config through so model specific arguments also reach the model.
    model_args = {**config["net_config"], "stepsize": System.stepsize}
    model_raw = getattr(nets, config["model"])
    model = model_raw(**model_args)

    # Set up the torch objects
    train_data = System.load_dataset("train")
    validation_data = System.load_dataset("validate")
    train_ds = data.SystemDataset(train_data, horizon=config["net_config"]["horizon"])
    validation_ds = data.SystemDataset(
        validation_data, horizon=config["net_config"]["horizon"]
    )
    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True)
    validation_loader = DataLoader(validation_ds, batch_size=config["batch_size"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    criterion = torch.nn.MSELoss()
    # fixed subset so the train rollout metrics are comparable between epochs
    train_rollout_data = train_data[:20]
    history = []
    best_state = None
    best_score = np.inf

    schedule = config["horizon_schedule"]

    # Main training loop
    for epoch in range(config["number_epochs"]):
        horizon = get_horizon(schedule, epoch)
        epoch_start = time.perf_counter()
        model.train()
        epoch_train_loss = 0
        for _, (x0, u, target) in enumerate(train_loader):

            traj_pred = model(x0, u, horizon=horizon)
            # compare only the first "horizon + 1" steps
            loss = criterion(traj_pred, target[:, : horizon + 1])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()

        # Get per epoch losses
        epoch_validation_loss = 0
        with torch.no_grad():
            for _, (x0, u, target) in enumerate(validation_loader):
                validation_pred = model(x0, u)
                loss = criterion(validation_pred, target)
                epoch_validation_loss += loss.item()

            epoch_validation_loss /= len(validation_loader)

        epoch_train_loss /= len(train_loader)

        epoch_metrics = {
            "epoch": epoch,
            "train_loss": epoch_train_loss,
            "validation_loss": epoch_validation_loss,
            "horizon": horizon,
            "integrator_steps": len(train_ds) * horizon,
        }

        for metric, value in epoch_metrics.items():
            if np.isnan(value):
                raise ValueError(f"Metric '{metric}' is NaN")

        # Get per k epochs losses
        if (epoch + 1) % config["evaluate_every"] == 0 or epoch == config[
            "number_epochs"
        ] - 1:
            for name, value in rollout_metrics(model, validation_data, System).items():
                epoch_metrics[f"validation_{name}"] = value
            for name, value in rollout_metrics(
                model, train_rollout_data, System
            ).items():
                epoch_metrics[f"train_{name}"] = value
            if epoch_metrics["validation_energy_mse"] < best_score:
                best_score = epoch_metrics["validation_energy_mse"]
                best_state = copy.deepcopy(model.state_dict())

        # wall clock time of the whole epoch in seconds including the evaluation
        epoch_metrics["epoch_time"] = time.perf_counter() - epoch_start
        history.append(epoch_metrics)

    run_name = utils.get_run_name(config)
    # save model config and training history next to the weights
    # also save the last state to compare against best state
    System.save_model(model, f"{run_name}_laststate", model_args)
    model.load_state_dict(best_state)
    System.save_model(model, run_name, model_args)
    utils.save_csv(history, utils.RUNS_DIR / System.id / run_name / "history.csv")

    return history


def evaluate(run: str):
    """
    Evaluate a saved run on the test set over the whole horizon
    run: "<system id>/<run_name>".
    Returns a dict with the test metrics and the number of parameters.
    """
    system, model = systems.load_run(run)
    test_data = system.load_dataset("test")

    results = {
        "run": run,
        "model": type(model).__name__,
        "number_of_parameters": sum(p.numel() for p in model.parameters()),
    }
    for name, value in rollout_metrics(model, test_data, system).items():
        results[f"test_{name}"] = value
    return results


def compare(configs: list[dict], seeds: list[int], name: str):
    """
    Train and evaluate every config with every seed. configs differ in the model (and its net_config),
    all of them have to use the same system. Saves one row per run to runs/<system id>/<name>.csv
    and returns the rows.
    """
    rows = []
    number_items = len(configs) * len(seeds)
    print(f"training and evaluating {number_items} model configurations.\n")
    run_counter = 0
    for config in configs:
        for seed in seeds:
            run_counter += 1
            seeded_config = {
                **config,
                "seed": seed,
            }
            run = f"{config['system']}/{utils.get_run_name(seeded_config)}"

            # only train if the run doesn't exist yet
            if systems.load_run(run) is None:
                history = train(seeded_config)
            else:
                print(f"{run} already exists, skipping training.")
                history = utils.read_history(run)
            results = evaluate(run)
            results["seed"] = seed
            train_time = sum(row["epoch_time"] for row in history)
            results["training_time"] = train_time
            results["integrator_steps"] = sum(
                row["integrator_steps"] for row in history
            )
            rows.append(results)
            print(f"finished train + eval for config {run_counter}/{number_items}.\n")
            print(f"trained for {train_time:.1f} seconds.\n")
    utils.save_csv(rows, utils.RUNS_DIR / configs[0]["system"] / f"{name}.csv")
    return rows


def summarize(rows: list[dict], metric="test_rollout_mse"):
    """mean and standard deviation of a metric per model"""
    summary = {}
    for model in dict.fromkeys(row["model"] for row in rows):
        values = [row[metric] for row in rows if row["model"] == model]
        summary[model] = {"mean": np.mean(values), "std": np.std(values)}
    return summary
