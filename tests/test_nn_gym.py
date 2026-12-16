import numpy as np
import torch
from torch.utils.data import DataLoader
from src import systems, nets, data


def test_embedded_phnn_makes_learning_progress(
    datasize=50, epochs=1, horizon=2, seed=1
):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)  # weight init and DataLoader shuffling
    init = rng.uniform(0.1, 1, 4)

    sys = systems.CartPole(
        {
            "cart_mass": init[0],
            "pole_mass": init[1],
            "length": init[2],
            "friction": init[3],
        },
        init_range=(1.0, 0.5, 1.0, 1.0),  # half widths of r, phi, r_dot, phi_dot
        force_range=(-2, 2),  # min and max forcing over the whole trajectory
        timedata=(0, 1, 0.05),  # starttime, endtime and stepsize
    )

    # generate the data "by hand" so that it is not saved on the disk
    trajectories = [sys.generate_trajectory(i) for i in range(datasize)]
    split = int(datasize * 0.7)
    train_data, validate_data = trajectories[:split], trajectories[split:]

    config = {"width": 32, "depth": 2, "horizon": horizon, "stepsize": sys.stepsize}
    baseline_model = nets.EmbeddedPHNN(**config)

    train_ds = data.SystemDataset(train_data, horizon=horizon)
    validation_ds = data.SystemDataset(validate_data, horizon=horizon)

    train_loader = DataLoader(train_ds, batch_size=datasize, shuffle=True)
    validation_loader = DataLoader(validation_ds, batch_size=datasize, shuffle=True)

    baseline_opt = torch.optim.Adam(baseline_model.parameters(), lr=1e-3)
    criterion = torch.nn.MSELoss()

    # validate untrained net
    untrained_validation_loss = 0
    with torch.no_grad():
        for _, (x0, u, target) in enumerate(validation_loader):
            validation_pred = baseline_model(x0, u, horizon=horizon)
            loss = criterion(validation_pred, target)
            untrained_validation_loss += loss.item()

        untrained_validation_loss /= len(validation_loader)

    # train
    for _ in range(epochs):
        baseline_model.train()
        for _, (x0, u, target) in enumerate(train_loader):

            traj_pred = baseline_model(x0, u, horizon=horizon)
            loss = criterion(traj_pred, target)
            baseline_opt.zero_grad()
            loss.backward()
            baseline_opt.step()

    # validate
    trained_validation_loss = 0
    with torch.no_grad():
        for _, (x0, u, target) in enumerate(validation_loader):
            validation_pred = baseline_model(x0, u, horizon=horizon)
            loss = criterion(validation_pred, target)
            trained_validation_loss += loss.item()

        trained_validation_loss /= len(validation_loader)

    assert (
        trained_validation_loss < untrained_validation_loss
    )  # trained model is better than untrained model
    return


def test_phnn_makes_learning_progress(datasize=50, epochs=1, horizon=2, seed=1):

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    init = rng.uniform(0.1, 1, 3)

    sys = systems.Dms(
        {"mass": init[0], "spring": init[1], "damping": init[2]},
        (1, 4.5),
        (0, 1),
        (0, 1, 0.05),
    )

    # generate the data "by hand" so that it is not saved on the disk
    trajectories = [sys.generate_trajectory(i) for i in range(datasize)]
    split = int(datasize * 0.7)
    train_data, validate_data = trajectories[:split], trajectories[split:]

    config = {"width": 32, "depth": 2, "horizon": horizon, "stepsize": sys.stepsize}
    baseline_model = nets.PHNN(**config)

    train_ds = data.SystemDataset(train_data, horizon=horizon)
    validation_ds = data.SystemDataset(validate_data, horizon=horizon)

    train_loader = DataLoader(train_ds, batch_size=datasize, shuffle=True)
    validation_loader = DataLoader(validation_ds, batch_size=datasize, shuffle=True)

    baseline_opt = torch.optim.Adam(baseline_model.parameters(), lr=1e-3)
    criterion = torch.nn.MSELoss()

    # validate untrained net
    untrained_validation_loss = 0
    with torch.no_grad():
        for _, (x0, u, target) in enumerate(validation_loader):
            validation_pred = baseline_model(x0, u, horizon=horizon)
            loss = criterion(validation_pred, target)
            untrained_validation_loss += loss.item()

        untrained_validation_loss /= len(validation_loader)

    # train
    for _ in range(epochs):
        baseline_model.train()
        for _, (x0, u, target) in enumerate(train_loader):

            traj_pred = baseline_model(x0, u, horizon=horizon)
            loss = criterion(traj_pred, target)
            baseline_opt.zero_grad()
            loss.backward()
            baseline_opt.step()

    # validate
    trained_validation_loss = 0
    with torch.no_grad():
        for _, (x0, u, target) in enumerate(validation_loader):
            validation_pred = baseline_model(x0, u, horizon=horizon)
            loss = criterion(validation_pred, target)
            trained_validation_loss += loss.item()

        trained_validation_loss /= len(validation_loader)

    assert (
        trained_validation_loss < untrained_validation_loss
    )  # trained model is better than untrained model
    return


def test_baseline_makes_learning_progress(datasize=50, epochs=1, horizon=2, seed=1):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    init = rng.uniform(0.1, 1, 3)

    sys = systems.Dms(
        {"mass": init[0], "spring": init[1], "damping": init[2]},
        (1, 4.5),
        (0, 1),
        (0, 1, 0.05),
    )

    # generate the data "by hand" so that it is not saved on the disk
    trajectories = [sys.generate_trajectory(i) for i in range(datasize)]
    split = int(datasize * 0.7)
    train_data, validate_data = trajectories[:split], trajectories[split:]

    config = {"width": 32, "depth": 2, "horizon": horizon, "stepsize": sys.stepsize}
    baseline_model = nets.Baseline(**config)

    train_ds = data.SystemDataset(train_data, horizon=horizon)
    validation_ds = data.SystemDataset(validate_data, horizon=horizon)

    train_loader = DataLoader(train_ds, batch_size=datasize, shuffle=True)
    validation_loader = DataLoader(validation_ds, batch_size=datasize, shuffle=True)

    baseline_opt = torch.optim.Adam(baseline_model.parameters(), lr=1e-3)
    criterion = torch.nn.MSELoss()

    # validate untrained net
    untrained_validation_loss = 0
    with torch.no_grad():
        for _, (x0, u, target) in enumerate(validation_loader):
            validation_pred = baseline_model(x0, u, horizon=horizon)
            loss = criterion(validation_pred, target)
            untrained_validation_loss += loss.item()

        untrained_validation_loss /= len(validation_loader)

    # train
    for _ in range(epochs):
        baseline_model.train()
        for _, (x0, u, target) in enumerate(train_loader):

            traj_pred = baseline_model(x0, u, horizon=horizon)
            loss = criterion(traj_pred, target)
            baseline_opt.zero_grad()
            loss.backward()
            baseline_opt.step()

    # validate
    trained_validation_loss = 0
    with torch.no_grad():
        for _, (x0, u, target) in enumerate(validation_loader):
            validation_pred = baseline_model(x0, u, horizon=horizon)
            loss = criterion(validation_pred, target)
            trained_validation_loss += loss.item()

        trained_validation_loss /= len(validation_loader)

    assert (
        trained_validation_loss < untrained_validation_loss
    )  # trained model is better than untrained model
    return
