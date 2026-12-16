import numpy as np
from src import systems, utils


def test_dms_energy_decays_without_forcing():
    init = np.random.uniform(0.1, 1, 3)
    sys = systems.Dms(
        {"mass": init[0], "spring": init[1], "damping": init[2]},
        (1, 4.5),
        (0, 0),  # no forcing
        (0, 1, 0.05),
    )
    H = sys.energy(sys.generate_trajectory(0)["states"])
    assert np.all(np.diff(H) <= 1e-8)


def test_cartpole_energy_decays_without_forcing():
    init = np.random.uniform(0.1, 1, 4)
    sys = systems.CartPole(
        {
            "cart_mass": init[0],
            "pole_mass": init[1],
            "length": init[2],
            "friction": init[3],
        },
        (1, 0.5, 1, 1),  # half widths of (r, phi, r_dot, phi_dot)
        (0, 0),  # no forcing
        (0, 1, 0.05),
    )
    H = sys.energy(sys.generate_trajectory(0)["states"])
    assert np.all(np.diff(H) <= 1e-8)
