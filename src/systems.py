# File containing all system specific methods

import numpy as np

#### DRIVEN MASS SPRING ####


def driven_mass_spring(t, y, c_force, c_mass, c_spring, c_damping, c_ang):
    v1, v2 = y
    F_ext = -c_force
    v1_dot = v2
    v2_dot = (-v1 * c_spring - v2 * c_damping + F_ext) / c_mass
    return [v1_dot, v2_dot]


def sample_init_condition_dms(r_min, r_max, seed=None):
    """
    sample initial condition randomly from uniform distribution such that
    p^2 + q^2 = r^2 and 1 <= r <= 4.5 (as in pHNN paper)
    """
    if seed != None:
        np.random.seed(seed)
    r = np.random.uniform(r_min, r_max)
    p = np.float64(np.random.uniform(0, r))
    q = np.sqrt(r**2 - p**2)
    return [p, q]


def test_sampling():
    NUM_SAMPLES = 20
    for i in range(NUM_SAMPLES):
        p, q = sample_init_condition_dms(1, 4.5, seed=i)
        r_0 = np.sqrt(p**2 + q**2)
        print(r_0)
    return
