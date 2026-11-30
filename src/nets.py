import torch
import torch.nn as nn
import spdlayers

from src import utils


def spd(in_shape, out_shape, hidden_shape, depth):
    '''
    Fully connected NN whose output is a symmetric positive-definite matrix of shape out_shape x out_shape.
    Implemented using the spdlayers package (https://github.com/llnl/spdlayers/tree/main).
    depth = number of hidden layers.
    '''
    in_shape_spd = spdlayers.in_shape_from(out_shape)  # number of lower-triangular entries
    n = nn.Sequential(nn.Linear(in_shape, hidden_shape), nn.Sigmoid())
    for _ in range(depth - 1):
        n.append(nn.Linear(hidden_shape, hidden_shape))
        n.append(nn.Sigmoid())
    n.append(nn.Linear(hidden_shape, in_shape_spd))

    n.append(spdlayers.Cholesky(output_shape=out_shape,
                                symmetry='anisotropic',  # general SPD matrix
                                positive='Exp'))
    return n


def mlp(in_shape, out_shape, hidden_shape, depth):
    '''
    Generic network with sigmoid activation. depth = number of hidden layers.
    '''
    n = nn.Sequential(nn.Linear(in_shape, hidden_shape), nn.Sigmoid())
    for _ in range(depth - 1):
        n.append(nn.Linear(hidden_shape, hidden_shape))
        n.append(nn.Sigmoid())   
    n.append(nn.Linear(hidden_shape, out_shape))
    return n


class Baseline(nn.Module):
    """
    Black-box neural ODE: an MLP approximates the RHS f(x, u) and is unrolled with RK4.
    """
    def __init__(self, width, depth, horizon, stepsize, dim_state=2, dim_u=1):
        super().__init__()
        self.net = mlp(dim_state + dim_u, dim_state, width, depth)
        self.horizon = horizon
        self.unroll_stepsize = stepsize

    def rhs(self, x, u):
        # cat(..., dim=-1) glues thes data together along the last dimension
        # -> (batchsize, (q,p,u))
        return self.net(torch.cat([x, u], dim=-1))

    def forward(self, x0, u):
        """
        x0: (batchsize, dim_state) initial states, u: (batchsize, dim_u) constant input.
        Returns the predicted trajectory of shape (batchsize,horizon+1, dim_state), including x0.
        The shape needs to be like that because the DataLoader always stacks along a new first axis.
        """
        xs = [x0]
        for _ in range(self.horizon):
            xs.append(utils.rk4(self.rhs, xs[-1], self.unroll_stepsize, u))
        return torch.stack(xs,dim = 1)




class pHNN(nn.Module):
    """
    Port Hamiltonian neural network composed of multiple networks. not at all working atm.
    """
    def __init__(self, dim_inputs: int, dim_outputs: int):
        super().__init__()
        self.M_inv_net = spd(dim_inputs, dim_outputs, 10, 2)   # inverse of the mass matrix
        self.D_net = spd(dim_inputs, dim_outputs, 10, 2)       # damping/energy-dissipation term
        self.V_net = mlp(dim_inputs, dim_outputs, 10, 2)       # potential energy in the Hamiltonian
        self.g_net = mlp(dim_inputs, dim_outputs, 10, 2)       # input matrix
        self.register_buffer("J", torch.tensor([[0., 1.], [-1., 0.]]))  # symplectic matrix

    def forward(self, x, u):
        q, p = x[:, :1], x[:, 1:]  # slice input data while keeping dimensions correct
        H = self.hamiltonian(x)
        H.backward()
        dH = torch.tensor([p.grad()], [q.grad()])
        G = torch.tensor([0], [self.g_net(q)])
        return (self.J - self.D_net(q)) @ dH + G * u

    def loss(self, x):
        raise NotImplementedError

    def hamiltonian(self, x):
        q, p = x[:, :1], x[:, 1:]
        minv = nn.functional.softplus(self.M_inv_net(q))
        return 0.5 * minv * p**2 + self.V_net(q)
