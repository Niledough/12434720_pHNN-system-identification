import torch
import torch.nn as nn

from src import utils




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

class SPD(nn.Module):
    def __init__(self, in_dim, n, width, depth, strict=True,eps =1e-3):
        super().__init__()
        self.n = n
        self.mlp_out = self.n * (self.n +1)//2 # number of elements on the lower diagonal of an n by n matrix
        self.net = mlp(in_dim,self.mlp_out,width, depth)
        self.strict = strict # if the matrix is SPD (strict == True) or PSD (strict ==False)
        self.eps = eps
        tril = torch.tril_indices(n, n)
        self.register_buffer("tril", tril)
        self.register_buffer("diag", tril[0] == tril[1])

    def forward(self, q):
        """
        output of the format (B,n,n)
        """
        out = self.net(q) # (B,#elements on lower diag (2))
        if self.strict:
            # positive diagonal, applied to out before filling L to avoid in-place trouble
            out = torch.where(self.diag, torch.nn.functional.softplus(out) + self.eps, out)
        # create new matrix in place of the old one
        L = q.new_zeros(q.shape[0], self.n, self.n) #(B,2,2)
        L[:, self.tril[0], self.tril[1]] = out
        return L @ L.mT                          
        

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

    def forward(self, x0, u, horizon=None):
        """
        x0: (batchsize, dim_state) initial states, u: (batchsize, dim_u) constant input.
        horizon: number of RK4 steps; defaults to the training horizon self.horizon.
                 Pass a larger value to roll out full trajectories at evaluation time.
        Returns the predicted trajectory of shape (batchsize,horizon+1, dim_state), including x0.
        """
        horizon = self.horizon if horizon is None else horizon
        xs = [x0]
        for _ in range(horizon):
            xs.append(utils.rk4(self.rhs, xs[-1], self.unroll_stepsize, u))
        #The shape needs to be like that because the DataLoader always stacks along a new first axis.
        return torch.stack(xs,dim = 1)




class pHNN(nn.Module):
    """
    Port Hamiltonian neural network composed of multiple networks. The RHS f(x, u) from (8) is unrolled with RK4.
    """
    def __init__(self, width, depth, horizon, stepsize, dim_q=1, dim_u=1):
        super().__init__()
        self.dim_q = dim_q
        self.dim_u = dim_u
        self.horizon = horizon
        self.unroll_stepsize = stepsize
        self.M_inv_net = SPD(dim_q, dim_q, width, depth, strict=True)  # inverse of the mass matrix (B,n_q,n_q)
        self.D_net = SPD(dim_q, 2 * dim_q, width, depth, strict=False)  # damping/energy-dissipation term (B,2n_q,2n_q)
        self.V_net = mlp(dim_q, 1, width, depth)  # potential energy in the Hamiltonian (B,1)
        self.g_net = mlp(dim_q, dim_q * dim_u, width, depth)  # input matrix, flattened (B,n_q*n_u)
        I, Z = torch.eye(dim_q), torch.zeros(dim_q, dim_q)
        self.register_buffer("J", torch.cat([torch.cat([Z, I], dim=1), torch.cat([-I, Z], dim=1)], dim=0))  # symplectic matrix

    def rhs(self, x, u):
        """
        x: (B,2n_q) state, u: (B,n_u) input. Returns dx/dt of shape (B,2n_q).
        """
        # autograd is needed for dH/dx even when called under torch.no_grad() (e.g. in unroll_model)
        with torch.enable_grad():
            # the data has no grad, the RK4 stages inside the unrolling do (and must stay in the graph)
            if not x.requires_grad:
                x = x.detach().requires_grad_(True)
            q = x[:, :self.dim_q]  # slice input data while keeping dimensions correct
            H = self.hamiltonian(x)  # (B,1)
            # sum works since H[i] only depends on x[i]; create_graph so the loss can backprop through dH/dx
            (dHdx,) = torch.autograd.grad(H.sum(), x, create_graph=True)  # (B,2n_q)

            G = self.g_net(q).view(-1, self.dim_q, self.dim_u)  # (B,n_q,n_u)
            Gu = (G @ u.unsqueeze(-1)).squeeze(-1)  # (B,n_q)
            Gu = torch.cat([torch.zeros_like(Gu), Gu], dim=-1)  # [0, g(q)u] -> (B,2n_q)
            return ((self.J - self.D_net(q)) @ dHdx.unsqueeze(-1)).squeeze(-1) + Gu

    def hamiltonian(self, x):
        q, p = x[:, :self.dim_q], x[:, self.dim_q:]# (B,n_q)
        minv = self.M_inv_net(q)  # (B,n_q,n_q)
        # kinetic energy p^T M^-1 p: (B,1,n_q) @ (B,n_q,n_q) @ (B,n_q,1) -> (B,1)
        T = 0.5 * (p.unsqueeze(1) @ minv @ p.unsqueeze(-1)).squeeze(-1)
        return T + self.V_net(q)  # (B,1)

    def forward(self, x0, u, horizon=None):
        """
        Same as Baseline.forward. Returns the predicted trajectory of shape (B,horizon+1,2n_q), including x0.
        """
        horizon = self.horizon if horizon is None else horizon
        xs = [x0]
        for _ in range(horizon):
            xs.append(utils.rk4(self.rhs, xs[-1], self.unroll_stepsize, u))
        return torch.stack(xs, dim=1)
