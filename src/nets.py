import pytorch.nn as nn
import pytorch as torch
import spdlayers


class PSDMatrix(nn.Module):
    """
    This network approximates positive semi-definite matrices (row-major format).
    To ensure that the matrix is positive semi-definite it is implemented as a lower diagonal matrix multiplied by its transpose.
    TODO: Furthermore, to ensure invertibility and stability in training, we add a small epsilon to the diagonal entries.
    """

    def __init__(self, num_inputs, num_outputs):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(num_inputs, 30),
            nn.Sigmoid(),
            nn.Linear(30, 20),
            nn.Sigmoid(),
            nn.Linear(30, 20),
            nn.Sigmoid(),
            nn.Linear(20, num_outputs),
            nn.Sigmoid(),
        )

    def forward(self, x):
        logits = self.layers()
        return logits


class SPDMatrix(nn.Module):
    """
    This fully connected NN where the output is a symmetric positive-definite matrix of shape output x output.
    It is immplemented using the spdlayers package (https://github.com/llnl/spdlayers/tree/main)
    The output is a matrix of shape dim_outputs x dim_outputs.
    """

    def __init__(self, dim_inputs: int, dim_outputs: int):
        super().__init__()

        in_shape = spdlayers.in_shape_from()
        self.layers = nn.Sequential(
            nn.Linear(dim_inputs, 30),
            nn.Sigmoid(),
            nn.Linear(30, 20),
            nn.Sigmoid(),
            nn.Linear(30, 20),
            nn.Sigmoid(),
            nn.Linear(20, in_shape),
            spdlayers.Cholesky(output_shape=dim_outputs,
                               symmetry='orthotropic',
                               positive='Exp')
            nn.Sigmoid(),
        )

    def forward(self, x):
        logits = self.layers(x)
        return logits

def spd(in_shape, out_shape,hidden_shape,depth):
    '''
    Generic network with sigmoid activation and an additional layer to make the output be SPD.
    !! If depth = 1, hidden_shape = out_shape !!
    '''
    in_shape_spd = spdlayers.in_shape_from(out_shape)
    n = nn.Sequential(nn.Linear(in_shape,hidden_shape),nn.Sigmoid())
    for _ in range(depth -1):
        n.append(nn.Linear(in_shape,hidden_shape),nn.Sigmoid())

    n.append(spdlayers.Cholesky(output_shape=out_shape,
            symmetry='orthotropic',
            positive='Exp'),nn.Sigmoid())
    return n


def mlp(in_shape, out_shape,hidden_shape,depth):
    '''
    Generic network with sigmoid activation.
    !! If depth = 1, hidden_shape = out_shape !!
    '''
    n = nn.Sequential(nn.Linear(in_shape,hidden_shape),nn.Sigmoid())
    for _ in range(depth -1):
        n.append(nn.Linear(in_shape,hidden_shape),nn.Sigmoid())
    return n


class pHNN(nn.Module):
    """
    Port Hamiltonian neuronal network composed of multiple networks 
    """
    def __init__(self, dim_inputs: int, dim_outputs: int):
        super().__init__()
        self.M_inv_net = spd(1,1,1,1)   # inverse of the mass matrix
        self.D_net = spd(1,1,1,1)       # damping/energy-dissipation term
        self.V_net = mlp(1,1,1,1)       # potential energy in the Hamiltonian
        self.g_net = mlp(1,1,1,1)       # input matrix
        self.register_buffer("J", torch.tensor([0., 1.],[-1.,0.])) # symplectic matrix
    

    def forward(self,x):
        q, p = x[:, :1], x[:, 1:] # slice input data while keeping dimensions correct

        return
    
    
    def hamiltonian(self, x):
        q, p = x[:, :1], x[:, 1:]
        minv = nn.functional.softplus(self.M_inv_net(q))
        return 0.5 * minv * p**2 + self.V_net(q)
