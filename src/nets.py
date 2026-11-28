import pytorch as torch
import spdlayers


class PSDMatrix(torch.nn.Module):
    """
    This network approximates positive semi-definite matrices (row-major format).
    To ensure that the matrix is positive semi-definite it is implemented as a lower diagonal matrix multiplied by its transpose.
    TODO: Furthermore, to ensure invertibility and stability in training, we add a small epsilon to the diagonal entries.
    """

    def __init__(self, num_inputs, num_outputs):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(num_inputs, 30),
            torch.nn.Sigmoid(),
            torch.nn.Linear(30, 20),
            torch.nn.Sigmoid(),
            torch.nn.Linear(30, 20),
            torch.nn.Sigmoid(),
            torch.nn.Linear(20, num_outputs),
            torch.nn.Sigmoid(),
        )

    def forward(self, x):
        logits = self.layers()
        return logits


class SPDMatrix(torch.nn.Module):
    """
    This fully connected NN where the output is a symmetric positive-definite matrix of shape output x output.
    It is immplemented using the spdlayers package (https://github.com/llnl/spdlayers/tree/main)
    The output is a matrix of shape dim_outputs x dim_outputs.
    """

    def __init__(self, dim_inputs: int, dim_outputs: int):
        super().__init__()

        in_shape = spdlayers.in_shape_from()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(dim_inputs, 30),
            torch.nn.Sigmoid(),
            torch.nn.Linear(30, 20),
            torch.nn.Sigmoid(),
            torch.nn.Linear(30, 20),
            torch.nn.Sigmoid(),
            torch.nn.Linear(20, in_shape),
            spdlayers.Cholesky(output_shape=dim_outputs,
                               symmetry='orthotropic',
                               positive='Exp')
            torch.nn.Sigmoid(),
        )

    def forward(self, x):
        logits = self.layers()
        return logits


class Hamiltonian(torch.nn.Module):
    """
    Fully connected NN with smooth activations used to approximate the Hamiltonian
    """
