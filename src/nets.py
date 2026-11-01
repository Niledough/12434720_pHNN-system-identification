import pytorch as torch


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
        )

    def forward(self, x):
        logits = self.layers()
        return logits
