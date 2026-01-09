import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


def damped_pendulum(beta, w0, t, theta0, v0, t0=0):
    """Defines the analytical solution to the underdamped pendulum problem
    with specific initial conditions.

    Args:
        beta (float): Damping coefficient (d in the original code).
        w0 (float): Natural frequency.
        t (torch.Tensor): Time vector (x in the original code).
        theta0 (float): Initial angle.
        v0 (float): Initial angular velocity.
        t0 (float): Initial starting time (default 0).
    """
    assert beta < w0, "System is not underdamped (beta must be < w0)"

    w_d = np.sqrt(w0**2 - beta**2)
    dt = t - t0

    C1 = theta0
    C2 = (v0 + beta * theta0) / w_d

    decay = torch.exp(-beta * dt)
    cos_term = torch.cos(w_d * dt)
    sin_term = torch.sin(w_d * dt)

    theta = decay * (C1 * cos_term + C2 * sin_term)
    return theta


class FCN(nn.Module):
    """Defines a fully connected network."""

    def __init__(self, N_INPUT, N_OUTPUT, N_HIDDEN, N_LAYERS):
        super().__init__()
        activation = nn.Tanh
        self.fcs = nn.Sequential(
            nn.Linear(N_INPUT, N_HIDDEN),
            activation(),
        )
        self.fch = nn.Sequential(
            *[
                nn.Sequential(
                    nn.Linear(N_HIDDEN, N_HIDDEN),
                    activation(),
                )
                for _ in range(N_LAYERS - 1)
            ]
        )
        self.fce = nn.Linear(N_HIDDEN, N_OUTPUT)

    def forward(self, x):
        x = self.fcs(x)
        x = self.fch(x)
        x = self.fce(x)
        return x


def plot_result(x, y, x_data, y_data, yh, xp=None, i=None):
    """Pretty plot training results.

    Args mirror the original notebook function; `i` is the training step.
    """
    plt.figure(figsize=(8, 4))
    plt.plot(x, y, color="grey", linewidth=2, alpha=0.8, label="Exact solution")
    plt.plot(
        x,
        yh,
        color="tab:blue",
        linewidth=4,
        alpha=0.8,
        label="Neural network prediction",
    )
    plt.scatter(x_data, y_data, s=60, color="tab:orange", alpha=0.4, label="Training data")
    if xp is not None:
        plt.scatter(
            xp,
            -0 * torch.ones_like(xp),
            s=10,
            color="tab:green",
            alpha=0.4,
            label="Physics loss training locations",
        )
    l = plt.legend(loc=(1.01, 0.34), frameon=False, fontsize="large")
    plt.setp(l.get_texts(), color="k")
    plt.xlim(0, 5)
    plt.ylim(-15, 15)
    if i is not None:
        plt.text(1.065, 0.7, f"Training step: {i+1}", fontsize="xx-large", color="k")
    plt.axis("off")


def save_gif_PIL(outfile, files, fps=5, loop=0):
    """Helper function for saving GIFs from a list of image paths."""
    imgs = [Image.open(file) for file in files]
    imgs[0].save(
        fp=outfile,
        format="GIF",
        append_images=imgs[1:],
        save_all=True,
        duration=int(1000 / fps),
        loop=loop,
    )
