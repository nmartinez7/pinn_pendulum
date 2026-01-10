# Physics Informed Neural Networks (PINN)
Educational repo for learning about physics informed neural networks (PINNs) and their applications

## Problem overview
Physics informed neural networks (PINNs) are a kind of neural network that incorporates physical laws
into the loss function so that the learning process is consistent with the underlying physics
and the model can generalise effectively on unseen data. Additionally, these models can be more effective
with limited or noisy training data.

In the case of a damped, linear pendulum, with the aproximation that for a small amplitude we have 
$\sin \theta \approx \theta$, the governing equation is the following linear, second-order ordinary
differential equation seen below:

$$
\ddot{\theta} + \lambda \dot{\theta} + \omega^2 \theta = 0
$$

Where $\theta$ is the angle, $\lambda$ is the damping coefficient, and $\omega$ is the angular frequency.

For convenience, $\beta = \frac{\lambda}{2}$. The analytical solution for the underdamped pendulum ($\beta < \omega$) is
given by:

$$
\theta(t) = e^{-\beta t} (A \cos \omega_* t + B \sin \omega_* t)
$$


Where $\omega_* = \sqrt{\omega^2 - \beta^2}$ .

<br>

The exercise walk-through is done in the **`pinn_pendulum.ipynb`** jupyter notebook, and the functions used in the notebook can be found in **\utils**.

### Intro/visualization

Assuming an initial angle $\theta_0 = 10.0^\circ$.

<p align="center">
  <img src="temp_plots/underdamped_pendulum.png" width="600" alt="Centered Logo">
</p>

### Naive/conventional neural network
Let's say we only have training data for the first 2 seconds:

<p align="center">
  <img src="temp_plots/training_data.png" width="600" alt="Centered Logo">
</p>

A conventional, feed-forward, 3-layer neural network with 32 hidden-units in each layer, would behave
in the following way:

<p align="center">
  <img src="nn.gif" width="600" alt="Centered logo">
</p>

Incapable of properly generalising on unseen data.

### PINN
The PINN's loss function incorporates the physics, accelerating/enabling the network to find the solution to the
differential equation, figure below courtesy of [Mathworks](https://uk.mathworks.com/discovery/physics-informed-neural-networks.html):

<br>

<p align="center">
  <img src="temp_plots/pinn_loss_function_mathworks.PNG" width="600" alt="Centered Logo">
</p>

The PINN, with the same architecture/number of parameters of the conventional neural network, would behave in the following way:

<p align="center">
  <img src="pinn.gif" width="600" alt="Centered logo">
</p>

---

## (Optional/Recommended) Setup python virtual environment
```
python3 -m venv env
```

### Activate environment
Linux/mac:
```
source env/bin/activate
```
Windows:
```
env\Scripts\activate
```
---
## Install the required packages
```
pip install -r requirements.txt
```

---