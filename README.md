# Applied Deep Learning Project WS 2026: Energy-Shaping Controller based on Dissipative SymODE-Network

## TODO:

-   [x] specify error metric
-   [ ] specify error target
-   [ ] specify achieved error
-   [ ] update time spent
-   [x] implement checkpointing
-   [ ] check good practice
    -   [ ] no abbreviations in var names
    -   [ ] check documentation -> Read the docs
    -   [ ] update requirements.txt<
    -   [ ] create Tests
    -   [ ] preprocessing
    -   [ ] postprocessing 
    -   [ ] learning
    -   [ ] make sure application can be run easily + is documented how to do so -> Continuous integration server
    -   [ ] auto-format code
    -   [ ] store weights in suitable format
-   [ ] Testing
    -   [ ] different initial condition



## Assignment 2 Deliverables

### Error Metric

As the goal of the model is to predict the system trajectory, the metric employed is the mean squared error over a certain number of time steps (called horizon). With the true system states $X_i$, the model predicted states $\hat{X}_i$ at the discrete timestep $i$ and the horizon $\tau$ the error is defined as:
$$
L_{\tau} = \frac{1}{\tau}\sum_{k = 1}^\tau{(X_i-\hat{X}_i)^2}.
$$
Theoretically we\ want the horizon to be as long as possible because with more time, the drift in energy  that the hamiltonian formulation aims to alleviate, becomes more apparent. We keep in mind that the model we train approximates the right hand side of the ordinary differential equation governing the system behavior. Therefore in order to determine the next states for the system, we need to integrate the model output. So each element in the loss sum means performing one RK4 step which calls the model 4 times. The computational cost of this procedure is high and has a significant impact on training time. Therefore it makes sense to chose $\tau < \max{\tau}$ during training to be able to process enough samples within the computational budget. For the evaluation we define a separate error $L_{\max \tau}$ which takes the initial state of the validation/ testing data and integrates the model over the whole available trajectory of length $\max \tau$, in order to estimate the long term prediction quality.

### Error Goal

Unfortunately [ref 6][6] is very unclear about the model parameters and test scenario. Because [ref 6][6] is a continuation of [ref 5][5] (its largely identical but only used Sym ODEN, which is the same as DSODEN but without the damping matrix) by the same authors, it seems they implicitly assume that some parameters are the same in both papers. So i will try to get and overview over the parameters here. One Important metric missing in [ref 6][6] is the number of samples per epoch. There are numbers for it provided in [ref 5][5] but with otherwise identical parameters the error rates are different to [ref 6][6] so it can't be trusted. However this is an important metric because it is very likely that a large generic neural network with a sensible number of parameters can also achieve good performance when predicting the system trajectory if provided enough data. With less data the model is forced to rely more on broader learned knowledge about the system, which is exactly what the prior, itroduced through the Hamiltonian, aims to provide. For the Cartpole system, the relevant parameters in [ref 6][6] are:

| Parameter              | Baseline NN       | DSODEN            | Baseline/DSODEN |
| ---------------------- | ----------------- | ----------------- | --------------- |
| $\#$ model parameters  | $1.01 \cdot 10^6$ | $0.53 \cdot 10^6$ | $1.91$          |
| test error $L_{\tau}$  | $20.07 \pm 26.42$ | $1.37 \pm 1.3$    | $14.65$         |
| train error $L_{\tau}$ | $12.92 \pm 15.58$ | $0.88 \pm 0.89$   | $14.68$         |
| prediction error       | $268.24\pm204.15$ | $8.32\pm 7.81$    | $32.21$         |
| horizon $\tau$         | $3$               | $3$               | $1$             |
| epochs                 | $1000$            | $1000$            | $1$             |
| activation function    | $\tanh$           | $\tanh$           | $-$             |
| integrator             | RK4               | RK4               | $-$             |
| optimizer              | ADAM              | ADAM              | $-$             |
| learning rate          | $1\cdot 10^{-3}$  | $1\cdot 10^{-3}$  | $1$             |

In [ref 5][5] section D, hyperparameter tuning for the horizon is performed and it shows that increasing the horizon clearly gives better results but also takes longer to compute. In their study they don't find a maximum horizon after which performance drops. Therefore i will try to increase the model performance by experimenting with horizon scheduling to increase performance while keeping the computational budget similar, as fine tuning the model architecture doesn't make much sense under that premise.

So i will compare a naive-baseline, fully-connected neural network to my DSODEN implementation with only half the number of parameters as the naive baseline. Furthermore the number of samples will be fixed at 70 for training and 15 for testing and validation respectively and training will be done over 30 epochs. From that i will establish a baseline for the baseline to DSODEN ratio, which we will try increase by 5 percent. The baseline will not be tuned further so the improvement only 

So for this project we will be testing with the following setup

| Parameters in [ref 6][6] | Baseline NN       | DSODEN           | Baseline/DSODEN Target |
| ------------------------ | ----------------- | ---------------- | ---------------------- |
| $\#$ model parameters    | $10785$           | $5033$           | $\sim 2$               |
| test error               | $20.07 \pm 26.42$ | $1.37 \pm 1.3$   | $> 16$                 |
| train error              | $12.92 \pm 15.58$ | $0.88 \pm 0.89$  | $-$                    |
| horizon $\tau$           | $3$               | $3$              | $1$                    |
| epochs                   | $1000$            | $1000$           | $1$                    |
| activation function      | $\tanh$           | $\tanh$          | $-$                    |
| integrator               | RK4               | RK4              | $-$                    |
| optimizer                | ADAM              | ADAM             | $-$                    |
| learning rate            | $1\cdot 10^{-3}$  | $1\cdot 10^{-3}$ | $1$                    |

## Modifications since Deadline 1:

I've expanded the scope of the Project such that the final goal is implementing an energy shaping controller using the Dissipative SymODE-Network (DSODEN) framework as introduced in [ref 6][6]. Generally the model structure is very similar to [ref 2][2], with the main difference that in [ref 6][6] the forcing term is known. This structure is much better suited for implementing a controller, whereas the formulation with unknown forcing is just plain system identification. However the controller is more of a demo of the model capabilities so i will keep it for Assignment 3. 

For Assignment 2 i want to stick to the system identification part of the framework. Namely i want to evaluate how well the DSODEN can predict the system trajectory of a pendulum on a cart (Cartpole) system.

The system choice is motivated by the structure of the DSODEN formulation, which requires that a global coordinate system in which all the states reside exists. This is the case for e.g a mass-spring system ( the state is just the position and its derivatives) but also the Cartpole. However dealing with this becomes much more complicated as the dimensionality increases as is shown in [ref 3][3] and would go beyond the scope of this project. Because the topic is rather new, there is not many papers dealing with the application of this to real world systems and simulating the systems is the canonical choice. The biggest advantage of simulating the system is it gives access to the ground truth of the system, which is crucial for experimental system identification methods. So the main system i want to investigate is the Cartpole system (see : XXX).  

## Project Outline

For this "Bring your own method" type project, i want to investigate Port-Hamiltonian Neural Networks (pHNN) applied as energy shaping controllers.

Hamiltonian Neural Networks (HNN) were introduced in [ref 1][] and extended to be able to capture damping and forcing as well in [ref 2][] (pHNN). Generally, if one knows the connection between applied forces and system-response, it can be used to control said system i.e. bring it to a desired state. So the pHNN formulation was adapted to incorporate known external forces into the formulation for undampened systems in [ref 5][] and further refined to also include damping in [ref 6][]. Crucially, [ref 5][] points out how modifying (shaping) the Hamiltonian can be used to synthesize an energy-shaping controller and [ref 6][6] also points it out, but it is not implemented for the framework from [ref 6][6]. 

### Motivation for the Topic

Many advanced control algorithms, like Model Predictive Control, rely heavily on an accurate state model of the system that is to be controlled. Historically, the modeling required careful parameter determination, e.g through extensive experiments for example in wind tunnels. While generic black-box neural networks (NN) are a promising approach to predicting system dynamics directly from the data, they don't provide any physical guarantees. As a consequence of this, huge amounts of data are required to get to an acceptable level of adherence to the physical laws, which still doesn't necessarily generalize well to unseen regions in state-space. This is a problem that physics-informed neuronal networks (PINN) try to solve through various mechanisms ([ref 4][4]). Often, the sought-after guarantees, come in the form of conservation laws like energy conservation for a closed system. Generally, this conserved quantity is characterized by the Hamiltonian, which is the total energy in the system as a function of the state. One approach making use of this concept is Hamiltonian neuronal networks (HNN). More generic PINN approaches would, e.g evaluate the loss with regard to how accurately the Hamilton is adhered to i.e. energy is preserved, but this only yields a soft constraint on energy preservation. HNNs on the other hand, make creative use of backpropagation (see below) to guarantee that the energy in the system is conserved. The HNN framework has been extended to port-hamiltonian NNs (pHNN) which make it possible to also capture energy dissipation and unknown time-dependent control forces. More current research is concerned with incorporating known forcing terms into the formulation ([ref 3][3]), which is a crucial stepping stone for utilizing the inverse model as a controller.

### Hamiltonian Mechanics

As mentioned before, Hamiltonian mechanics describe systems not though forces, as Newtonian mechanics do, but rather through the kinetic and potential energy of a system. Where in the Newtonian system forces would be acting on a mass, in the Hamiltonian system we examine how energy is transferred from kinetic to potential energy and vice versa. One of the main concepts in Hamiltonian mechanics is that we only need position $\mathbf{q}$  and (generalized) momentum $\mathbf{p}$ to describe the state of a system. So the Hamiltonian can be given as: 

```math
H(\mathbf{q}, \mathbf{p}) = \frac{1}{2}\, \mathbf{p}^{\top} \mathbf{M}^{-1}(\mathbf{q})\, \mathbf{p} + V(\mathbf{q})\tag{1}
```

where $\mathbf{M}(\mathbf{q})$ (TODO: why is this a function of q? ) is the mass matrix and $V(\mathbf{q})$ is the potential energy of the system. By considering $p = mv$ we can translate the formulation to Newtonian mechanics to get $H(x,\dot{x}) = \frac{1}{2} m \dot{x}^2 + E_{pot}(x)$ .  So we get that $\mathbf{q} = x$ and $\mathbf{p} = \mathbf{M} \dot{x}$. 

### pHNN Formulation

First, the generic HNN formulation following [ref 1][1] for a system with states $\boldsymbol{p}$ and $\boldsymbol{q}$. Without proof, assume that the Euler-Lagrange Equation

```math
\frac{\partial \mathcal{L}}{\partial \boldsymbol{q}} - \frac{d}{dt}\frac{\partial \mathcal{L}}{\partial \dot{\boldsymbol{q}}} = 0 
```

yields Hamilton's equation:

```math
\frac{d\boldsymbol{q}}{dt} = \frac{\partial \mathcal{H}}{\partial \boldsymbol{p}}, \quad \frac{d\boldsymbol{p}}{dt} = -\frac{\partial \mathcal{H}}{\partial \boldsymbol{q}}. \tag{2}
```

From (2) we can see that moving in the direction $\boldsymbol{S}_{\mathcal{H}} = \left(\frac{\partial \mathcal{H}}{\partial \boldsymbol{p}}, -\frac{\partial \mathcal{H}}{\partial \boldsymbol{q}}\right)$, the so-called symplectic gradient, gives the time evolution of the system. In contrast to the ordinary gradient, which changes $\mathcal{H}$ as quickly as possible, moving along the symplectic gradient keeps $\mathcal{H}$ exactly constant:

```math
\frac{d\mathcal{H}}{dt} = \frac{\partial \mathcal{H}}{\partial \boldsymbol{q}}^{\top}\dot{\boldsymbol{q}} + \frac{\partial \mathcal{H}}{\partial \boldsymbol{p}}^{\top}\dot{\boldsymbol{p}} = \frac{\partial \mathcal{H}}{\partial \boldsymbol{q}}^{\top}\frac{\partial \mathcal{H}}{\partial \boldsymbol{p}} - \frac{\partial \mathcal{H}}{\partial \boldsymbol{p}}^{\top}\frac{\partial \mathcal{H}}{\partial \boldsymbol{q}} = 0. \tag{3}
```

Generally, in order to ensure that $(2)$ i.e. energy conservation is respected, the model is trained to output a single scalar $`\mathcal{H}_\theta(\boldsymbol{q}, \boldsymbol{p})`$ which is then differentiated using the Autograd method with respect to its input states ($\boldsymbol{q}, \boldsymbol{p}$). This gradient can then be compared to the temporal derivative of the training-data states to yield the cost function $(4)$. 

```math
\mathcal{L}_{\text{HNN}} = \left\| \frac{\partial \mathcal{H}_\theta}{\partial \boldsymbol{p}} - \dot{\boldsymbol{q}} \right\|_2^2 + \left\| \frac{\partial \mathcal{H}_\theta}{\partial \boldsymbol{q}} + \dot{\boldsymbol{p}} \right\|_2^2. \tag{4}
```

Since (3) holds for any scalar function, the learned $`\mathcal{H}_\theta`$ is conserved by construction, independent of the training outcome. Training only determines how closely $`\mathcal{H}_\theta`$ resembles the true energy of the system.

The previous HNN assumes a closed system and therefore cannot represent energy dissipation or external forces. [Ref 2][2] address this by embedding the port-Hamiltonian formulation instead:

TODO: make formulation with D consistent again

```math
\begin{bmatrix} \dot{\boldsymbol{q}} \\ \dot{\boldsymbol{p}} \end{bmatrix} =
\left( \begin{bmatrix} \boldsymbol{0} & \boldsymbol{I} \\ -\boldsymbol{I} & \boldsymbol{0} \end{bmatrix} - D_\theta \right)
\begin{bmatrix} \partial \mathcal{H}/\partial \boldsymbol{q} \\ \partial \mathcal{H}/\partial \boldsymbol{p} \end{bmatrix}
+ \begin{bmatrix} \boldsymbol{0} \\ \boldsymbol{F}(t) \end{bmatrix} \tag{5}
```

where $\boldsymbol{D}_\theta \succeq 0$ models damping and $\boldsymbol{F}(t)$ an external time-dependent force. Three components are learned: a network for the Hamiltonian $$, a network for the force $$, and a single trainable parameter for the damping $$. Energy is no longer conserved, but it can only change through these two terms:

```math
\frac{d\mathcal{H}}{dt} = -\frac{\partial \mathcal{H}}{\partial \boldsymbol{p}}^{\top} \boldsymbol{D} \frac{\partial \mathcal{H}}{\partial \boldsymbol{p}} + \frac{\partial \mathcal{H}}{\partial \boldsymbol{p}}^{\top} \boldsymbol{F}(t) \tag{6}
```

i.e. damping can only remove energy, while the force injects or extracts power. The loss extends (4) by $`L_1`$ penalties on force and damping, which discourages the network from attributing dynamics to spurious forcing or damping terms:

```math
\mathcal{L}_{\text{pHNN}} = \left\| \hat{\dot{\boldsymbol{q}}} - \dot{\boldsymbol{q}} \right\|_2^2 + \left\| \hat{\dot{\boldsymbol{p}}} - \dot{\boldsymbol{p}} \right\|_2^2 + \lambda_F \left\| \boldsymbol{F}_{\theta_2} \right\|_1 + \lambda_N \left\| \boldsymbol{N}_{\theta_3} \right\|_1. \tag{7}
```

### Dissipative Symplectic ODE-Network 

The previous pHNN formulation assumes an unknown time dependent external force acting on the system  and only allows for scalar damping to be learned. In [ref 6][6], pHNN is expanded to allow for a damping matrix and crucially constant known external forces to be applied (DSODEN). This results in the following port-Hamiltonian formulation

```math
\begin{bmatrix} \dot{q} \\ \dot{p} \end{bmatrix}
=
\left(
\begin{bmatrix} 0 & I \\ -I & 0 \end{bmatrix}
- D_{\theta}(q)
\right)
\begin{bmatrix} \dfrac{\partial H_{\theta}}{\partial q} \\[6pt] \dfrac{\partial H_{\theta}}{\partial p} \end{bmatrix}
+
\begin{bmatrix} 0 \\ g(q)_{\theta} \end{bmatrix} u
= f(\mathbf{q},\mathbf{p},\mathbf{u})_\theta
\tag{8}

```

where $g(q)_\theta$ represents the input matrix and the subindex $()_\theta$ denotes that the matrix is learned by a NN. The Hamiltonian is defined as 

```math
H(\mathbf{q}, \mathbf{p}) = \frac{1}{2}\, \mathbf{p}^{\top} \mathbf{M}_\theta^{-1}(\mathbf{q})\, \mathbf{p} + V(\mathbf{q})_\theta\tag{1}
```

Where M is positive definite

 This network is interpreted as an approximation to the right-hand side (RHS) of ODE system that governs the behavior of the system. As with all ODEs, integrating $(8)$ yields the trajectories of the states. But now, instead of constructing a loss function like $(4)$, involving the derivatives of the Hamiltonian and an approximation of the derivatives of the observed states, we integrate $f(\mathbf{q},\mathbf{p},\mathbf{u})_\theta$ over $\tau$ timesteps to get $\hat{\mathbf{X}}_\theta$ and compare it to the observation data $\mathbf{X}$ in the loss function 

```math
L_\tau = ||\mathbf{X}_\theta-\hat{\mathbf{X}}||^2_2 \tag{9}
```

Looking at our loss function $(9)$, we can see that it only depends on our network $(8)$ through the solver used to evolve the trajectories (this is sometimes called "unrolling" the trajectory in the literature). Therefore the solver needs to be differentiable. Luckily any e.g RK4 solver fulfills that.

### Energy Shaping Controller



### Example: Mass-Spring System

Consider a mass-spring system described by the second order ODE

```math
m\ddot{x} = -kx -c\dot{x} + F_{external}
```

which can be turned into a corresponding first order system by defining $v_1 = x$ and $v_2 = \dot{x}$, yielding

```math
\begin{bmatrix}
\dot{v_1} \\ \dot{v_2}
\end{bmatrix}
= \begin{bmatrix}
v_2 \\
\frac{1}{m}(-kv_1 - cv_2 + F_{ext})
\end{bmatrix}
```

We can write this as:

```math
f(\mathbf{q},\mathbf{p},\mathbf{u}) = \begin{bmatrix}
\mathbf{p}/m \\
- k \mathbf{q} - c\mathbf{p} /m + u 
\end{bmatrix}
```

So we see that our network in $(8)$ approximates the RHS of our first order system. 


## Scope of this project [Outdated (see Modifications) ] 

This project aims to do system identification using a pHNN following [ref 2][2] and then try to improve on that baseline by experimenting with different network architectures. If the progress of the project admits, it would also be interesting to try to incorporate known forcing terms into that formulation to try to use it as a simple controller. Furthermore, degradation of the performance for different levels of "measurement" noise could be investigated, though no reference numbers for that exist in [ref 2][2].

## Dataset

As the phenomena that the pHNN wants to recover can often be described by simple equations, generating the data from simulations is a commonly used and very practical approach. In systems where energy is preserved, it is likely that oscillations occur, so driven, dampened oscillators lend themselves very well to demonstrating the capabilities of the method. Canonical examples of this are forced and dampened mass-spring systems and Duffing oscillators, which are both used for benchmarking in [ref 2][2]. Because both oscillators can be represented as Ordinary Differential Equations (ODEs), exact solutions can be determined through standard methods. Finally, sampling and possibly perturbing the signal with noise yields input ($x$) and output ($\dot{x}$) data for the Machine Learning (ML) problem.

## Work Breakdown

| Task                                                  | Content                                                      | Estimate |
| ----------------------------------------------------- | ------------------------------------------------------------ | -------- |
| Literature review & proposal                          | Reading HNN / pHNN papers, writing this proposal             | 5 h      |
| Ponder if its a good idea to expand the project scope | excitement about papers and interesting topic, doubting myself | 1 h      |
| Dataset collection                                    | Implementing the forced/damped mass-spring and Duffing systems, generating trajectories and time derivatives with an ODE solver, adding measurement noise, train/test splits | 5 h      |
| Designing and building the network                    | Implementing HNN and pHNN                                    | 10 h     |
| Training and fine-tuning                              | Reproducing the pHNN baseline results, experimenting with architecture changes, evaluation of state/energy rollout error, noise robustness study | 4 h      |
| Building an application                               | Small demo showing rollouts, learned force and damping, and energy over time compared to ground truth | 10 h     |
| Writing the final report                              | Method, experiments, results, discussion                     | 12 h     |
| Preparing the presentation                            | Slides and rehearsal                                         | 3 h      |
| **Total**                                             |                                                              | **50 h** |

Incorporating known forcing terms for control is a stretch goal and is not included in this estimate.



## AI Usage

I used Claude Code to:

-   write additional Comments in the Code 
-   explain concepts to me
-   implement the Embedded PHNN net and the cartpole system.
    -   the only difference between the embedded PHNN (EmbeddedPHNN net + Cartpole system) to the generic PHNN (PHNN net + DampenedMassSpring (DMS) system) is how many states the system can have. The architecture of the networks is the same except for the number of in and outputs so all the deep learning can also be performed on the DMS system with the hand-implemented PHNN net. Its only drawback is that the DMS system makes for an trivial control system. Because i got really excited about the possibility of implementing a controller, i got a bit sidetracked and thought it was super important to do all the work on the embedded system, which made everything pretty complicated

## References

1.   Greydanus, Dzamba, Yosinski: [Hamiltonian Neural Networks](https://arxiv.org/abs/1906.01563), NeurIPS 2019 

2.   Desai et al.: [Port-Hamiltonian Neural Networks for Learning Explicit Time-Dependent Dynamical Systems](https://arxiv.org/abs/2107.08024), Phys. Rev. E 2021 

3.   Duong et al.: [Port-Hamiltonian Neural ODE Networks on Lie Groups For Robot Dynamics Learning and Control](https://arxiv.org/abs/2401.09520), 2024 

4.   Karniadakis et al.: [Physics-informed machine learning](https://www.nature.com/articles/s42254-021-00314-5), Nature Reviews Physics 2021 

5.   Zhong et al.:[Symplectic ODE-Net: Learning Hamiltonian Dynamics with Control](https://arxiv.org/abs/1909.12077), Published as a Conference Paper at ICLR 2020

6.   Zhong et al.: [Dissipative SymODEN: Encoding Hamiltonian Dynamics with Dissipation and Control into Deep Learning](http://arxiv.org/abs/2002.08860), Published at ICLR 2020

     [1]: https://arxiv.org/abs/1906.01563
     [2]: https://arxiv.org/abs/2107.08024
     [3]: https://arxiv.org/abs/2401.09520
     [4]: https://www.nature.com/articles/s42254-021-00314-5
     [5]: https://arxiv.org/abs/1909.12077
     [6]: https://arxiv.org/abs/2002.08860
     [ref 6]: 
