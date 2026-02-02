# Transformer Neural Operator for Diffusion Dynamics

This project investigates whether a transformer-based neural operator can learn the **2D diffusion dynamics** directly from arbitrary initial conditions and predict the **full spatio-temporal evolution in a single forward pass**, without iterative time stepping or supervision from reference solutions.

The work is based on the **PINTO (Physics-Informed Transformer Neural Operator)** architecture and was developed as part of a deep learning course project.

---

## Project Overview

The goal of this project is to learn a solution operator for the two-dimensional diffusion equation

$$
\frac{\partial u}{\partial t} = D \left(
\frac{\partial^2 u}{\partial x^2} +
\frac{\partial^2 u}{\partial y^2}
\right)
$$

that maps:
- an **initial condition** \(u(x, y, 0)\) represented as an image, and  
- arbitrary **space–time query points** \((x, y, t)\)

directly to the solution \(u(x, y, t)\).

Unlike classical numerical solvers or time-stepper neural models, the network:
- predicts the entire temporal evolution **in one model call**,
- generalizes to **unseen initial conditions**, and
- is trained **purely via physics-informed loss terms**, without access to ground-truth solutions.

---

## Model Architecture

The model follows a **transformer cross-attention** design inspired by the PINTO framework:

- **Queries**: space–time coordinates \((x, y, t)\)  
- **Keys**: spatial coordinates of the initial condition \((x, y, 0)\)  
- **Values**: initial condition intensities \(u(x, y, 0)\)

Each query attends to the initial condition through multi-head cross-attention, allowing the model to learn how the initial state influences the solution at any time and location. The output is a direct prediction of \(u(x, y, t)\).

This design avoids iterative time stepping and enables batched evaluation at arbitrary times.

---

## Training Objective

The network is trained using a **physics-informed loss**, consisting of:

- **PDE residual loss** enforcing the diffusion equation  
- **Initial condition loss** enforcing reconstruction at \(t = 0\)  
- **Boundary condition loss** (Dirichlet or Neumann)  
- *(optional)* **mass conservation loss** for Neumann boundary conditions  

All derivatives are computed via automatic differentiation.

---

## Dataset

- Synthetic 2D diffusion initial conditions represented as images  
- Dataset is generated programmatically during training  
- Split into training, validation, and test sets  
- No reference solution is used during training  

---

## How to Run

### Requirements
```bash
Python 3.x
TensorFlow
NumPy
SciPy
Matplotlib
```

## Training the Model

To generate the dataset, initialize the model, and train the neural operator, run:

```bash
python train_diffusion.py
```

The training script performs the following steps:

- Generates a synthetic dataset of 2D diffusion initial conditions
- Initializes a PINTO-style transformer neural operator
- Defines the diffusion PDE and physics-informed loss terms
- Trains the model using only physics-based supervision
- Applies early stopping based on validation loss
- Saves checkpoints and the final trained model

The main training routine constructs the diffusion PDE object, optimizer, and trainer, then iteratively minimizes a weighted combination of:

- PDE residual loss
- Initial condition reconstruction loss
- Boundary condition loss (Dirichlet or Neumann)
- Optional mass conservation loss for Neumann boundaries

All spatial and temporal derivatives are computed using automatic differentiation.

## Evaluate the Model
To evaluate a trained model, run:

```bash
python evaluate_results.py
```

The evaluation script performs the following:

- Simulates 2D diffusion numerically using a finite-difference solver
- Runs the trained PINTO model on identical spatio-temporal query points
- Compares neural predictions with the numerical reference solution
- Visualizes predicted fields, numerical solutions, and absolute error maps
- Reports mean squared error (MSE) for each timestep

This evaluation allows direct comparison between learned and physics-based diffusion dynamics.


## Results Summary

The trained model:

- Generalizes to unseen initial conditions
- Produces diffusion-like spatial patterns
- Predicts the full spatio-temporal solution in a single forward pass

However, the learned dynamics exhibit **temporal miscalibration**, with predictions aligning to much later numerical diffusion states, leading to premature homogen


## References

- Legaard et al., *Constructing neural network based models for simulating dynamical systems*, ACM Computing Surveys, 2023
- Boya & Subramani, *PINTO: Physics-informed transformer neural operator*, Computer Physics Communications, 2025
- Wang et al., *Respecting causality for training PINNs*, CMAME, 2024




