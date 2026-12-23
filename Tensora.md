# Tensora

## 1. Project Overview
Tensora is a deep-learning framework implemented from first principles. It should expose the mechanics of neural networks while providing a modular system for building, training, evaluating, and saving models. It must not merely wrap an existing deep-learning framework.

## 2. Core Objectives
- Implement tensors and automatic differentiation.
- Represent computation through computational graphs.
- Build neural-network layers, losses, optimizers, and training utilities.
- Support CPU execution first and optional GPU acceleration where feasible.
- Provide a coherent API for model definition, training, evaluation, and persistence.
- Prioritize mathematical correctness, transparency, and reproducibility.

## 3. Functional Requirements

### 3.1 Tensor and Numerical Core
- N-dimensional tensor representation with shape, stride, dtype, and device metadata.
- Tensor creation, initialization, slicing, reshaping, broadcasting, and indexing.
- Element-wise arithmetic and comparison operations.
- Matrix and batched matrix multiplication.
- Reductions: sum, mean, min, and max.
- Basic linear algebra operations.
- Explicit handling of numerical precision and invalid operations.
- CPU backend and a clean backend/device abstraction.

### 3.2 Automatic Differentiation
- Reverse-mode automatic differentiation.
- Computational graph construction and traversal.
- Gradient accumulation for shared graph nodes.
- Scalar and tensor-valued objectives.
- Gradient clearing and graph lifecycle management.
- Correct gradients for broadcasting and reductions.
- Optional forward-mode differentiation as an extension.
- Gradient checking against finite differences.

### 3.3 Neural-Network Components
- Module and parameter abstractions.
- Sequential and compositional model definitions.
- Dense/linear, convolution, pooling, normalization, dropout, and embedding layers.
- Recurrent components as an extension.
- ReLU, GELU, sigmoid, tanh, and softmax activations.
- Xavier and He parameter initialization.

### 3.4 Losses and Optimizers
- MSE, MAE, binary cross-entropy, categorical cross-entropy, and negative log-likelihood.
- SGD, momentum, weight decay, Adam, and AdamW.
- Learning-rate schedulers and gradient clipping.
- Optimizer-state serialization.

### 3.5 Training and Evaluation
- Dataset and data-loader abstractions.
- Batching, shuffling, and deterministic sampling.
- Training/evaluation modes and epoch-/step-based loops.
- Classification and regression metrics.
- Validation, early stopping, checkpointing, and model restoration.
- Reproducible random seeds and structured training logs.

### 3.6 GPU and Performance Backend
- Define a backend interface independent of the public tensor API.
- Keep CPU execution fully functional without specialized hardware.
- Investigate GPU execution using freely available local toolchains.
- Treat GPU support as optional, not a prerequisite.
- Benchmark kernels; optimize memory reuse and kernel fusion after correctness is established.

### 3.7 Persistence and Developer Experience
- Save/load model parameters, optimizer state, and training state.
- Define a versioned serialization format.
- Provide clear shape and numerical error messages.
- Supply API documentation, tutorials, runnable examples, and computation-graph inspection where practical.

## 4. Architecture Requirements
Separate the implementation into tensor/storage, numerical kernels, autodiff, neural-network modules, losses/optimizers, data pipeline, training/evaluation, backend abstraction, serialization, and examples/benchmarks. Avoid circular dependencies and keep the public API separate from low-level implementation details.

## 5. Testing and Validation
- Unit-test tensor operations and broadcasting edge cases.
- Gradient-check differentiable operations using finite differences.
- Test shared subgraphs and repeated backward passes.
- Compare selected numerical outputs against trusted references.
- Verify small networks can learn synthetic datasets.
- Test serialization round trips and deterministic examples.
- Benchmark performance separately from correctness.

## 6. Non-Functional Requirements
- Deterministic behavior when seeds and settings are fixed.
- Explicit numerical and shape error handling.
- Modular, readable, maintainable implementation.
- Document memory and performance trade-offs.

## 7. Zero-Cost Constraint
- No paid software, APIs, subscriptions, hosted infrastructure, or cloud GPUs.
- Use open-source libraries and freely available development tools.
- Run the core framework locally on CPU.
- Hardware acceleration is optional and limited to hardware already available.
- No paid datasets or proprietary model services may be required.

## 8. Suggested Milestones
1. Tensor storage, shape operations, and arithmetic.
2. Matrix multiplication and numerical tests.
3. Reverse-mode autodiff.
4. Linear layers, activations, and losses.
5. Optimizers and end-to-end training.
6. Data loaders, metrics, and checkpointing.
7. Convolutional and normalization layers.
8. Backend optimization and optional GPU support.
9. Documentation, examples, and benchmarks.

## 9. Definition of Done
The first complete release can define and train a small neural network locally, calculate gradients correctly, optimize parameters, evaluate results, save and reload model state, and reproduce documented examples without paid services.
