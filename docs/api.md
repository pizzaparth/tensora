# API reference

This file is generated from the docstrings by `scripts/api_reference.py`.
The [tutorial](tutorial.md) is a better place to start.

## tensora

Tensors, creation functions, `save` and `load`.

### arange

`arange(start, stop=None, step=1, dtype=None)`

Evenly spaced values from `start` up to, but not including, `stop`.

With one argument, counts from zero. The dtype is int64 if every argument
is an int, and float32 otherwise.

### concat

`concat(tensors, axis=0)`

Joins tensors along an existing axis.

### eye

`eye(n, dtype='float32')`

### full

`full(shape, value, dtype=None)`

### Generator

`Generator(seed)`

Source of random numbers. The same seed always gives the same sequence.

- `get_state()`: Four integers that describe the exact position in the sequence.
- `normal(shape, mean=0.0, std=1.0, dtype='float32')`: Normally distributed values.
- `permutation(n)`: The numbers 0 to n - 1 in random order.
- `seed(seed)`: Restarts the sequence from a seed.
- `uniform(shape, low=0.0, high=1.0, dtype='float32')`: Uniform values from `low` up to, but not including, `high`.

### load

`load(path)`

Read a .tnsr file. Every size, position and the checksum are verified.

### manual_seed

`manual_seed(seed)`

Restart the default random sequence.

### no_grad

`no_grad()`

Stop recording operations, for evaluation and parameter updates.

Also works as a decorator: `@no_grad()`.

### ones

`ones(shape, dtype='float32')`

Tensor filled with 1, or True for bool.

### rand

`rand(shape, dtype='float32', generator=None)`

Uniform values in [0, 1).

### randn

`randn(shape, dtype='float32', generator=None)`

Normally distributed values with mean 0 and standard deviation 1.

### save

`save(path, tensors, metadata=None)`

Write tensors and JSON metadata to a .tnsr file.

The file is written under another name first and then moved into place, so
an interrupted save never damages an existing file.

### stack

`stack(tensors, axis=0)`

Join tensors of equal shape along a new axis.

### Tensor

`Tensor(data, dtype=None, requires_grad=False)`

An array of numbers with any number of axes.

Operators work element by element and broadcast. Slices and transposes are
views. If `requires_grad` is set, `backward` can collect a gradient here.

- `T`: Transposed matrix, as a view.
- `abs()`: Absolute value of each element.
- `argmax(axis)`: Position of the largest element along an axis.
- `assign(value)`: Replaces the values of a leaf without recording the change.
- `backward(gradient=None, retain_graph=False)`: Adds the gradient of this tensor to every leaf that requires one.
- `broadcast_to(*shape)`: Repeats axes of size 1 to fill a larger shape, as a view.
- `cos()`: Cosine of each element, in radians.
- `detach()`: The same values without their history.
- `device`: Where the values are kept. Always "cpu" for now.
- `diagonal()`: Main diagonal of a matrix, as a view.
- `dot(other)`: Inner product of two vectors.
- `dtype`: Name of the element type, such as "float32".
- `erf()`: Error function.
- `exp()`: e to the power of each element.
- `grad`: Gradient collected by `backward`, or None.
- `index_select(axis, indices)`: Picks positions along an axis. `indices` has dtype int64.
- `is_leaf`: True if the tensor was created directly, not by a recorded operation.
- `item()`: The only value of a tensor with one element, as a Python number.
- `log()`: Natural logarithm of each element.
- `log_softmax(axis)`: Logarithm of the softmax along an axis.
- `matmul(other)`: Matrix product, the same as `self @ other`. Extra axes are batches.
- `max(axis=None, keepdim=False)`: Largest element over an axis, several axes, or everything.
- `mean(axis=None, keepdim=False)`: Mean over an axis, several axes, or everything.
- `min(axis=None, keepdim=False)`: Smallest element over an axis, several axes, or everything.
- `ndim`: Number of axes.
- `norm()`: Square root of the sum of squares.
- `numel`: Number of elements.
- `numpy()`: Copy of the values as a NumPy array.
- `permute(*axes)`: Axes in another order, as a view.
- `relu()`: Each element, or 0 where it is negative.
- `requires_grad`: True if `backward` should collect a gradient for this tensor.
- `reshape(*shape)`: The same elements in another shape. One size may be -1.
- `shape`: Size along each axis.
- `shares_storage(other)`: True if both tensors look at the same memory.
- `sigmoid()`: 1 / (1 + exp(-x)) for each element.
- `sin()`: Sine of each element, in radians.
- `softmax(axis)`: Positive values that sum to 1 along an axis.
- `softplus()`: log(1 + exp(x)), without overflow for large inputs.
- `solve(b)`: Solves `self @ x = b`.
- `sqrt()`: Square root of each element.
- `squeeze(axis)`: Removes an axis of size 1.
- `strides`: Steps between neighbours along each axis, counted in elements.
- `sum(axis=None, keepdim=False)`: Sum over an axis, several axes, or everything.
- `tanh()`: Hyperbolic tangent of each element.
- `to(dtype)`: Converts the elements to another dtype.
- `tolist()`: Copy of the values as nested Python lists.
- `trace()`: Sum of the main diagonal.
- `transpose(a, b)`: Swaps two axes, as a view.
- `unfold(kernel, stride, padding)`: Sliding windows of images shaped (n, channels, height, width), as (n, windows, channels * kernel height * kernel width).
- `unsqueeze(axis)`: Adds an axis of size 1.

### tensor

`tensor(data, dtype=None, requires_grad=False)`

Creates a tensor from numbers, nested lists or a NumPy array.

### where

`where(condition, a, b)`

Takes `a` where the condition is true and `b` elsewhere.

### zeros

`zeros(shape, dtype='float32')`

Tensor filled with 0, or False for bool.

## tensora.nn

Layers and losses.

### AvgPool2d

`AvgPool2d(kernel, stride=None)`

Averages each window.

### BatchNorm

`BatchNorm(channels, momentum=0.1, eps=1e-05)`

Gives each channel mean 0 and variance 1, then rescales.

Training uses the statistics of the batch and updates running averages.
Evaluation uses those averages, so a prediction does not depend on the
other samples. Works on (samples, channels) and on images.

- `extra_repr()`: Settings shown in the printed model.

### binary_cross_entropy

`binary_cross_entropy(probability, target, reduction='mean')`

Cross-entropy for probabilities. Logarithms are cut off near -100.

Prefer `binary_cross_entropy_with_logits`, which is exact.

### binary_cross_entropy_with_logits

`binary_cross_entropy_with_logits(logits, target, reduction='mean')`

Cross-entropy for raw scores, before any sigmoid.

### Buffer

`Buffer(data)`

A tensor that is saved with the model but not trained.

### Conv2d

`Conv2d(inputs, outputs, kernel, stride=1, padding=0, bias=True, generator=None)`

Slides small filters over an image.

Every window becomes a row of a matrix, and one matrix product applies all
filters to all windows. This uses more memory than a direct loop, and gains
from every improvement to the matrix product.

- `extra_repr()`: Settings shown in the printed model.

### cross_entropy

`cross_entropy(logits, target, reduction='mean')`

Cross-entropy for raw scores shaped (samples, classes).

The target holds int64 class indices, or a probability for every class.

### Dropout

`Dropout(p=0.5, generator=None)`

Zeroes elements with probability `p` during training.

The rest are scaled up, so that the expected value stays the same and
evaluation needs no correction.

- `extra_repr()`: Settings shown in the printed model.

### Embedding

`Embedding(count, size, generator=None)`

A table with one trainable vector per index.

- `extra_repr()`: Settings shown in the printed model.

### Flatten

`Flatten()`

Keeps the first axis and joins all others.

### GELU

`GELU()`

`x * P(X <= x)` for a standard normal X.

### LayerNorm

`LayerNorm(size, eps=1e-05)`

Gives each sample mean 0 and variance 1 over the last axis, then rescales.

- `extra_repr()`: Settings shown in the printed model.

### Linear

`Linear(inputs, outputs, bias=True, generator=None)`

`x @ weight.T + bias`, over the last axis.

- `extra_repr()`: Settings shown in the printed model.

### mae_loss

`mae_loss(prediction, target, reduction='mean')`

Absolute error.

### MaxPool2d

`MaxPool2d(kernel, stride=None)`

Keeps the largest value of each window.

### Module

`Module()`

A layer or a model.

Assign parameters and other modules as attributes, and define `forward`.
They are found by looking at the attributes, including lists, tuples and
dicts, so nothing has to be registered.

- `children()`: Modules directly inside this one.
- `extra_repr()`: Settings shown in the printed model.
- `load_state_dict(state)`: Copy values in. Names, shapes and dtypes must match exactly.
- `modules()`: This module and everything inside it.
- `named_parameters()`: Every parameter with its path. One used in two places appears once.
- `state_dict()`: Current values of all parameters and buffers.
- `train(mode=True)`: Switch between training and evaluation behaviour.
- `training`: Returns True when the argument is true, False otherwise. The builtins True and False are the only two instances of the class bool. The class bool is a subclass of the class int, and cannot be subclassed.

### mse_loss

`mse_loss(prediction, target, reduction='mean')`

Squared error.

### nll_loss

`nll_loss(log_probability, target, reduction='mean')`

Negative log-likelihood of int64 class indices, for (samples, classes).

### Parameter

`Parameter(data)`

A tensor that training should change.

### ReLU

`ReLU()`

A layer or a model.

Assign parameters and other modules as attributes, and define `forward`.
They are found by looking at the attributes, including lists, tuples and
dicts, so nothing has to be registered.

### Sequential

`Sequential(*layers)`

Runs modules one after another.

### Sigmoid

`Sigmoid()`

A layer or a model.

Assign parameters and other modules as attributes, and define `forward`.
They are found by looking at the attributes, including lists, tuples and
dicts, so nothing has to be registered.

### Softmax

`Softmax(axis=-1)`

A layer or a model.

Assign parameters and other modules as attributes, and define `forward`.
They are found by looking at the attributes, including lists, tuples and
dicts, so nothing has to be registered.

- `extra_repr()`: Settings shown in the printed model.

### Tanh

`Tanh()`

A layer or a model.

Assign parameters and other modules as attributes, and define `forward`.
They are found by looking at the attributes, including lists, tuples and
dicts, so nothing has to be registered.

## tensora.optim

Optimizers, learning-rate schedules and gradient clipping.

### Adam

`Adam(parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.0)`

Scales each step by running averages of the gradient and its square.

`weight_decay` is an L2 penalty that goes through the averages. AdamW
applies it to the weights directly, which usually works better.

- `decoupled`: Returns True when the argument is true, False otherwise. The builtins True and False are the only two instances of the class bool. The class bool is a subclass of the class int, and cannot be subclassed.
- `slots`: Built-in immutable sequence.
- `update(index, value, grad)`: New value of parameter number `index`.

### AdamW

`AdamW(parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.01)`

Adam with weight decay applied directly to the weights.

- `decoupled`: Returns True when the argument is true, False otherwise. The builtins True and False are the only two instances of the class bool. The class bool is a subclass of the class int, and cannot be subclassed.

### clip_grad_norm

`clip_grad_norm(parameters, limit)`

Scale all gradients together so that their joint norm is at most `limit`.

Returns the norm before clipping. A norm that is not finite is an error,
because scaling by it would destroy every gradient.

### CosineDecay

`CosineDecay(optimizer, total, warmup=0, floor=0.0)`

Optional linear warm-up, then a smooth fall to `floor` times the first lr.

### Optimizer

`Optimizer(parameters, lr)`

Base class. A subclass names its state and defines `update`.

- `slots`: Built-in immutable sequence.
- `state_dict()`: Everything needed to continue: step count, lr and running averages.
- `step()`: Update every parameter that has a gradient.
- `update(index, value, grad)`: New value of parameter number `index`.

### Scheduler

`Scheduler(optimizer)`

Base class. A subclass defines `factor`, which multiplies the first lr.

### SGD

`SGD(parameters, lr, momentum=0.0, weight_decay=0.0)`

Stochastic gradient descent with optional momentum and L2 penalty.

- `slots`: Built-in immutable sequence.
- `update(index, value, grad)`: New value of parameter number `index`.

### StepDecay

`StepDecay(optimizer, every, gamma=0.1)`

Multiplies the learning rate by `gamma` every `every` steps.

## tensora.data

Datasets and batches.

### DataLoader

`DataLoader(dataset, batch_size, shuffle=False, drop_last=False, generator=None)`

Iterates over a dataset in batches.

With `shuffle`, every pass uses a new order drawn from the generator, so a
fixed seed gives the same orders in every run.

### Dataset

`Dataset()`

Base class. Define `__len__` and `__getitem__`.

`batch` may be overridden to fetch many samples at once.

### mnist

`mnist(split, folder=None)`

Images shaped (samples, 1, 28, 28) with standardized pixels, and labels.

The first call downloads about 10 MB and checks it against known hashes.

### spirals

`spirals(per_class, classes=3, noise=0.15, generator=None)`

Interleaved spiral arms in the plane, one per class.

### TensorDataset

`TensorDataset(*tensors)`

Tensors that share their first axis, such as inputs and labels.

### xor

`xor()`

The four points of exclusive or, which no straight line can separate.

## tensora.train

The training loop.

### Trainer

`Trainer(model, optimizer, loss, *, metrics=None, scheduler=None, clip_norm=None, log=None, checkpoint=None, on_step=None, on_epoch=None)`

Trains a model on batches of (input, target).

After each epoch it evaluates the model, writes one line of JSON to `log`
and saves everything needed to continue to `checkpoint`. A run restored
with `resume` gives the same result as one that was never interrupted, as
long as shuffling and dropout use the default generator or the generator
of the training loader.

- `evaluate(loader)`: Loss and metrics over a whole dataset, without training.
- `fit(train, validation=None, *, epochs, max_steps=None, patience=None)`: Train until `epochs` epochs or `max_steps` steps are done in total.
- `resume(path)`: Restore a checkpoint. Call `fit` afterwards to continue the run.
- `train_step(x, y)`: Update the parameters from one batch and return its loss.

## tensora.metrics

Numbers that describe how good a model is.

### accuracy

`accuracy(scores, labels)`

Share of samples whose highest score is the correct class.

### confusion_matrix

`confusion_matrix(scores, labels)`

Counts with one row per true class and one column per predicted class.

### f1

`f1(scores, labels)`

Harmonic mean of precision and recall per class, averaged over classes.

### mae

`mae(prediction, target)`

Mean absolute error.

### precision

`precision(scores, labels)`

How often a predicted class is right, averaged over classes.

### r2

`r2(prediction, target)`

Share of the variance that is explained. 1 is perfect, 0 is a constant guess.

### recall

`recall(scores, labels)`

How much of each true class is found, averaged over classes.

### rmse

`rmse(prediction, target)`

Root of the mean squared error.

## tensora.autograd

Tools around automatic differentiation.

### gradcheck

`gradcheck(function, inputs, *, eps=1e-06, atol=1e-06, rtol=1e-05)`

Compare gradients from `backward` with central finite differences.

Every input must be float64, because float32 is too coarse for this. The
result may have any shape: it is reduced to one number with fixed random
weights, so an error in any element shows up.

Raises GradcheckError and names the first gradient that is wrong.

### GradcheckError

`GradcheckError`

An analytic gradient does not match the numerical one.

### Graph

`Graph(nodes)`

How a tensor was computed. Parents come before their results.

- `to_dot()`: Graphviz source. Leaves are boxes, and trainable ones are filled.

### graph

`graph(result, names=None)`

Describe how `result` was computed. Call it before `backward`.

`names` gives readable labels to tensors, such as `{"weights": w}`.

### is_grad_enabled

`is_grad_enabled()`

True if operations on this thread are being recorded.

### no_grad

`no_grad()`

Stop recording operations, for evaluation and parameter updates.

Also works as a decorator: `@no_grad()`.

### Node

`Node(id, op, name, shape, dtype, requires_grad, parents)`

One tensor in a computation graph.
