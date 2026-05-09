# Design notes

These notes explain how Tensora works inside, and why it was built this way.

## Two halves

```mermaid
flowchart TD
    api["Python: layers, losses, optimizers, training, files"]
    bindings["tensora-py: PyO3 bindings"]
    autograd["autograd: Var, backward"]
    ops["ops, linalg, random: checks, broadcasting, views"]
    backend["Backend trait"]
    cpu["CPU kernels, matrix multiplication"]
    api --> bindings --> autograd --> ops --> backend --> cpu
```

Rust does the work that is repeated millions of times. Python holds everything a user might want to read or change, such as an optimizer or the training loop. The engine crate knows nothing about Python, so its tests run without it.

`ops` checks shapes and dtypes and broadcasts the inputs. A backend only receives work that is valid. There is one backend today, and a second one would not need its own checks.

## Tensors do not change

A tensor is a shared block of memory and a layout: shape, strides and offset. Slices, transposes and broadcasts make a new layout over the same memory, so they cost the same for ten elements and for ten million.

Values never change after creation. This removes a whole class of errors. A view cannot change under its owner, and a backward function can keep its inputs without copying them. PyTorch allows changes in place, and needs version counters to notice when a saved value has gone stale.

The price is that optimizers make a new tensor for every update. One operation, `assign`, points a parameter to its new values. Older graphs keep the old values and stay correct.

## Automatic differentiation

Each operation returns a `Var`: the result, its parents, and a function that turns the gradient of the result into gradients of the parents. `backward` visits the nodes from newest to oldest.

Ids grow with every new node, and a parent always exists before its result. Sorting by id is therefore a valid topological order, and no recursive search is needed. Long chains are also released in a loop, because the default recursive drop would overflow the stack.

If a value is used twice, its gradients are added before its own backward function runs. If an input was broadcast, its gradient is summed over the axes that were stretched.

Every operation is listed in one table of test cases. `tensora gradcheck` compares each one with central finite differences in 64-bit precision:

```text
(f(x + ε) - f(x - ε)) / 2ε
```

The same table drives the test suite, so an operation without a check is easy to notice.

## Numbers

- Dtypes do not mix. A silent change from integers to floats, or from 32 to 64 bits, hides mistakes and costs speed.
- Integer overflow is an error, while floats follow IEEE 754.
- Sums of 32-bit floats are accumulated in 64 bits.
- Losses that combine an exponential and a logarithm are computed together, as in `log_softmax` and `softplus`, so large scores do not overflow.

## Convolution is a matrix product

`unfold` copies every window of an image into a row of a matrix. A convolution is then one matrix product with the filters. Its gradient needs `fold`, which adds the rows back to the pixels they came from. Pooling takes the maximum or mean of each row. This uses more memory than a direct convolution, and it means that one fast kernel serves both dense and convolutional layers.

## Matrix multiplication

The kernel in `gemm.rs` follows the design of GotoBLAS. It cuts the matrices into blocks that fit the caches and copies them into narrow panels. A small function then multiplies two panels while the result stays in registers. That function is plain Rust with fixed sizes, which the compiler turns into vector instructions. There is no unsafe code.

Large products are split over threads by rows of the result. Every element is summed in the same order whatever the number of threads, so results do not depend on the machine's core count.

This made a 512 × 512 product about ten times faster than the simple loop. NumPy and PyTorch are still about four times faster on an Apple M5, where they call Apple's Accelerate library. `benchmarks/run.py` measures the current numbers.

A caching allocator was also tried. It gave no measurable gain, so it was removed.

## Runs can be repeated

All random numbers come from one generator (xoshiro256++) with an explicit state. A checkpoint stores this state next to the parameters, the optimizer and the schedule. A run that was stopped and resumed gives exactly the same parameters as one that was never interrupted, and a test checks this.

## Limits

- Only the CPU is supported.
- There are no second derivatives: a backward pass is not itself recorded.
- Nothing is fused or compiled. Each operation runs when it is called.
