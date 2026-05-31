# Changelog

## 0.1.1

The first packaged release. No Rust compiler is needed: there are wheels for Linux (x86-64 and ARM), macOS (Intel and Apple silicon) and Windows, for Python 3.11 and newer.

- Tensors with views, slicing, broadcasting and strict dtypes
- Reverse-mode autodiff, with every operation checked against finite differences
- Dense, convolution, pooling, normalization, embedding and dropout layers
- SGD, Adam and AdamW, learning-rate schedules and gradient clipping
- A training loop with checkpoints, where a resumed run matches an uninterrupted one exactly
- A documented file format that cannot run code when loaded
- `tensora demo`, `tensora gradcheck` and `tensora inspect`

To install a wheel by hand, download the file for your system below and run `pip install` with its name.

## 0.1.0

Tagged in the repository, without packages.
