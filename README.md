# Tensora

A small deep-learning framework written from scratch, with a Rust engine and a Python API.

> **Status:** early development. Tensors work. Automatic differentiation comes next. Progress is tracked in [dev.md](dev.md).

## What works today

```python
import tensora as ts

ts.manual_seed(0)
x = ts.randn((4, 3))
weights = ts.randn((3, 2))

y = x @ weights + 1
print(y.shape)              # (4, 2)
print(y.mean(axis=0))       # one mean per column
print(y[::2].T.strides)     # (1, 4): a view, nothing is copied
```

- N-dimensional tensors with views, slicing and broadcasting
- Element-wise maths, reductions, batched matrix products and a linear solver
- Seeded random numbers, so every run can be repeated
- Strict rules: dtypes never change silently, integer overflow is an error, and messages name the shapes involved

Results are tested against NumPy on random shapes and values.

## What comes next

- Reverse-mode automatic differentiation, checked against finite differences
- Layers, losses, optimizers and a training loop with a familiar API
- Saving and resuming training with a documented file format
- Everything on your own machine, on the CPU, with no paid services

The maths is implemented here. Tensora does not wrap another deep-learning framework.

## Build from source

You need [Rust](https://rustup.rs) 1.88 or newer and Python 3.11 or newer.

```bash
git clone https://github.com/pizzaparth/tensora
cd tensora
python3 -m venv .venv
source .venv/bin/activate
pip install --group dev
maturin develop
python -c "import tensora; print(tensora.__version__)"
```

## Checks

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
ruff check . && ruff format --check .
mypy
pytest
```

## License

[MIT](LICENSE)
