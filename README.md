# Tensora

A small deep-learning framework written from scratch, with a Rust engine and a Python API.

> **Status:** early development. The package builds and imports, but it has no tensors yet. Progress is tracked in [dev.md](dev.md).

## What it will do

- N-dimensional tensors with views, broadcasting and strict dtypes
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
