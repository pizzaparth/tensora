# Tensora

[![Check](https://github.com/pizzaparth/tensora/actions/workflows/check.yml/badge.svg)](https://github.com/pizzaparth/tensora/actions/workflows/check.yml)

A small deep-learning framework written from scratch, with a Rust engine and a Python API.

A hobby project by **Parth Pancholi**.

**[See the landing page](https://pizzatensora.vercel.app/)**: one real training run, drawn as a landscape you scroll down.

<img src="https://raw.githubusercontent.com/pizzaparth/tensora/main/docs/demo.webp" width="446" alt="Terminal recording: a network learns to separate three spiral arms, and its three colored regions bend until each one covers one arm.">

`tensora demo spiral` trains this network in your terminal.

- **Built from first principles.** Tensors, automatic differentiation, matrix multiplication and convolution are all implemented here. Tensora does not wrap another deep-learning framework.
- **Checked.** Every differentiable operation is compared with finite differences. Operations are compared with NumPy, and layers and optimizers with PyTorch.
- **Complete.** You can define, train, evaluate, save and resume a model. A small convolutional network reaches 98.6% on MNIST in three epochs, in under a minute on a laptop CPU.
- **Repeatable.** A run that was stopped and resumed gives exactly the same parameters as one that never stopped.

## Install

Download the wheel for your system from the [latest release](https://github.com/pizzaparth/tensora/releases/latest) and install it with `pip install <file>`. There are wheels for Linux, macOS and Windows, for Python 3.11 or newer.

To build from source instead, install [Rust](https://rustup.rs) 1.88 or newer:

```bash
pip install git+https://github.com/pizzaparth/tensora
```

Then start with the demo:

```bash
tensora demo spiral
```

| Command | What it does |
|---|---|
| `tensora demo spiral` | Trains a small network and draws what it learns |
| `tensora demo mnist` | Downloads MNIST once, then trains a network to read digits |
| `tensora gradcheck` | Checks every gradient on your machine |
| `tensora inspect model.tnsr` | Lists what a saved file holds |

## Use

```python
import tensora as ts
from tensora import metrics, nn, optim
from tensora.data import DataLoader, TensorDataset, spirals
from tensora.train import Trainer

ts.manual_seed(0)
train = DataLoader(TensorDataset(*spirals(200)), batch_size=64, shuffle=True)
validation = DataLoader(TensorDataset(*spirals(100)), batch_size=300)

model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))
optimizer = optim.AdamW(model.parameters(), lr=0.01)
trainer = Trainer(model, optimizer, nn.cross_entropy, metrics={"accuracy": metrics.accuracy})
history = trainer.fit(train, validation, epochs=30)
print(f"accuracy {history[-1]['val_accuracy']:.0%}")

ts.save("spiral.tnsr", model.state_dict())
```

The engine is also useful by itself. Gradients flow back through any expression:

```python
import tensora as ts

w = ts.tensor([2.0, -1.0], requires_grad=True)
loss = ((w * ts.tensor([1.0, 3.0])).sum() - 4) ** 2
loss.backward()
print(w.grad)  # tensor([-10., -30.], dtype=float32)
```

The [tutorial](https://github.com/pizzaparth/tensora/blob/main/docs/tutorial.md) goes from single tensors to a trained image classifier. The [examples](https://github.com/pizzaparth/tensora/tree/main/examples) are complete programs, and the [API reference](https://github.com/pizzaparth/tensora/blob/main/docs/api.md) lists everything.

## How it works

```mermaid
flowchart LR
    api["Python<br>layers, optimizers, training"] --> autograd["Autodiff<br>records operations,<br>runs them backward"]
    autograd --> ops["Tensor operations<br>checks, broadcasting, views"]
    ops --> cpu["CPU kernels<br>blocked matrix product,<br>threads"]
```

Everything right of the first box is Rust, with no `unsafe` code. The [design notes](https://github.com/pizzaparth/tensora/blob/main/docs/design.md) explain the decisions: why tensors never change, how `backward` finds its order, and what made matrix multiplication ten times faster. Models are stored in a [documented file format](https://github.com/pizzaparth/tensora/blob/main/docs/file-format.md) that cannot run code when loaded.

## Benchmarks

Median time in milliseconds on an Apple M5, 10 cores (macOS), with NumPy 2.5.5 and PyTorch 2.16.0. Lower is better.

| Task | Tensora | NumPy | PyTorch |
|---|---:|---:|---:|
| a × b + a, 1000 × 1000 | 0.170 | 0.190 | 0.088 |
| sum over rows, 1000 × 1000 | 0.094 | 0.060 | 0.029 |
| matmul, 64 × 64 | 0.007 | 0.002 | 0.002 |
| matmul, 512 × 512 | 0.706 | 0.176 | 0.176 |
| training step, MLP | 1.183 | – | 0.296 |
| training step, CNN | 5.586 | – | 1.207 |

PyTorch is four to five times faster at training these networks. It uses years of tuned kernels, and Tensora aims to be readable first. Run `python benchmarks/run.py` to measure your own machine.

## Develop

```bash
git clone https://github.com/pizzaparth/tensora
cd tensora
python3 -m venv .venv
source .venv/bin/activate
pip install --group dev
maturin develop --release
```

These checks have to pass before a commit. GitHub Actions repeats them on Linux, macOS and Windows:

```bash
cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test
ruff format --check . && ruff check . && mypy && pytest
```

Tests that compare with PyTorch are skipped unless it is installed (`pip install --group reference`). The tests also run every example in this file and in the tutorial. [dev.md](https://github.com/pizzaparth/tensora/blob/main/dev.md) holds the plan and its progress.

The landing page is in [web](https://github.com/pizzaparth/tensora/tree/main/web). To put it on Vercel, import the repository, keep `./` as the root directory and choose **Other** as the application preset. [vercel.json](https://github.com/pizzaparth/tensora/blob/main/vercel.json) has the rest. `npm run deploy` in `web` publishes it on GitHub Pages.

## License

[MIT](https://github.com/pizzaparth/tensora/blob/main/LICENSE)
