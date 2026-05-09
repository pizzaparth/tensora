# Tutorial

This tutorial goes from single tensors to a trained and saved network. Every example runs as shown, and the test suite runs them too. Start each one with the same import:

```python
import tensora as ts
```

## 1. Tensors

A tensor is an array of numbers with a shape and a dtype.

```python
import tensora as ts

x = ts.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
assert x.shape == (2, 3)
assert x.dtype == "float32"
assert x[1].tolist() == [4.0, 5.0, 6.0]
assert x.sum(axis=0).tolist() == [5.0, 7.0, 9.0]
```

Shapes that differ are stretched to match where one side has size 1, as in NumPy. This is called broadcasting.

```python
import tensora as ts

x = ts.ones((2, 3))
row = ts.tensor([10.0, 20.0, 30.0])
assert (x + row).tolist() == [[11.0, 21.0, 31.0], [11.0, 21.0, 31.0]]
```

Dtypes never change without being asked. Adding whole numbers to real ones is an error that says how to fix it:

```python
import tensora as ts

counts = ts.arange(3)
try:
    counts + ts.ones((3,))
except TypeError as error:
    print(error)
assert (counts.to("float32") + ts.ones((3,))).tolist() == [1.0, 2.0, 3.0]
```

## 2. Gradients

Training needs one thing: how the loss changes when a parameter changes. Mark a tensor with `requires_grad`, compute something from it, and call `backward`.

```python
import tensora as ts

w = ts.tensor(3.0, requires_grad=True)
loss = (w * 2 - 10) ** 2
loss.backward()
assert w.grad is not None
assert w.grad.item() == -16.0  # 2 * (3 * 2 - 10) * 2
```

The gradient is negative, so the loss falls when `w` grows. Moving against the gradient, again and again, is gradient descent:

```python
import tensora as ts

w = ts.tensor(3.0, requires_grad=True)
for _ in range(50):
    loss = (w * 2 - 10) ** 2
    w.grad = None
    loss.backward()
    with ts.no_grad():
        w.assign(w - 0.05 * w.grad)
assert abs(w.item() - 5) < 1e-3
```

You do not have to trust a gradient. `gradcheck` compares it with a numerical estimate:

```python
import tensora as ts
from tensora.autograd import gradcheck

x = ts.randn((3, 4), dtype="float64")
gradcheck(lambda x: (x.tanh() ** 2).mean(), [x])  # raises an error if they differ
```

## 3. A model

A model is a `Module`. It holds parameters and says how to compute its output in `forward`.

```python
import tensora as ts
from tensora import nn


class Classifier(nn.Module):
    def __init__(self, inputs: int, classes: int) -> None:
        super().__init__()
        self.hidden = nn.Linear(inputs, 32)
        self.output = nn.Linear(32, classes)

    def forward(self, x: ts.Tensor) -> ts.Tensor:
        return self.output(self.hidden(x).relu())


model = Classifier(2, 3)
assert model(ts.randn((8, 2))).shape == (8, 3)
assert model.num_parameters() == 2 * 32 + 32 + 32 * 3 + 3
```

For a plain chain of layers, `nn.Sequential` does the same without a class.

## 4. Training

A training step has four parts: clear the old gradients, compute the loss, run `backward`, and let the optimizer move the parameters. `Trainer` repeats this over batches, and also evaluates, logs and saves checkpoints.

```python
import tensora as ts
from tensora import metrics, nn, optim
from tensora.data import DataLoader, TensorDataset, spirals
from tensora.train import Trainer

ts.manual_seed(0)
train = DataLoader(TensorDataset(*spirals(200)), batch_size=64, shuffle=True)
validation = DataLoader(TensorDataset(*spirals(100)), batch_size=300)

model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))
trainer = Trainer(
    model,
    optim.AdamW(model.parameters(), lr=0.01),
    nn.cross_entropy,
    metrics={"accuracy": metrics.accuracy},
)
history = trainer.fit(train, validation, epochs=30)
assert history[-1]["val_accuracy"] > 0.95
```

The validation points were never used for training, so their accuracy shows how the model does on new data.

## 5. Saving

`save` writes named tensors to a file, and `load_state_dict` puts them back into a model of the same shape. The [file format](file-format.md) holds only numbers and JSON, so loading a file never runs code.

```python
import tempfile
from pathlib import Path

import tensora as ts
from tensora import nn

model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 3))
x = ts.randn((4, 2))
with tempfile.TemporaryDirectory() as folder:
    file = Path(folder) / "model.tnsr"
    ts.save(file, model.state_dict())

    copy = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 3))
    copy.load_state_dict(ts.load(file).tensors)
assert copy(x).tolist() == model(x).tolist()
```

`tensora inspect model.tnsr` lists what a file holds.

## 6. Images

Images have the shape (n, channels, height, width). Convolutions find local patterns, and pooling shrinks the image.

```python
import tensora as ts
from tensora import nn

model = nn.Sequential(
    nn.Conv2d(1, 8, 3),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(8 * 13 * 13, 10),
)
assert model(ts.randn((5, 1, 28, 28))).shape == (5, 10)
```

[examples/mnist_cnn.py](../examples/mnist_cnn.py) trains a network like this one on handwritten digits. It reaches more than 98% on the test images in three epochs.

## Where next

- The [API reference](api.md) lists every layer, optimizer and function.
- The [design notes](design.md) explain how the engine works inside.
