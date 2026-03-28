"""Train a small convolutional network on MNIST. Downloads about 10 MB once."""

import argparse

import tensora as ts
from tensora import metrics, nn, optim
from tensora.data import DataLoader, mnist
from tensora.train import Record, Trainer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--save", help="write the trained model to this .tnsr file")
options = parser.parse_args()

ts.manual_seed(0)
model = nn.Sequential(
    nn.Conv2d(1, 8, 3, bias=False),
    nn.BatchNorm(8),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(8, 16, 3, bias=False),
    nn.BatchNorm(16),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(16 * 5 * 5, 10),
)
train = DataLoader(mnist("train"), batch_size=64, shuffle=True, drop_last=True)
test = DataLoader(mnist("test"), batch_size=500)
print(model)
print(f"{model.num_parameters():,} parameters")


def progress(trainer: Trainer, loss: float) -> None:
    if trainer.step % 200 == 0:
        print(f"  step {trainer.step:5}  loss {loss:.4f}", flush=True)


def summary(trainer: Trainer, record: Record) -> None:
    print(f"epoch {trainer.epoch}  test accuracy {record['val_accuracy']:.2%}", flush=True)


optimizer = optim.AdamW(model.parameters(), lr=3e-3)
Trainer(
    model,
    optimizer,
    nn.cross_entropy,
    metrics={"accuracy": metrics.accuracy},
    scheduler=optim.CosineDecay(optimizer, options.epochs * len(train), warmup=100, floor=0.01),
    on_step=progress,
    on_epoch=summary,
).fit(train, test, epochs=options.epochs)

if options.save:
    ts.save(options.save, model.state_dict(), {"task": "mnist", "layout": repr(model)})
