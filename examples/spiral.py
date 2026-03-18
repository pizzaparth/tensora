"""Classify three spiral arms, then save, reload and check the model."""

import tempfile
from pathlib import Path

import tensora as ts
from tensora import metrics, nn, optim
from tensora.data import DataLoader, TensorDataset, spirals
from tensora.train import Trainer

ts.manual_seed(0)
train = DataLoader(TensorDataset(*spirals(200)), batch_size=64, shuffle=True)
validation = DataLoader(TensorDataset(*spirals(100)), batch_size=300)


def build() -> nn.Module:
    return nn.Sequential(
        nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3)
    )


model = build()
optimizer = optim.AdamW(model.parameters(), lr=0.01)
trainer = Trainer(
    model,
    optimizer,
    nn.cross_entropy,
    metrics={"accuracy": metrics.accuracy},
    scheduler=optim.CosineDecay(optimizer, total=40 * len(train)),
)
for record in trainer.fit(train, validation, epochs=40)[::8]:
    print(
        f"epoch {record['epoch']:2}  loss {record['val_loss']:.4f}  "
        f"accuracy {record['val_accuracy']:.1%}"
    )

path = Path(tempfile.gettempdir()) / "spiral.tnsr"
ts.save(path, model.state_dict(), {"task": "spirals"})
copy = build()
copy.load_state_dict(ts.load(path).tensors)
points, labels = next(iter(validation))
print(f"reloaded from {path.name}: accuracy {metrics.accuracy(copy(points), labels):.1%}")
