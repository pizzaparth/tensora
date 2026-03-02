"""Learn exclusive or, the smallest problem that needs a hidden layer."""

import tensora as ts
from tensora import nn, optim

ts.manual_seed(0)
x, y = ts.data.xor()

model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2))
optimizer = optim.Adam(model.parameters(), lr=0.05)

for step in range(201):
    optimizer.zero_grad()
    loss = nn.cross_entropy(model(x), y)
    loss.backward()
    optimizer.step()
    if step % 50 == 0:
        print(f"step {step:3}  loss {loss.item():.4f}")

with ts.no_grad():
    chance = model(x).softmax(axis=1)[:, 1]
for point, target, value in zip(x, y, chance, strict=True):
    print(f"{point.tolist()}  target {target.item()}  predicted {value.item():.3f}")
