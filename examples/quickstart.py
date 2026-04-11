import tensora as ts
from tensora import nn, optim
from tensora.data import spirals

ts.manual_seed(0)
x, y = spirals(200)
model = nn.Sequential(
    nn.Linear(2, 64),
    nn.ReLU(),
    nn.Linear(64, 3),
)
optimizer = optim.AdamW(model.parameters(), lr=0.02)

for _ in range(300):
    optimizer.zero_grad()
    loss = nn.cross_entropy(model(x), y)
    loss.backward()
    optimizer.step()

accuracy = (model(x).argmax(axis=1) == y).to("float32").mean()
print(f"loss {loss.item():.3f}, accuracy {accuracy.item():.1%}")
