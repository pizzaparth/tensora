# Tensora: development plan

Requirements live in [Tensora.md](Tensora.md). This file records what gets built, in what order, and how far along it is.

**Status:** M0 to M7 complete, except CI and wheels for Linux and Windows.

## 1. What it is

Tensora is a small deep-learning framework written from scratch: a Rust tensor and autodiff engine with a PyTorch-style Python API on top. Everything runs locally on the user's machine. The website only presents the project.

It has three surfaces:

| Surface | Role | Size |
|---|---|---|
| Python library | The product. Define, train, evaluate, save and load models. | Main effort |
| CLI | Local entry point: `tensora demo`, `tensora inspect` and `tensora gradcheck`. | Three commands |
| Landing page | Shows what the project is and how to install it. Runs no Tensora code. | One static page, high visual ambition |

### What should impress a reviewer

1. The autodiff engine is original, and every differentiable op is checked against finite differences.
2. The compiled Rust core sits behind a clean, typed Python API.
3. After install, one command (`tensora demo`) trains a real network locally and shows the result.
4. Benchmarks are honest, including the cases where NumPy or PyTorch is faster.
5. Tests, typed APIs and short design notes are in place.
6. The landing page is memorable, and its centrepiece is real data from a Tensora training run.

### Out of scope

Distributed training, mixed precision, a JIT compiler, ONNX import, transformers, higher-order gradients, a browser playground, a WebAssembly build, user accounts, and any server.

## 2. Tech stack

| Layer | Choice | Reason |
|---|---|---|
| Core | Rust (stable) | Fast and memory-safe, with simple packaging into Python wheels. |
| CPU parallelism | `rayon`, optional feature | Splits large kernels over threads. The number of threads never changes a result. |
| Python bindings | PyO3 + `maturin` | Standard Rust-to-Python route. PyO3 0.30 supports the local Python 3.15. |
| Python layer | Python 3.11+, NumPy | NumPy is used for data interchange only, never for the maths. |
| CLI | `argparse` and `rich` | Live training progress in the terminal. |
| Landing page | React + TypeScript, built with Vite | One React app, exported as static files. |
| Landing page 3D | Three.js through React Three Fiber, custom GLSL shaders | Renders the loss landscape. MIT licensed. |
| Tests | `cargo test`, `pytest`, `hypothesis` | PyTorch is a test-only reference and never a runtime dependency. |
| Lint and types | `clippy`, `rustfmt`, `ruff`, `mypy`, `tsc` | Run locally before every push. |
| Hosting | GitHub Pages | Free for public repositories. |
| CI | GitHub Actions, added in M7 | Left out for now to keep development fast. |
| GPU (stretch) | `wgpu` | One compute backend for Metal, Vulkan and DirectX 12. |

The kernels are written by hand. The one exception is the error function for GELU, which comes from the `libm` crate. A BLAS or `matrixmultiply` may appear in benchmarks as a comparison, but not in the engine.

**Package name:** `tensora` is already taken on PyPI by an unrelated tensor library. The distribution name is `tensora-dl`, which was free when checked. The import name stays `tensora`.

## 3. Architecture

```text
   CLI (demo, inspect, gradcheck)
                 |
   Python API (nn, optim, data, train)
                 |
         tensora-py (PyO3)
                 |
           tensora-core
   autograd -> ops -> Backend trait -> kernels
                 |
   tensor (shape, strides, dtype, device)
                 |
              storage
```

```text
tensora/
  crates/
    tensora-core/    storage, tensor, ops, autograd, backend
    tensora-py/      PyO3 bindings
  python/tensora/    autograd, nn, optim, data, train, metrics, serialize, cli, demos
  tests/             Python tests: gradcheck, reference, learning, round trip
  examples/          xor.py, spiral.py, mnist_cnn.py
  scripts/           export_landscape.py, which produces the landing page data
  benchmarks/        kept separate from correctness tests
  web/               landing page (React)
  docs/              tutorial, design notes, file format spec
```

Dependencies point downward only. The core knows nothing about Python or `nn`. The landing page only reads exported data files.

### Key decisions

- **Tensor:** reference-counted storage plus shape, strides and offset. Reshape, transpose and slicing return views where the layout allows it, and copy otherwise.
- **Dtypes:** `f32` (default), `f64` (used for gradient checks), `i64` (indices) and `bool` (masks). Mixing dtypes is an error; there is no silent promotion. Python numbers take the dtype of the tensor they meet.
- **Numerics:** int64 overflow is an error. Float operations follow IEEE 754, so `log(-1)` is NaN. Sums of `f32` accumulate in `f64`.
- **NumPy interchange:** always copies. Sharing memory would let outside code change values that autodiff relies on.
- **Autodiff:** dynamic reverse mode. Each result keeps its parents and a backward function. Node ids grow over time, so sorting by id gives the reverse topological order. The graph is a separate layer (`Var`) above plain tensors, and kernels never see it.
- **Graph lifetime:** the graph is freed after `backward()` unless `retain_graph=True`. A second call on a freed graph raises a clear error.
- **Mutation:** storage never changes after creation. `assign` gives a leaf a new value, and only under `no_grad()` if it requires a gradient. Older graphs keep the values they were built with, so stale gradients cannot happen.
- **Broadcasting:** the backward pass sums over broadcast dimensions through one shared `unbroadcast` helper.
- **Layers and optimizers in Python:** they are readable there and need no extra Rust. Losses with stability concerns, such as cross-entropy from logits, use a fused `log_softmax`.
- **Backend trait:** kernels sit behind it from the first milestone, so a GPU backend does not change the public API.
- **Errors:** messages name the op and both shapes, for example `matmul: inner dimensions differ: (32, 10) x (12, 4)`.
- **Randomness:** one seeded generator controls initialization, dropout and shuffling. The same seed on the same platform and version gives the same run. Checkpoints store the generator state, so a resumed run is exact.

### File format (`.tnsr`)

Magic bytes, a format version, a JSON header (names, shapes, dtypes, offsets, metadata), then raw little-endian data. It holds model, optimizer and training state. Loading validates every offset and never executes code, unlike pickle. It is written in Python: the work is JSON and copying bytes, so Rust would add a JSON dependency and gain nothing. The full description is in [docs/file-format.md](docs/file-format.md).

## 4. Running it locally, and the landing page

### Local use

```bash
pip install tensora-dl
tensora demo spiral
```

| Command | What it does |
|---|---|
| `tensora demo spiral` | Trains a small MLP with live loss and accuracy, and draws the decision boundary in the terminal. `--save` keeps the model |
| `tensora demo mnist` | Downloads MNIST once, trains the CNN, and prints test accuracy with sample predictions |
| `tensora inspect model.tnsr` | Lists the layers, shapes, dtypes and metadata in a saved file |
| `tensora gradcheck` | Runs the gradient checks on every differentiable op |

After the one-time install and the MNIST download, everything works offline.

### Landing page

**Concept: scrolling is gradient descent.** The whole page is one 3D loss landscape, measured from a real Tensora training run. The visitor starts on a high ridge. Scrolling moves the camera down the path the optimizer actually took, and the page ends at the minimum with the install command.

```text
 high loss   /\      Hero: name, one-line pitch, full-screen terrain
            /  \_    Code: a complete model in about ten lines
           /     \   Autodiff: graph runs forward, then gradients flow back
                  \_ Proof: gradient checks and benchmark results
 low loss           \__.__  Install command, GitHub, docs
```

**What makes it work**

- **One continuous shot.** There are no separate section backgrounds. Text is anchored beside the path as the camera passes.
- **The page colour is the loss.** Terrain and background share one scale, from pale ice at high loss to deep ultramarine at the minimum. Contour lines are drawn in the shader.
- **A live loss readout.** It shows the recorded loss at the current point on the path, so scroll progress has a real meaning.
- **The title stands behind the ridge.** The name fills the width of the page, the landscape hides its lower part, and it sets behind the hills as the visitor scrolls.
- **Type that responds to slope.** Headlines get heavier on steep ground and lighter on flat ground.
- **The path is made of steps.** Each bead ahead of the ball is a recorded optimizer step. Behind it, the path is a ribbon of light.
- **The backward pass.** In the autodiff section the camera stops, the graph lights up from inputs to loss, then gradients travel back along the same edges.
- **One thing to touch.** Clicking the terrain drops a ball that rolls downhill on the precomputed surface. This is a visual detail, not a playground.

**Visual system**

| Token | Value | Use |
|---|---|---|
| Ice | `#E9EEF7` | Highest loss, opening background |
| Lilac | `#B7A6F2` | Upper slopes |
| Magenta | `#E0368C` | Steep middle |
| Ultramarine | `#1B1FA8` | Minimum, closing background |
| Ink | `#12104A` | Text on light ground |
| Gold | `#FFC53D` | Optimizer path, ball and Tensora's own numbers |

Type: Imbue for headlines, because its hairlines echo the contour lines. Instrument Sans for text, Newsreader italic for mathematics, and Geist Mono for code only. Text is left-aligned throughout. Dark panels are used only for what belongs in a terminal or an editor.

The page names its author in the header and again in the closing credit: a hobby project by Parth Pancholi.

**Real data.** `scripts/export_landscape.py` takes the recorded weights from the spiral run, finds the two main directions of the training path, and evaluates the loss on a grid around it. The page notes that this is a 2D slice of a higher-dimensional surface. The grid reaches 2.8 times further than the part around the path, so the surface fades into the distance before its edge comes into view. Colours follow the inner part only.

**Quality floor**

- All text is prerendered HTML, readable before or without WebGL.
- 3D code loads after the text. Phones get a lower-resolution terrain.
- Reduced motion, or no WebGL, gives a still render of the landscape and normal scrolling.
- The mouse wheel glides slowly (Lenis). Keyboard, touch and the scroll bar keep their normal behaviour, and reduced motion turns the glide off. Text contrast holds at every depth.

## 5. Testing

| Kind | Proves |
|---|---|
| Unit | Op results, views, broadcasting edge cases, error messages |
| Gradient check | Analytic gradients match central differences in `f64` |
| Property-based | Random shapes agree with NumPy |
| Reference | Selected layers, losses and optimizers agree with PyTorch |
| Learning | XOR and spirals reach a fixed accuracy threshold |
| Round trip | Resuming from a checkpoint matches an uninterrupted run |
| Determinism | Two runs with one seed match exactly |

All checks run locally before a push until CI is added in M7. Benchmarks are run by hand on a named machine and never count as tests.

## 6. Milestones and progress

Mark an item done only when its tests pass. A milestone is done when its exit check passes.

| Milestone | State |
|---|---|
| M0 Setup | Done |
| M1 Tensor core | Done |
| M2 Autodiff | Done |
| M3 Python API and layers | Done |
| M4 Training and persistence | Done |
| M5 Convolution and MNIST | Done |
| M6 Local demos and landing page | Not started |
| M7 Performance and release | Not started |
| M8 GPU (stretch) | Not started |

### M0: Setup
- [x] Install the Rust toolchain and `maturin`
- [x] Cargo workspace and Python package skeletons
- [x] Lint, type and test commands that run locally
- [x] MIT license and first README

**Exit check:** `import tensora` works and all local checks pass.

### M1: Tensor core
- [x] Storage, shape, strides, dtype and device
- [x] Creation, seeded random fills, indexing and slicing
- [x] Reshape, transpose, broadcasting
- [x] Element-wise arithmetic and comparisons
- [x] Sum, mean, min, max
- [x] Matrix and batched matrix multiplication
- [x] Basic linear algebra: dot, norm, trace, solve
- [x] Backend trait with a CPU implementation

**Exit check:** property tests agree with NumPy.

### M2: Autodiff
- [x] Graph recording and topological traversal
- [x] Gradient accumulation on shared nodes
- [x] Backward rules for every differentiable M1 op
- [x] `no_grad`, `zero_grad`, `retain_graph`, explicit seed gradients for non-scalar outputs
- [x] `gradcheck` utility
- [x] Graph export to DOT and JSON

**Exit check:** every differentiable op passes `gradcheck`, including broadcasting and shared subgraphs.

### M3: Python API and layers
- [x] NumPy interchange and type stubs (done early, for the M1 tests)
- [x] `Module`, `Parameter`, `Sequential`
- [x] Linear, Dropout, Embedding, LayerNorm
- [x] ReLU, GELU, sigmoid, tanh, softmax
- [x] Xavier and He initialization
- [x] MSE, MAE, binary cross-entropy, cross-entropy, NLL
- [x] SGD with momentum and weight decay, Adam, AdamW
- [x] Learning-rate schedulers and gradient clipping

**Exit check:** an MLP learns XOR and spirals, and optimizer steps agree with PyTorch.

### M4: Training and persistence
- [x] `Dataset`, `DataLoader`, deterministic shuffling
- [x] `Trainer` with epoch and step limits, validation, early stopping
- [x] Accuracy, precision, recall, F1, MAE, RMSE, R²
- [x] `.tnsr` save and load with a written spec
- [x] Checkpoints covering model, optimizer, scheduler and RNG state
- [x] JSON Lines training logs
- [x] `tensora inspect` and `tensora gradcheck`

**Exit check:** a resumed run matches an uninterrupted one. This completes the Definition of Done in Tensora.md, apart from documentation.

### M5: Convolution and MNIST
- [x] Conv2d, MaxPool2d, AvgPool2d
- [x] BatchNorm with separate training and evaluation behaviour
- [x] MNIST CNN example

**Exit check:** the CNN reaches at least 98% MNIST test accuracy on CPU.

### M6: Local demos and landing page
- [x] `tensora demo spiral`
- [x] `tensora demo mnist`
- [x] Terminal recording of the demo
- [x] Export the real loss landscape and optimizer path
- [x] Terrain shader with contours and loss colour scale
- [x] Scroll-driven camera, loss readout and responsive headlines
- [x] Forward and backward graph sequence
- [x] Code, proof and install sections with final copy
- [x] Ball interaction
- [x] Reduced-motion, no-WebGL, keyboard and mobile pass
- [x] Deploy to GitHub Pages

**Exit check:** both demos run from a clean install, the page holds 60 fps on a recent laptop, and Lighthouse scores at least 90 for accessibility, best practices and SEO, and at least 80 for performance.

### M7: Performance and release
- [x] Benchmark suite against NumPy and PyTorch CPU
- [x] Cache-blocked, parallel matmul
- [x] Parallel element-wise and window kernels
- [x] Buffer reuse: tried a caching allocator (`mimalloc`), measured no gain, removed it
- [x] Tutorial, API reference and design notes
- [x] README with demo recording, benchmark table and architecture diagram
- [ ] CI for lint, types and tests
- [x] Wheel for macOS on Apple silicon, tested in a clean environment
- [ ] Wheels for Linux and Windows (built by CI)
- [x] v0.1.0 tag

**Exit check:** a fresh machine can install the wheel and run the quickstart from the README.

### M8: Stretch
- [ ] `wgpu` backend for element-wise ops and matmul
- [ ] RNN or GRU layer
- [ ] Forward-mode autodiff

M8 is optional. The project counts as complete after M7.

## 7. Risks

| Risk | Response |
|---|---|
| Scope creep | M0 to M4 alone form a complete project. Cut M8 first, then the MNIST demo command. |
| Subtle gradient bugs | No op merges without a gradient check. |
| Slow convolution | Implement as `im2col` plus matmul, so matmul gains carry over. |
| Landing page takes over the project | It starts after M4, when real training data exists. The ball interaction is cut first. |
| Heavy 3D page | Lazy loading, a small terrain grid, and a still image as fallback. |
| Python version support | Build against the stable ABI, and test the oldest and newest supported versions once CI exists. |

## 8. Working rules

- Keep commits small and use Conventional Commit messages (`feat:`, `fix:`, `test:`, `docs:`).
- Update the checkboxes and status table in the same commit as the work.
- Record any change to a key decision in section 3, with the reason.
- Publish only benchmark numbers that were measured, along with the machine used.
