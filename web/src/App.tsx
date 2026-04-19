import { Component, lazy, type ReactNode, Suspense, useEffect, useRef, useState } from "react";
import benchmarks from "../../benchmarks/results.json";
import recording from "../../docs/demo.webp";
import recordingStill from "../../docs/demo-still.webp";
import quickstart from "../../examples/quickstart.py?raw";
import { Code } from "./Code";
import facts from "./facts.json";
import { Graph } from "./Graph";
import { DUSK, journey, readShare, skyAt } from "./journey";
import { type Landscape, loadLandscape, pointAt, steepness } from "./landscape";

const Scene = lazy(() => import("./Scene"));

const REPOSITORY = "https://github.com/pizzaparth/tensora";
const INSTALL = "pip install git+https://github.com/pizzaparth/tensora";
const percent = (value: number) => `${(value * 100).toFixed(1)}%`;

/** Without WebGL, the page keeps its text and a still picture. */
class Fallback extends Component<{ children: ReactNode; onError: () => void }> {
  state = { failed: false };
  static getDerivedStateFromError = () => ({ failed: true });
  componentDidCatch() {
    this.props.onError();
  }
  render() {
    return this.state.failed ? null : this.props.children;
  }
}

function canAnimate(): boolean {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return false;
  return document.createElement("canvas").getContext("webgl2") !== null;
}

/** Follows the scroll position and turns it into colours, type and numbers. */
function useDescent(main: React.RefObject<HTMLElement | null>, land: Landscape | undefined) {
  const loss = useRef<HTMLSpanElement>(null);
  const step = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    const root = document.documentElement;
    const sections = [...main.current!.querySelectorAll<HTMLElement>("[data-share]")];
    const passes = main.current!.querySelector<HTMLElement>(".passes")!;
    const steep = land && steepness(land);
    let frame = 0;

    const update = () => {
      frame = 0;
      const share = readShare(sections);
      journey.share = share;
      journey.wake();
      root.style.setProperty("--sky", skyAt(share).map(Math.round).join(" "));
      root.dataset.light = share < DUSK ? "day" : "night";

      // The graph runs while its section is held in place.
      const { top, height } = passes.getBoundingClientRect();
      const held = -top / (height - window.innerHeight);
      const part = (from: number, to: number) =>
        String(Math.min(1, Math.max(0, (held - from) / (to - from))));
      passes.style.setProperty("--forward", part(0.02, 0.42));
      passes.style.setProperty("--backward", part(0.52, 0.94));
      passes.dataset.pass = held < 0.47 ? "forward" : "backward";

      if (land && steep) {
        root.style.setProperty("--stretch", `${Math.round(70 + 80 * steep(share))}%`);
        const point = pointAt(land.path, share);
        loss.current!.textContent = point.loss.toFixed(4);
        step.current!.textContent = String(Math.round(point.step));
      }
    };
    const request = () => {
      frame ||= requestAnimationFrame(update);
    };
    update();
    window.addEventListener("scroll", request, { passive: true });
    window.addEventListener("resize", request);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("scroll", request);
      window.removeEventListener("resize", request);
    };
  }, [main, land]);

  return { loss, step };
}

function Install() {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    await navigator.clipboard.writeText(INSTALL);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };
  return (
    <div className="install">
      <Code source={INSTALL} label="Install command" />
      <button type="button" className="button" onClick={copy}>
        <span aria-live="polite">{copied ? "Copied" : "Copy command"}</span>
      </button>
    </div>
  );
}

function Benchmarks() {
  const rows = Object.entries(benchmarks.ms) as [string, Record<string, number>][];
  const cell = (value?: number) =>
    value === undefined ? <span aria-label="not measured">–</span> : value.toFixed(value < 1 ? 3 : 2);
  return (
    <table>
      <caption>
        Median time in milliseconds on an {benchmarks.machine.split(",")[0]} CPU. Lower is better.
      </caption>
      <thead>
        <tr>
          <th scope="col">Task</th>
          <th scope="col">Tensora</th>
          <th scope="col">NumPy</th>
          <th scope="col">PyTorch</th>
        </tr>
      </thead>
      <tbody>
        {rows.map(([task, ms]) => (
          <tr key={task}>
            <th scope="row">{task.replaceAll(" x ", " × ").replace("a * b", "a × b")}</th>
            <td>{cell(ms.tensora)}</td>
            <td>{cell(ms.numpy)}</td>
            <td>{cell(ms.torch)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function App() {
  const main = useRef<HTMLElement>(null);
  const [mode, setMode] = useState<"text" | "scene" | "still">("text");
  const [land, setLand] = useState<Landscape>();
  const { loss, step } = useDescent(main, land);

  useEffect(() => {
    setMode(canAnimate() ? "scene" : "still");
    loadLandscape().then(setLand, (error) => console.error(error));
  }, []);

  const dropBall = () => {
    if (!land) return;
    const { x, z } = pointAt(land.path, journey.share);
    const angle = Math.random() * 2 * Math.PI;
    journey.drop(x + 1.8 * Math.cos(angle), z + 1.8 * Math.sin(angle));
  };

  return (
    <>
      <div className="stage" aria-hidden="true">
        {mode === "scene" && (
          <Fallback onError={() => setMode("still")}>
            <Suspense>
              <Scene />
            </Suspense>
          </Fallback>
        )}
        {mode === "still" && <img src="./still.webp" alt="" />}
      </div>
      <div className="veil" aria-hidden="true" />

      <main ref={main}>
        <section className="hero" data-share="0">
          <div className="text">
            <h1>Tensora</h1>
            <p className="lead">
              A deep-learning framework written from scratch, with a Rust engine and a Python API.
            </p>
            <p>
              The landscape is real. It is the loss of a small network trained with Tensora, and the
              yellow line is the path its optimizer took. Scroll to follow it down.
            </p>
            <p className="actions">
              <a className="button button-main" href={REPOSITORY}>
                View the source
              </a>
              {mode === "scene" && (
                <button type="button" className="button" onClick={dropBall}>
                  Drop a ball
                </button>
              )}
            </p>
          </div>
        </section>

        <section id="code" data-share="0.2">
          <div className="text">
            <h2>
              Small enough <br />
              to read
            </h2>
            <p>
              Layers, optimizers and data loading follow the PyTorch style. This is a complete
              program. It separates three spiral arms and prints:
            </p>
            <p className="output">loss 0.036, accuracy 99.7%</p>
            <Code source={quickstart.trim()} label="Quickstart program" />
          </div>
        </section>

        <section id="autodiff" className="passes" data-share="0.5" data-pass="forward">
          <div className="hold">
            <div className="text">
              <h2>
                Down, then <br />
                back up
              </h2>
              <div className="stages">
                <p className="stage-forward">
                  <strong>Forward.</strong> Every operation computes a value and remembers its
                  inputs. Here, one neuron makes a prediction and gets a loss.
                </p>
                <p className="stage-backward">
                  <strong>Backward.</strong> The engine walks the same graph from the loss to the
                  inputs. Each step applies the chain rule and passes a gradient on.
                </p>
              </div>
              <p className="note">Tensora computed all the numbers in this graph.</p>
            </div>
            <Graph />
          </div>
        </section>

        <section id="proof" data-share="0.78">
          <div className="text">
            <h2>
              Checked, <br />
              then timed
            </h2>
            <p>
              All {facts.gradchecks} gradient checks agree with finite differences. The test suite
              also compares operations with NumPy, and layers and optimizers with PyTorch.
            </p>
            <p>
              PyTorch is still faster. It has years of tuned kernels, and Tensora has one matrix
              kernel in about 200 lines of safe Rust.
            </p>
            <Benchmarks />
          </div>
        </section>

        <section id="install" data-share="1">
          <div className="text">
            <h2>
              Now run it <br />
              yourself
            </h2>
            <p>
              After {facts.steps} steps the loss fell from {facts.firstLoss.toFixed(2)} to{" "}
              {facts.lastLoss.toFixed(3)}, and the network classified {percent(facts.accuracy)} of its
              training points correctly. The build needs Rust 1.88 and Python 3.11, or
              newer.
            </p>
            <Install />
            <p>
              Then train a network in your terminal with <code>tensora demo spiral</code>.
            </p>
            <picture>
              <source srcSet={recordingStill} media="(prefers-reduced-motion: reduce)" />
              <img
                className="recording"
                src={recording}
                width={594}
                height={612}
                loading="lazy"
                alt="Terminal recording: the network's three colored regions bend until each one covers one spiral arm."
              />
            </picture>
            <p className="actions">
              <a className="button button-main" href={REPOSITORY}>
                View the source
              </a>
            </p>
            <p className="note">
              About the landscape: the network has {facts.parameters.toLocaleString("en")} parameters,
              so this is a flat slice through a much larger space. The slice contains{" "}
              {percent(facts.explained)} of the optimizer's movement. Height is the logarithm of the
              loss.
            </p>
          </div>
        </section>
      </main>

      <p className="readout" aria-hidden="true" hidden={!land}>
        <span className="readout-loss" ref={loss} />
        <span>
          loss at step <span ref={step} /> of {facts.steps}
        </span>
      </p>
    </>
  );
}
