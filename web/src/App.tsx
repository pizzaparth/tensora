import Lenis from "lenis";
import {
  Component,
  type CSSProperties,
  lazy,
  type ReactNode,
  Suspense,
  useEffect,
  useRef,
  useState,
} from "react";
import recordingStill from "../../docs/demo-still.webp";
import recording from "../../docs/demo.webp";
import quickstart from "../../examples/quickstart.py?raw";
import { Code } from "./Code";
import facts from "./facts.json";
import { Graph } from "./Graph";
import { DUSK, journey, readShare, skyAt } from "./journey";
import { type Landscape, loadLandscape, pointAt, steepness } from "./landscape";
import { Timings } from "./Timings";

const Scene = lazy(() => import("./Scene"));

const REPOSITORY = "https://github.com/pizzaparth/tensora";
const INSTALL = "pip install git+https://github.com/pizzaparth/tensora";
const percent = (value: number) => `${(value * 100).toFixed(1)}%`;
const calm = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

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

const canAnimate = () =>
  !calm() && document.createElement("canvas").getContext("webgl2") !== null;

/** Turns the steps of a mouse wheel into one slow glide. The keyboard, touch
 * and the scroll bar keep working as usual. */
function useGlide() {
  useEffect(() => {
    if (calm()) return;
    const lenis = new Lenis({ lerp: 0.04, wheelMultiplier: 0.7, autoRaf: true, anchors: true });
    // A glide in progress would undo what a key does, so a key ends it.
    const yieldToKeys = () => {
      lenis.stop();
      lenis.start();
    };
    window.addEventListener("keydown", yieldToKeys);
    return () => {
      window.removeEventListener("keydown", yieldToKeys);
      lenis.destroy();
    };
  }, []);
}

/** Follows the scroll position and turns it into colours, type and numbers. */
function useDescent(main: React.RefObject<HTMLElement | null>, land: Landscape | undefined) {
  const loss = useRef<HTMLSpanElement>(null);
  const step = useRef<HTMLSpanElement>(null);
  const dot = useRef<SVGCircleElement>(null);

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
      root.style.setProperty("--sky", skyAt(share).map(Math.round).join(" "));
      root.style.setProperty("--left", String(Math.min(1, window.scrollY / window.innerHeight)));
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
        root.style.setProperty("--weight", String(Math.round(200 + 260 * steep(share))));
        const point = pointAt(land.path, share);
        loss.current!.textContent = point.loss.toFixed(4);
        step.current!.textContent = String(Math.round(point.step));
        dot.current!.setAttribute("cx", String(share * CURVE.width));
        dot.current!.setAttribute("cy", String(curveY(land, share)));
      }
    };
    const request = () => {
      frame ||= requestAnimationFrame(update);
    };
    const lean = (event: PointerEvent) => {
      journey.pointer.x = (event.clientX / window.innerWidth) * 2 - 1;
      journey.pointer.y = (event.clientY / window.innerHeight) * 2 - 1;
    };
    update();
    window.addEventListener("scroll", request, { passive: true });
    window.addEventListener("resize", request);
    window.addEventListener("pointermove", lean, { passive: true });
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("scroll", request);
      window.removeEventListener("resize", request);
      window.removeEventListener("pointermove", lean);
    };
  }, [main, land]);

  return { loss, step, dot };
}

const CURVE = { width: 132, height: 34 };

function curveY(land: Landscape, share: number): number {
  const { x, z } = pointAt(land.path, share);
  const start = pointAt(land.path, 0);
  return CURVE.height * (1 - land.height(x, z) / land.height(start.x, start.z));
}

/** Height of the path from start to end: the outline of the descent. */
function outline(land: Landscape): string {
  return Array.from({ length: 67 }, (_, i) => {
    const share = i / 66;
    return `${i ? "L" : "M"}${(share * CURVE.width).toFixed(1)} ${curveY(land, share).toFixed(1)}`;
  }).join("");
}

function Install() {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    await navigator.clipboard.writeText(INSTALL);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };
  return (
    <div className="panel install">
      <Code source={INSTALL} label="Install command" />
      <button type="button" onClick={copy}>
        <span aria-live="polite">{copied ? "Copied" : "Copy"}</span>
      </button>
    </div>
  );
}

export function App() {
  const main = useRef<HTMLElement>(null);
  const [mode, setMode] = useState<"text" | "scene" | "still">("text");
  const [land, setLand] = useState<Landscape>();
  const { loss, step, dot } = useDescent(main, land);
  useGlide();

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
      <header>
        <p>
          A hobby project by <strong>Parth Pancholi</strong>
        </p>
        <a href={REPOSITORY}>GitHub</a>
      </header>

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
          {/* Stands behind the landscape. */}
          <h1 aria-label="Tensora">
            {[..."Tensora"].map((letter, i) => (
              <span key={i} aria-hidden="true" style={{ "--i": i } as CSSProperties}>
                {letter}
              </span>
            ))}
          </h1>
          <div className="opening">
            <p className="lead">
              A deep-learning framework written from scratch, with a Rust engine and a Python API.
            </p>
            <div>
              <p>
                This landscape is the measured loss of a small network trained with Tensora. Each
                bead is a step its optimizer took. Scroll to follow it down.
              </p>
              {mode === "scene" && (
                <button type="button" className="link" onClick={dropBall}>
                  Drop a ball on it
                </button>
              )}
            </div>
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
              program that learns to separate three spiral arms.
            </p>
            <div className="panel">
              <Code source={quickstart.trim()} label="Quickstart program" />
              <p className="output">
                <span>It prints</span>
                <samp>loss 0.036, accuracy 99.7%</samp>
              </p>
            </div>
          </div>
        </section>

        <section id="autodiff" className="passes" data-share="0.5" data-pass="forward">
          <div className="hold">
            <div className="text">
              <h2>
                Down, then <br />
                back up
              </h2>
              <p className="equation" aria-hidden="true">
                loss <s>=</s> <s>(</s>tanh<s>(</s>wx <s>+</s> b<s>)</s> <s>−</s> y<s>)²</s>
              </p>
              <div className="stages">
                <p className="stage-forward">
                  <strong>Forward.</strong> Every operation computes a value and remembers its
                  inputs. Here, one neuron makes a prediction and gets a loss.
                </p>
                <p className="stage-backward">
                  <strong>Backward.</strong> The engine walks the same graph from the loss to the
                  inputs. Each step applies the chain rule and passes a <em>gradient</em> on.
                </p>
              </div>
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
            <Timings />
          </div>
        </section>

        <section id="install" data-share="1">
          <div className="text">
            <h2>
              Now run it <br />
              yourself
            </h2>
            <p>
              Tensora runs on your own machine. The build needs Rust 1.88 and Python 3.11, or newer.
            </p>
            <Install />
            <p>
              Then train a network in your terminal with <code>tensora demo spiral</code>.
            </p>
            <picture className="panel recording">
              <source srcSet={recordingStill} media="(prefers-reduced-motion: reduce)" />
              <img
                src={recording}
                width={594}
                height={612}
                loading="lazy"
                alt="Terminal recording: the network's three colored regions bend until each one covers one spiral arm."
              />
            </picture>
          </div>
        </section>

        <footer data-share="1">
          <p className="credit">
            Tensora is a hobby project <br />
            by Parth Pancholi
          </p>
          <nav aria-label="Project links">
            <a href={REPOSITORY}>Source code</a>
            <a href={`${REPOSITORY}/blob/main/docs/tutorial.md`}>Tutorial</a>
            <a href={`${REPOSITORY}/blob/main/docs/design.md`}>Design notes</a>
            <a href={`${REPOSITORY}/blob/main/docs/api.md`}>API reference</a>
          </nav>
          <p className="note">
            In the run above, the loss fell from {facts.firstLoss.toFixed(2)} to{" "}
            {facts.lastLoss.toFixed(3)} in {facts.steps} steps, and the network classified{" "}
            {percent(facts.accuracy)} of its training points correctly. It has{" "}
            {facts.parameters.toLocaleString("en")} parameters, so the landscape is a flat slice
            through a much larger space. The slice contains {percent(facts.explained)} of the
            optimizer's movement. Height is the logarithm of the loss.
          </p>
        </footer>
      </main>

      <div className="readout" aria-hidden="true" hidden={!land}>
        <svg viewBox={`-6 -6 ${CURVE.width + 12} ${CURVE.height + 12}`}>
          {land && <path d={outline(land)} />}
          <circle ref={dot} r={4.5} />
        </svg>
        <p>
          <span className="readout-loss" ref={loss} />
          <span>
            loss at step <span ref={step} />
          </span>
        </p>
      </div>
    </>
  );
}
