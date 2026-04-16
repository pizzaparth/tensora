import type { CSSProperties } from "react";
import facts from "./facts.json";

type Name = keyof typeof facts.neuron;

interface Node {
  name: Name;
  symbol: string;
  x: number;
  y: number;
  side: "left" | "right";
  /** When the node lights up, in steps from the inputs. */
  depth: number;
}

const NODES: Node[] = [
  { name: "w", symbol: "w", x: 130, y: 40, side: "left", depth: 0 },
  { name: "x", symbol: "x", x: 260, y: 40, side: "right", depth: 0 },
  { name: "product", symbol: "×", x: 195, y: 145, side: "left", depth: 1 },
  { name: "b", symbol: "b", x: 325, y: 145, side: "right", depth: 0 },
  { name: "sum", symbol: "+", x: 260, y: 250, side: "left", depth: 2 },
  { name: "tanh", symbol: "tanh", x: 260, y: 345, side: "left", depth: 3 },
  { name: "y", symbol: "y", x: 390, y: 345, side: "right", depth: 0 },
  { name: "error", symbol: "−", x: 325, y: 450, side: "left", depth: 4 },
  { name: "loss", symbol: "x²", x: 325, y: 545, side: "left", depth: 5 },
];

const EDGES: [Name, Name][] = [
  ["w", "product"],
  ["x", "product"],
  ["product", "sum"],
  ["b", "sum"],
  ["sum", "tanh"],
  ["tanh", "error"],
  ["y", "error"],
  ["error", "loss"],
];

const DEPTH = 5;
const R = 27;
const find = (name: Name) => NODES.find((node) => node.name === name)!;
const show = (value: number) => value.toFixed(3).replace("-", "−");

/** One neuron as a graph. The parent sets --forward and --backward from 0 to 1,
 * and CSS turns them into the state of every node and edge. */
export function Graph() {
  return (
    <svg className="graph" viewBox="0 0 520 585" role="img" aria-labelledby="graph-title">
      <title id="graph-title">
        {`Graph of loss = (tanh(w × x + b) − y)². The loss is ${show(facts.neuron.loss.value)}. ` +
          `The gradient is ${show(facts.neuron.w.grad)} for w and ${show(facts.neuron.b.grad)} for b.`}
      </title>
      {EDGES.map(([from, to]) => {
        const [a, b] = [find(from), find(to)];
        const length = Math.hypot(b.x - a.x, b.y - a.y);
        const [ux, uy] = [(b.x - a.x) / length, (b.y - a.y) / length];
        const line = {
          x1: a.x + ux * R,
          y1: a.y + uy * R,
          x2: b.x - ux * R,
          y2: b.y - uy * R,
          pathLength: 1,
        };
        const style = { "--at": (b.depth - 1) / DEPTH, "--back": (DEPTH - b.depth) / DEPTH };
        return (
          <g key={from} style={style as CSSProperties}>
            <line className="edge" {...line} />
            <line className="edge edge-forward" {...line} />
            <line className="edge edge-backward" {...line} />
          </g>
        );
      })}
      {NODES.map((node) => {
        const { value, grad } = facts.neuron[node.name];
        const x = node.side === "left" ? node.x - R - 12 : node.x + R + 12;
        // A gradient arrives once every node that uses this one has passed it on.
        const user = EDGES.find(([from]) => from === node.name)?.[1];
        const back = user ? (DEPTH - find(user).depth + 1) / DEPTH : 0;
        const style = { "--at": node.depth / DEPTH, "--back": back };
        return (
          <g
            key={node.name}
            style={style as CSSProperties}
            textAnchor={node.side === "left" ? "end" : "start"}
          >
            <circle className="node" cx={node.x} cy={node.y} r={R} />
            <circle className="node node-backward" cx={node.x} cy={node.y} r={R} />
            <text className="symbol" x={node.x} y={node.y + 6} textAnchor="middle">
              {node.symbol}
            </text>
            <text className="value" x={x} y={node.y - 3}>
              {show(value)}
            </text>
            <text className="grad" x={x} y={node.y + 18}>
              grad {show(grad)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
