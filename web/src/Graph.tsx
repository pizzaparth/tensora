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
  { name: "w", symbol: "w", x: 120, y: 34, side: "left", depth: 0 },
  { name: "x", symbol: "x", x: 270, y: 34, side: "right", depth: 0 },
  { name: "product", symbol: "×", x: 195, y: 144, side: "left", depth: 1 },
  { name: "b", symbol: "b", x: 345, y: 144, side: "right", depth: 0 },
  { name: "sum", symbol: "+", x: 270, y: 254, side: "left", depth: 2 },
  { name: "tanh", symbol: "tanh", x: 270, y: 354, side: "left", depth: 3 },
  { name: "y", symbol: "y", x: 420, y: 354, side: "right", depth: 0 },
  { name: "error", symbol: "−", x: 345, y: 464, side: "left", depth: 4 },
  { name: "loss", symbol: "x²", x: 345, y: 564, side: "left", depth: 5 },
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
const R = 25;
const find = (name: Name) => NODES.find((node) => node.name === name)!;
const show = (value: number) => value.toFixed(3).replace("-", "−");

/** Leaves a node straight down and arrives at the next one from above. */
function curve(a: Node, b: Node): string {
  const [top, end, half] = [a.y + R, b.y - R, (b.y - a.y) / 2 - R / 2];
  return `M${a.x} ${top} C${a.x} ${top + half} ${b.x} ${end - half} ${b.x} ${end}`;
}

/** One neuron as a graph. The parent sets --forward and --backward from 0 to 1,
 * and CSS turns them into the state of every node and edge. */
export function Graph() {
  return (
    <svg className="graph" viewBox="0 0 540 600" role="img" aria-labelledby="graph-title">
      <title id="graph-title">
        {`Graph of loss = (tanh(w × x + b) − y)². The loss is ${show(facts.neuron.loss.value)}. ` +
          `The gradient is ${show(facts.neuron.w.grad)} for w and ${show(facts.neuron.b.grad)} for b.`}
      </title>
      {EDGES.map(([from, to]) => {
        const [a, b] = [find(from), find(to)];
        const d = curve(a, b);
        const style = {
          "--at": (b.depth - 1) / DEPTH,
          "--back": (DEPTH - b.depth) / DEPTH,
          "--along": `path("${d}")`,
        };
        return (
          <g key={from} style={style as CSSProperties}>
            <path className="edge" d={d} pathLength={1} />
            <path className="edge edge-forward" d={d} pathLength={1} />
            <path className="edge edge-backward" d={d} pathLength={1} />
            <circle className="spark spark-forward" r={5} />
            <circle className="spark spark-backward" r={6} />
          </g>
        );
      })}
      {NODES.map((node) => {
        const { value, grad } = facts.neuron[node.name];
        const x = node.side === "left" ? node.x - R - 14 : node.x + R + 14;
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
            <text
              className={node.symbol.length > 2 ? "symbol symbol-long" : "symbol"}
              x={node.x}
              y={node.y + (node.symbol.length > 2 ? 6 : 8)}
              textAnchor="middle"
            >
              {node.symbol}
            </text>
            <text className="value" x={x} y={node.y - 2}>
              {show(value)}
            </text>
            <text className="grad" x={x} y={node.y + 18}>
              {show(grad)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
