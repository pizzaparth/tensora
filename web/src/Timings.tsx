import { type CSSProperties, useState } from "react";
import benchmarks from "../../benchmarks/results.json";

const LIBRARIES = [
  { key: "tensora", name: "Tensora" },
  { key: "numpy", name: "NumPy" },
  { key: "torch", name: "PyTorch" },
] as const;

type Times = Partial<Record<(typeof LIBRARIES)[number]["key"], number>>;

const ROWS = Object.entries(benchmarks.ms as Record<string, Times>).map(([task, ms]) => ({
  task: task.replaceAll(" x ", " × ").replace("a * b", "a × b"),
  ms,
}));

// The axis is logarithmic, from 0.001 ms to 10 ms.
const [LOW, HIGH] = [-3, 1];
const TICKS = [0.001, 0.01, 0.1, 1, 10];
const at = (ms: number) => `${((Math.log10(ms) - LOW) / (HIGH - LOW)) * 100}%`;
const show = (ms: number) => `${ms.toFixed(ms < 1 ? 3 : 2)} ms`;

export function Timings() {
  const [active, setActive] = useState<number>();
  return (
    <figure className="panel timings">
      <figcaption>
        Median time on an {benchmarks.machine.split(",")[0]} CPU. Further left is faster, and each
        vertical line is ten times slower than the one before.
      </figcaption>
      <ul className="legend">
        {LIBRARIES.map(({ key, name }) => (
          <li key={key}>
            <i className={`dot dot-${key}`} />
            {name}
          </li>
        ))}
      </ul>
      <div className="rows">
        {ROWS.map(({ task, ms }, row) => (
          <div
            key={task}
            className="row"
            tabIndex={0}
            onPointerEnter={() => setActive(row)}
            onPointerLeave={() => setActive(undefined)}
            onFocus={() => setActive(row)}
            onBlur={() => setActive(undefined)}
          >
            <span className="task">{task}</span>
            <span className="track">
              {LIBRARIES.map(({ key }) => {
                const value = ms[key];
                return value === undefined ? null : (
                  <i
                    key={key}
                    className={`dot dot-${key}`}
                    style={{ "--at": at(value) } as CSSProperties}
                  />
                );
              })}
            </span>
            {active === row && (
              <span className="tip" role="status">
                {LIBRARIES.map(({ key, name }) => {
                  const value = ms[key];
                  return value === undefined ? null : (
                    <span key={key}>
                      {name} <b>{show(value)}</b>
                    </span>
                  );
                })}
              </span>
            )}
          </div>
        ))}
        <div className="row axis" aria-hidden="true">
          <span />
          <span className="track">
            {TICKS.map((tick) => (
              <span key={tick} style={{ "--at": at(tick) } as CSSProperties}>
                {tick}
              </span>
            ))}
          </span>
        </div>
      </div>
      <details>
        <summary>Show the numbers</summary>
        <table>
          <thead>
            <tr>
              <th scope="col">Milliseconds</th>
              {LIBRARIES.map(({ key, name }) => (
                <th key={key} scope="col">
                  {name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {ROWS.map(({ task, ms }) => (
              <tr key={task}>
                <th scope="row">{task}</th>
                {LIBRARIES.map(({ key }) => (
                  <td key={key}>{ms[key]?.toFixed(3) ?? "not measured"}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </figure>
  );
}
