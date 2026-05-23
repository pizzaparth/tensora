// Colours Python code. The samples on this page need no more than this.
const TOKENS =
  /(?<comment>#.*)|(?<string>f?"[^"]*")|(?<keyword>\b(?:import|from|as|for|in)\b)|(?<call>\b\w+(?=\())|(?<number>\b\d+(?:\.\d+)?\b)/g;

export function Code({ source, label }: { source: string; label: string }) {
  const parts = [];
  let end = 0;
  for (const match of source.matchAll(TOKENS)) {
    const kind = Object.entries(match.groups!).find(([, text]) => text)![0];
    parts.push(source.slice(end, match.index));
    parts.push(
      <span key={match.index} className={kind}>
        {match[0]}
      </span>,
    );
    end = match.index + match[0].length;
  }
  parts.push(source.slice(end));
  return (
    // Focusable, so that the keyboard can scroll it on narrow screens.
    <pre className="code" tabIndex={0} role="region" aria-label={label}>
      <code>{parts}</code>
    </pre>
  );
}
