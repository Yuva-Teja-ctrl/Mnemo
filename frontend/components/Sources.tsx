"use client";

import type { Source } from "@/lib/api";

export function Sources({
  sources,
  activeMarker,
}: {
  sources: Source[];
  activeMarker: number | null;
}) {
  if (sources.length === 0) return null;
  return (
    <div className="sources">
      {sources.map((s) => (
        <details
          key={s.chunk_id}
          id={`source-${s.marker}`}
          className={`source${activeMarker === s.marker ? " active" : ""}`}
          open={activeMarker === s.marker}
        >
          <summary>
            <span className="badge">{s.marker}</span>
            <span>{s.document_title}</span>
            <span style={{ color: "var(--muted)", marginLeft: "auto", fontSize: 11 }}>
              score {s.score.toFixed(3)}
            </span>
          </summary>
          <div className="body">{s.content}</div>
        </details>
      ))}
    </div>
  );
}
