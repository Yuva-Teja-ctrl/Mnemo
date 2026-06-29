"use client";

import { Fragment } from "react";

/**
 * Renders answer text, converting inline [n] citation markers into clickable
 * chips. Clicking a chip highlights the matching source via `onCite`.
 */
export function AnswerText({
  text,
  onCite,
}: {
  text: string;
  onCite: (marker: number) => void;
}) {
  // Split on bracketed numbers like [1] or [12], keeping the delimiters.
  const parts = text.split(/(\[\d+\])/g);
  return (
    <>
      {parts.map((part, i) => {
        const match = part.match(/^\[(\d+)\]$/);
        if (match) {
          const marker = Number(match[1]);
          return (
            <span
              key={i}
              className="cite"
              role="button"
              tabIndex={0}
              onClick={() => onCite(marker)}
              title={`Jump to source ${marker}`}
            >
              {marker}
            </span>
          );
        }
        return <Fragment key={i}>{part}</Fragment>;
      })}
    </>
  );
}
