"use client";

import { useRef, useState } from "react";
import { streamChat, type Source } from "@/lib/api";
import { AnswerText } from "./AnswerText";
import { Sources } from "./Sources";

interface Turn {
  question: string;
  answer: string;
  sources: Source[];
  error: string | null;
  streaming: boolean;
  activeMarker: number | null;
}

export function Chat() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const scrollRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    requestAnimationFrame(() => {
      scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight });
    });
  };

  // Immutably update the most recent turn.
  const patchLast = (patch: Partial<Turn>) => {
    setTurns((prev) => {
      const next = [...prev];
      next[next.length - 1] = { ...next[next.length - 1], ...patch };
      return next;
    });
  };

  const send = async () => {
    const question = input.trim();
    if (!question || sending) return;
    setInput("");
    setSending(true);
    setTurns((prev) => [
      ...prev,
      { question, answer: "", sources: [], error: null, streaming: true, activeMarker: null },
    ]);
    scrollToBottom();

    try {
      await streamChat(question, (event) => {
        if (event.type === "sources") {
          patchLast({ sources: event.sources });
        } else if (event.type === "token") {
          setTurns((prev) => {
            const next = [...prev];
            const last = next[next.length - 1];
            next[next.length - 1] = { ...last, answer: last.answer + event.text };
            return next;
          });
          scrollToBottom();
        } else if (event.type === "error") {
          patchLast({ error: event.message });
        }
      });
    } catch (e) {
      patchLast({ error: (e as Error).message });
    } finally {
      patchLast({ streaming: false });
      setSending(false);
    }
  };

  const setActiveMarker = (turnIndex: number, marker: number) => {
    setTurns((prev) => {
      const next = [...prev];
      next[turnIndex] = { ...next[turnIndex], activeMarker: marker };
      return next;
    });
    requestAnimationFrame(() => {
      document
        .getElementById(`source-${marker}`)
        ?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
  };

  return (
    <section className="chat">
      <div className="messages" ref={scrollRef}>
        {turns.length === 0 && (
          <div className="empty">
            <h2>Ask your documents anything</h2>
            <p>
              Upload notes, PDFs, or Markdown on the left, then ask a question.
              Answers are grounded in your sources, with citations you can verify.
            </p>
          </div>
        )}

        {turns.map((turn, i) => (
          <div key={i} style={{ display: "contents" }}>
            <div className="msg user">{turn.question}</div>
            <div className="msg assistant">
              <div className="bubble">
                {turn.answer ? (
                  <AnswerText
                    text={turn.answer}
                    onCite={(marker) => setActiveMarker(i, marker)}
                  />
                ) : turn.streaming ? (
                  <span style={{ color: "var(--muted)" }}>
                    <span className="spinner" />
                    Searching your documents…
                  </span>
                ) : null}
                {turn.error && <div className="error">⚠ {turn.error}</div>}
              </div>
              <Sources sources={turn.sources} activeMarker={turn.activeMarker} />
            </div>
          </div>
        ))}
      </div>

      <div className="composer">
        <textarea
          rows={1}
          placeholder="Ask a question…"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              send();
            }
          }}
        />
        <button onClick={send} disabled={sending || !input.trim()}>
          {sending ? "…" : "Send"}
        </button>
      </div>
    </section>
  );
}
