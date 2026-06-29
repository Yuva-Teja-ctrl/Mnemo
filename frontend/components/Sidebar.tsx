"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  deleteDocument,
  listDocuments,
  uploadDocument,
  type DocumentInfo,
} from "@/lib/api";

export function Sidebar() {
  const [docs, setDocs] = useState<DocumentInfo[]>([]);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const refresh = useCallback(async () => {
    try {
      setDocs(await listDocuments());
    } catch (e) {
      setError((e as Error).message);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setBusy(true);
    setError(null);
    try {
      for (const file of Array.from(files)) {
        await uploadDocument(file);
      }
      await refresh();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async (id: number) => {
    await deleteDocument(id);
    await refresh();
  };

  return (
    <aside className="sidebar">
      <div className="brand">
        <h1>🧠 Mnemo</h1>
        <p>Hybrid-retrieval RAG with citations</p>
      </div>

      <div className="sidebar-section">
        <h2>Add knowledge</h2>
        <div
          className={`uploader${dragging ? " drag" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            handleFiles(e.dataTransfer.files);
          }}
        >
          <input
            ref={inputRef}
            type="file"
            multiple
            accept=".pdf,.md,.markdown,.txt"
            onChange={(e) => handleFiles(e.target.files)}
          />
          {busy ? (
            <span>
              <span className="spinner" />
              Processing…
            </span>
          ) : (
            <span>
              Drop files or{" "}
              <label onClick={() => inputRef.current?.click()}>browse</label>
              <br />
              <small>PDF, Markdown, text</small>
            </span>
          )}
        </div>
        {error && <p className="error">{error}</p>}
      </div>

      <div className="sidebar-section" style={{ flex: 1 }}>
        <h2>Documents ({docs.length})</h2>
        {docs.length === 0 && (
          <p style={{ color: "var(--muted)", fontSize: 13 }}>No documents yet.</p>
        )}
        {docs.map((d) => (
          <div className="doc" key={d.id}>
            <div className="meta">
              <div className="title">{d.title}</div>
              <div className="sub">
                {d.content_type} · {d.chunk_count} chunks
              </div>
            </div>
            <button onClick={() => handleDelete(d.id)} title="Delete">
              ✕
            </button>
          </div>
        ))}
      </div>
    </aside>
  );
}
