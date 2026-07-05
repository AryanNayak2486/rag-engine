import { useState, useRef } from "react";

// All requests go through the FastAPI backend — the browser never
// talks to Qdrant or the embedding/generation providers directly.
const API_BASE = "https://rag-engine-vevt.onrender.com";

export default function App() {
  const [file, setFile] = useState(null);
  const [ingestState, setIngestState] = useState("idle"); // idle | loading | success | error
  const [ingestMessage, setIngestMessage] = useState("");
  const [ingested, setIngested] = useState(false);

  const [question, setQuestion] = useState("");
  const [queryState, setQueryState] = useState("idle"); // idle | loading | success | error
  const [answer, setAnswer] = useState(null);
  const [sources, setSources] = useState([]);
  const [queryError, setQueryError] = useState("");

  const fileInputRef = useRef(null);

  function handleFileSelect(e) {
    const selected = e.target.files?.[0];
    if (selected) setFile(selected);
  }

  async function handleIngest() {
    if (!file) return;
    setIngestState("loading");
    setIngestMessage("");

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(`${API_BASE}/ingest`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();

      if (!res.ok) {
        throw new Error(data.detail || "Ingestion failed.");
      }

      setIngestState("success");
      setIngestMessage(
        `${data.chunks_stored} chunks stored from ${data.filename}`,
      );
      setIngested(true);
    } catch (err) {
      setIngestState("error");
      setIngestMessage(err.message);
    }
  }

  async function handleAsk() {
    if (!question.trim()) return;
    setQueryState("loading");
    setQueryError("");
    setAnswer(null);

    try {
      const res = await fetch(`${API_BASE}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, top_k: 3 }),
      });
      const data = await res.json();

      if (!res.ok) {
        throw new Error(data.detail || "Query failed.");
      }

      setAnswer(data.answer);
      setSources(data.sources || []);
      setQueryState("success");
    } catch (err) {
      setQueryError(err.message);
      setQueryState("error");
    }
  }

  return (
    <div className="app">
      <header className="masthead">
        <p className="eyebrow">Retrieval-augmented Q&amp;A</p>
        <h1>RAG Engine</h1>
        <p>Upload a PDF, then ask questions grounded in its contents.</p>
      </header>

      {/* ---------- STEP 1: INGEST ---------- */}
      <section className="section">
        <div className={`section-label ${!ingested ? "active" : ""}`}>
          <span className="num">1</span>
          <span>Upload a document</span>
        </div>

        <div className="card">
          <div
            className="dropzone"
            onClick={() => fileInputRef.current?.click()}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="application/pdf"
              onChange={handleFileSelect}
            />
            {file ? (
              <div className="filename">{file.name}</div>
            ) : (
              <>
                <div>Click to choose a PDF</div>
                <div className="hint">or drop it here</div>
              </>
            )}
          </div>

          <button
            className="primary"
            onClick={handleIngest}
            disabled={!file || ingestState === "loading"}
          >
            {ingestState === "loading" ? "Ingesting…" : "Ingest PDF"}
          </button>

          {ingestState === "loading" && (
            <div className="status-line">
              <span className="spinner" />
              <span>Chunking, embedding, and storing…</span>
            </div>
          )}
          {ingestState === "success" && (
            <div className="status-line success">✓ {ingestMessage}</div>
          )}
          {ingestState === "error" && (
            <div className="status-line error">✗ {ingestMessage}</div>
          )}
        </div>
      </section>

      {/* ---------- STEP 2: ASK ---------- */}
      <section className="section">
        <div className={`section-label ${ingested ? "active" : ""}`}>
          <span className="num">2</span>
          <span>Ask a question</span>
        </div>

        <div className="card">
          {!ingested ? (
            <div className="empty-state">
              Ingest a document first to unlock this step.
            </div>
          ) : (
            <>
              <textarea
                className="question-input"
                placeholder="What is this document about?"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                disabled={queryState === "loading"}
                rows={2}
              />
              <button
                className="primary"
                onClick={handleAsk}
                disabled={!question.trim() || queryState === "loading"}
              >
                {queryState === "loading" ? "Searching…" : "Ask"}
              </button>

              {queryState === "loading" && (
                <div className="status-line">
                  <span className="spinner" />
                  <span>
                    Retrieving relevant chunks and generating an answer…
                  </span>
                </div>
              )}
              {queryState === "error" && (
                <div className="status-line error">✗ {queryError}</div>
              )}

              {answer && (
                <div className="answer-block">
                  <p>{answer}</p>

                  <details className="evidence">
                    <summary>
                      {sources.length} source chunk
                      {sources.length !== 1 ? "s" : ""} used
                    </summary>
                    <div className="evidence-list">
                      {sources.map((chunk, i) => (
                        <div className="evidence-chip" key={i}>
                          <span className="tag">[{i + 1}]</span>
                          {chunk.slice(0, 240)}
                          {chunk.length > 240 ? "…" : ""}
                        </div>
                      ))}
                    </div>
                  </details>
                </div>
              )}
            </>
          )}
        </div>
      </section>
    </div>
  );
}
