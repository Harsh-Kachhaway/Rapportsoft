import React, { useEffect, useRef, useState } from 'react';
import {
  Check,
  Copy,
  Download,
  FileText,
  Loader2,
  Send,
  Square,
  Upload,
} from 'lucide-react';

const SUMMARY_FIELDS = [
  ['Agreement Title', 'agreement_title'],
  ['Vendor', 'vendor_name'],
  ['Customer', 'customer_name'],
  ['Effective Date', 'effective_date'],
  ['Initial Term', 'initial_term_months', (v) => `${v} months`],
  ['Payment Terms', 'payment_terms_days', (v) => `Net ${v} days`],
  ['SLA Uptime', 'sla_uptime_percent', (v) => `${v}%`],
  ['Breach Notice', 'data_breach_notice_hours', (v) => `${v} hours`],
  ['Auto-Renewal', 'auto_renewal', (v) => (v ? 'Yes' : 'No')],
  ['Governing Law', 'governing_law'],
  ['Liability Cap', 'liability_cap'],
  ['Termination Notice', 'termination_notice_days', (v) => `${v} days`],
];

const STARTER_PROMPTS = [
  'Who is the vendor and effective date?',
  'What SLA uptime & breach notice apply?',
  'What is the governing law & liability cap?',
];

export default function ProductView({
  docText,
  setDocText,
  pdfUrl,
  docName,
  onUpload,
  uploading,
  apiOnline,
}) {
  const [rightTab, setRightTab] = useState('chat'); // 'chat' | 'terms' | 'json'
  const [leftView, setLeftView] = useState(pdfUrl ? 'pdf' : 'text');
  const [busyMode, setBusyMode] = useState(null); // null | 'extract' | 'qa'
  const [error, setError] = useState('');

  const [extraction, setExtraction] = useState(null);
  const [copied, setCopied] = useState(false);

  const [question, setQuestion] = useState('');
  const [messages, setMessages] = useState([]);
  const [sessionId] = useState(() => `ci-${Math.random().toString(36).slice(2, 10)}`);

  const abortRef = useRef(null);
  const chatEndRef = useRef(null);

  useEffect(() => {
    setLeftView(pdfUrl ? 'pdf' : 'text');
  }, [pdfUrl]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages, busyMode]);

  function stopRequest() {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setBusyMode(null);
  }

  // Smart routing from our real 4-mode benchmark:
  //   extract -> rope_lora (96.7% extended field accuracy)
  //   qa      -> rope      (100% multi-part recall + ~2x faster)
  async function handleExtract() {
    if (docText.trim().length < 20) {
      setError('Upload a PDF/TXT contract or paste text on the left first.');
      return;
    }
    setError('');
    setRightTab('terms');
    setBusyMode('extract');
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const resp = await fetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          document: docText,
          task: 'extract',
          mode: 'rope_lora',
          context_limit: 4096,
          max_new_tokens: 384,
          temperature: 0.0,
          allow_overflow_fallback: true,
          enable_repair_retry: true,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || 'Extraction failed');
      setExtraction(data);
    } catch (err) {
      if (err.name !== 'AbortError') setError(err.message);
    } finally {
      abortRef.current = null;
      setBusyMode(null);
    }
  }

  async function handleAsk(promptOverride) {
    const q = (promptOverride ?? question).trim();
    if (!q) return;
    if (docText.trim().length < 20) {
      setError('Upload a PDF/TXT contract or paste text on the left first.');
      return;
    }
    setError('');
    setRightTab('chat');
    setBusyMode('qa');
    setMessages((prev) => [...prev, { role: 'user', text: q }]);
    if (!promptOverride) setQuestion('');

    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const resp = await fetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          document: docText,
          task: 'qa',
          mode: 'rope',
          question: q,
          session_id: sessionId,
          context_limit: 4096,
          max_new_tokens: 180,
          temperature: 0.0,
          allow_overflow_fallback: true,
          enable_repair_retry: false,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || 'Request failed');
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          text: data.raw_output,
          meta: `${(data.latency_ms / 1000).toFixed(1)}s · ${data.context_strategy === 'chunked_retrieval' ? `RAG ${data.chunks_selected}/${data.chunks_total}` : 'Direct'}`,
        },
      ]);
    } catch (err) {
      if (err.name === 'AbortError') {
        setMessages((prev) => [...prev, { role: 'assistant', text: 'Stopped.', meta: 'cancelled' }]);
      } else {
        setMessages((prev) => [...prev, { role: 'assistant', text: err.message, meta: 'error' }]);
      }
    } finally {
      abortRef.current = null;
      setBusyMode(null);
    }
  }

  function handleKeyDown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (!busyMode) handleAsk();
    }
  }

  function handleCopyJson() {
    if (!extraction?.parsed_output) return;
    navigator.clipboard.writeText(JSON.stringify(extraction.parsed_output, null, 2));
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  }

  function handleDownloadJson() {
    if (!extraction?.parsed_output) return;
    const blob = new Blob([JSON.stringify(extraction.parsed_output, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${(docName || 'contract').replace(/\.[^.]+$/, '')}_terms.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const estTokens = Math.max(0, Math.round((docText || '').length / 3.8));
  const parsed = extraction?.parsed_output;

  return (
    <div className="split-studio">
      {/* LEFT: PDF / Document Canvas */}
      <section className="island" aria-label="Contract document viewer">
        <div className="island-head">
          <div className="island-title-wrap">
            <FileText size={15} color="var(--accent)" />
            <span className="island-title">{docName || 'Contract Document'}</span>
          </div>
          <div className="chip-group">
            {pdfUrl && (
              <>
                <button
                  type="button"
                  className={`mini-chip ${leftView === 'pdf' ? 'soft-active' : ''}`}
                  onClick={() => setLeftView('pdf')}
                >
                  PDF
                </button>
                <button
                  type="button"
                  className={`mini-chip ${leftView === 'text' ? 'soft-active' : ''}`}
                  onClick={() => setLeftView('text')}
                >
                  Text
                </button>
              </>
            )}
            <label className="mini-chip" style={{ cursor: 'pointer' }}>
              {uploading ? <Loader2 size={12} className="spin" /> : <Upload size={12} />}
              Upload
              <input type="file" accept=".pdf,.txt,.md" onChange={onUpload} hidden />
            </label>
          </div>
        </div>

        <div className="doc-body">
          {leftView === 'pdf' && pdfUrl ? (
            <iframe className="doc-pdf-frame" src={pdfUrl} title="Uploaded contract PDF" />
          ) : (
            <textarea
              className="doc-paper"
              value={docText}
              onChange={(e) => setDocText(e.target.value)}
              placeholder="Drop or upload a PDF/TXT contract, or paste any agreement here..."
            />
          )}
        </div>

        <div className="doc-foot">
          <span>{(docText || '').length.toLocaleString()} chars</span>
          <span>~{estTokens.toLocaleString()} tokens</span>
        </div>
      </section>

      {/* RIGHT: Floating Chat & Key Terms Assistant */}
      <section className="island" aria-label="Contract AI assistant">
        <div className="island-head">
          <div className="island-title-wrap">
            <span className={`status-dot ${busyMode ? 'busy' : apiOnline ? 'ok' : 'err'}`} />
            <span className="island-title">
              {busyMode === 'extract'
                ? 'Extracting terms...'
                : busyMode === 'qa'
                ? 'Reading contract...'
                : 'ClauseInk Assistant'}
            </span>
          </div>
          <div className="chip-group">
            <button
              type="button"
              className={`mini-chip ${rightTab === 'chat' ? 'soft-active' : ''}`}
              onClick={() => setRightTab('chat')}
            >
              Chat
            </button>
            <button
              type="button"
              className={`mini-chip ${rightTab === 'terms' ? 'soft-active' : ''}`}
              onClick={() => setRightTab('terms')}
            >
              Terms
            </button>
            <button
              type="button"
              className={`mini-chip ${rightTab === 'json' ? 'soft-active' : ''}`}
              onClick={() => setRightTab('json')}
              disabled={!parsed}
            >
              JSON
            </button>
            <button
              type="button"
              className="mini-chip active"
              onClick={handleExtract}
              disabled={Boolean(busyMode) || !apiOnline}
            >
              {busyMode === 'extract' ? <Loader2 size={12} className="spin" /> : null}
              Extract
            </button>
          </div>
        </div>

        {error && (
          <div style={{ padding: '0 14px' }}>
            <div className="error-toast">{error}</div>
          </div>
        )}

        <div className="assistant-body">
          {rightTab === 'chat' && (
            <>
              {messages.length === 0 && !busyMode && (
                <div className="chat-empty">
                  Ask anything about the document on the left — grounded answers cite exact dates, SLAs, and clauses.
                  <div className="chat-prompts">
                    {STARTER_PROMPTS.map((q) => (
                      <button
                        key={q}
                        type="button"
                        className="mini-chip"
                        onClick={() => handleAsk(q)}
                        disabled={!apiOnline}
                      >
                        {q}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {messages.map((m, idx) => (
                <div key={idx} className={`msg msg-${m.role}`}>
                  <span className="msg-meta">
                    {m.role === 'user' ? 'You' : `ClauseInk${m.meta ? ` · ${m.meta}` : ''}`}
                  </span>
                  {m.text}
                </div>
              ))}

              {busyMode === 'qa' && (
                <div className="msg msg-assistant">
                  <span className="msg-meta">ClauseInk</span>
                  <Loader2 size={14} className="spin" style={{ verticalAlign: '-2px', marginRight: 6 }} />
                  Thinking...
                </div>
              )}
              <div ref={chatEndRef} />
            </>
          )}

          {rightTab === 'terms' && (
            <>
              {!parsed && busyMode !== 'extract' && (
                <div className="chat-empty">
                  Click <strong>Extract</strong> in the header to pull all 14 structured contract terms, SLA penalties, and legal risks.
                </div>
              )}
              {busyMode === 'extract' && (
                <div className="chat-empty">
                  <Loader2 size={16} className="spin" style={{ verticalAlign: '-3px', marginRight: 8 }} />
                  Extracting structured terms with <strong>RoPE + LoRA</strong>...
                </div>
              )}
              {parsed && (
                <>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <h1 className="md-h1" style={{ margin: 0, border: 'none', padding: 0 }}>
                      Key Terms
                    </h1>
                    <div className="chip-group">
                      <button type="button" className="mini-chip" onClick={handleCopyJson}>
                        {copied ? <Check size={12} /> : <Copy size={12} />}
                        {copied ? 'Copied' : 'Copy'}
                      </button>
                      <button type="button" className="mini-chip" onClick={handleDownloadJson}>
                        <Download size={12} />
                        Export JSON
                      </button>
                    </div>
                  </div>
                  <div className="term-grid">
                    {SUMMARY_FIELDS.map(([label, key, fmt]) => {
                      const val = parsed[key];
                      if (val === undefined || val === null) return null;
                      return (
                        <div className="term-row" key={key}>
                          <span className="term-k">{label}</span>
                          <span className="term-v">{fmt ? fmt(val) : String(val)}</span>
                        </div>
                      );
                    })}
                  </div>

                  {Array.isArray(parsed.key_penalties) && parsed.key_penalties.length > 0 && (
                    <div className="callout">
                      <strong>Penalties &amp; Service Credits</strong>
                      <ul>
                        {parsed.key_penalties.map((item, i) => (
                          <li key={i}>{item}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {Array.isArray(parsed.notable_risks) && parsed.notable_risks.length > 0 && (
                    <div className="callout risk">
                      <strong>Notable Risks</strong>
                      <ul>
                        {parsed.notable_risks.map((item, i) => (
                          <li key={i}>{item}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </>
              )}
            </>
          )}

          {rightTab === 'json' && (
            <pre className="code-well">
              {parsed ? JSON.stringify(parsed, null, 2) : 'No extracted JSON yet.'}
            </pre>
          )}
        </div>

        {/* Bottom Floating Composer */}
        <div className="composer-wrap">
          <div className="composer">
            <textarea
              rows={1}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Ask a question about this contract..."
              aria-label="Ask a question about this contract"
            />
            {busyMode ? (
              <button type="button" className="ask-pill stop" onClick={stopRequest}>
                <Square size={12} fill="currentColor" />
                Stop
              </button>
            ) : (
              <button
                type="button"
                className="ask-pill"
                onClick={() => handleAsk()}
                disabled={!apiOnline || !question.trim()}
              >
                <Send size={13} />
                Ask
              </button>
            )}
          </div>
          <div className="composer-foot">
            <span>Auto-routed: Extract → RoPE+LoRA · QA → RoPE</span>
            <span>Enter to send</span>
          </div>
        </div>
      </section>
    </div>
  );
}
