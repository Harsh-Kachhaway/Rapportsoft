import React, { useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  CheckCircle2,
  FlaskConical,
  Loader2,
  Moon,
  PanelLeftClose,
  Play,
  Plus,
  Sparkles,
  Sun,
  Upload,
  XCircle,
} from 'lucide-react';
import ProductView from './ProductView.jsx';

const PRESET_QUESTIONS = [
  { label: 'Start', q: 'Who is the vendor and what is the effective date of this agreement?' },
  { label: 'Middle', q: 'What monthly SLA uptime is guaranteed, and within how many hours must a data breach be reported?' },
  { label: 'End', q: 'What is the governing law, termination notice period, and limitation of liability cap?' },
];

const CONTEXT_OPTIONS = [2048, 4096, 6144];

function approxTokens(text) {
  return Math.max(0, Math.round((text || '').length / 3.8));
}

function BrandGlyph({ size = 18 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <rect x="4" y="3" width="12" height="16" rx="2.5" stroke="currentColor" strokeWidth="1.8" />
      <line x1="7.5" y1="8" x2="12.5" y2="8" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
      <line x1="7.5" y1="11.5" x2="11" y2="11.5" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
      <path d="M8 15.5 C11 15.5, 12.5 19.5, 18.5 18" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" />
      <circle cx="19.5" cy="17.8" r="1.6" fill="currentColor" />
    </svg>
  );
}

function ResultCard({ title, res, otherParsed, task, sideId }) {
  const [tab, setTab] = useState('structured');
  const baseId = useId();

  useEffect(() => {
    setTab(task === 'extract' ? 'structured' : 'raw');
  }, [task, res]);

  if (!res) {
    return (
      <section className="island lab-pad">
        <div className="island-title">{title}</div>
        <p style={{ color: 'var(--muted)', fontSize: '12.5px', margin: 0 }}>
          Run a comparison to inspect model output, RoPE state, schema validity, token stats, and latency side by side.
        </p>
      </section>
    );
  }

  const parsedEntries = res.parsed_output ? Object.entries(res.parsed_output) : [];

  return (
    <section className="island lab-pad" aria-label={title}>
      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
        <div className="chip-group">
          <span className="island-title">{title}</span>
          <span className="pill">{res.mode.toUpperCase()} · {res.active_max_context}</span>
          <span className={`pill ${res.rope_enabled ? 'ok' : ''}`}>
            {res.rope_enabled ? `RoPE ${res.rope_type} ×${res.rope_factor}` : 'No-RoPE'}
          </span>
        </div>
        {task === 'extract' && (
          <span className={`pill ${res.schema_valid ? 'ok' : 'err'}`}>
            {res.schema_valid ? <CheckCircle2 size={12} /> : <XCircle size={12} />}
            {res.schema_valid ? 'Valid' : 'Invalid'}
          </span>
        )}
      </div>

      <div className="metrics-grid">
        <div className="metric-box"><span className="k">Latency</span><span className="v">{(res.latency_ms / 1000).toFixed(2)}s</span></div>
        <div className="metric-box"><span className="k">Speed</span><span className="v">{res.tokens_per_sec.toFixed(1)} tok/s</span></div>
        <div className="metric-box"><span className="k">Peak VRAM</span><span className="v">{res.peak_vram_mb.toFixed(0)} MB</span></div>
        <div className="metric-box"><span className="k">Prompt Tok</span><span className="v">{res.prompt_tokens.toLocaleString()}{res.truncated ? '*' : ''}</span></div>
        <div className="metric-box"><span className="k">Output Tok</span><span className="v">{res.completion_tokens.toLocaleString()}</span></div>
        <div className="metric-box">
          <span className="k">Strategy</span>
          <span className="v">
            {res.context_strategy === 'chunked_retrieval' ? `RAG ${res.chunks_selected}/${res.chunks_total}` : res.context_strategy === 'truncated_direct' ? 'Truncated' : 'Direct'}
          </span>
        </div>
      </div>

      {res.warnings?.length > 0 && (
        <div className="callout">{res.warnings.join(' · ')}</div>
      )}
      {res.validation_errors?.length > 0 && (
        <div className="callout risk">{res.validation_errors.join(' · ')}</div>
      )}

      <div className="chip-group" role="tablist" aria-label={`${title} output view`}>
        {task === 'extract' && (
          <>
            <button type="button" role="tab" id={`${baseId}-${sideId}-s`} aria-selected={tab === 'structured'} className={`mini-chip ${tab === 'structured' ? 'soft-active' : ''}`} onClick={() => setTab('structured')}>Fields</button>
            <button type="button" role="tab" id={`${baseId}-${sideId}-j`} aria-selected={tab === 'json'} className={`mini-chip ${tab === 'json' ? 'soft-active' : ''}`} onClick={() => setTab('json')}>JSON</button>
          </>
        )}
        <button type="button" role="tab" id={`${baseId}-${sideId}-r`} aria-selected={tab === 'raw'} className={`mini-chip ${tab === 'raw' ? 'soft-active' : ''}`} onClick={() => setTab('raw')}>
          {task === 'extract' ? 'Raw' : 'Answer'}
        </button>
      </div>

      {tab === 'structured' && task === 'extract' && (
        <table className="kv-table">
          <tbody>
            {parsedEntries.map(([k, v]) => {
              const formatted = Array.isArray(v) ? v.join('; ') : String(v);
              const otherVal = otherParsed && k in otherParsed ? (Array.isArray(otherParsed[k]) ? otherParsed[k].join('; ') : String(otherParsed[k])) : undefined;
              const differs = otherVal !== undefined && otherVal !== formatted;
              return (
                <tr key={k} className={differs ? 'diff' : ''}>
                  <th>{k}</th>
                  <td>{formatted}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}

      {tab === 'json' && task === 'extract' && (
        <pre className="code-well" style={{ maxHeight: 360 }}>
          {res.parsed_output ? JSON.stringify(res.parsed_output, null, 2) : 'null'}
        </pre>
      )}

      {tab === 'raw' && (
        <pre className="code-well" style={{ maxHeight: 360 }}>{res.raw_output}</pre>
      )}
    </section>
  );
}

export default function App() {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [view, setView] = useState('product'); // 'product' | 'lab'
  const [theme, setTheme] = useState('dark');
  const [health, setHealth] = useState(null);
  const [samples, setSamples] = useState([]);

  const [docText, setDocText] = useState('');
  const [docName, setDocName] = useState('Sample Extended Contract');
  const [pdfUrl, setPdfUrl] = useState(null);
  const fileInputRef = useRef(null);

  const [task, setTask] = useState('extract');
  const [question, setQuestion] = useState(PRESET_QUESTIONS[2].q);
  const [leftMode, setLeftMode] = useState('base');
  const [rightMode, setRightMode] = useState('rope_lora');
  const [leftCtx, setLeftCtx] = useState(2048);
  const [rightCtx, setRightCtx] = useState(4096);
  const [allowOverflow, setAllowOverflow] = useState(true);
  const [enableRepair, setEnableRepair] = useState(true);

  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState('');
  const [compareResult, setCompareResult] = useState(null);

  // Remove preload class on mount so transitions animate smoothly after first paint
  useEffect(() => {
    const id = requestAnimationFrame(() => document.body.classList.remove('preload'));
    return () => cancelAnimationFrame(id);
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  useEffect(() => {
    return () => {
      if (pdfUrl) URL.revokeObjectURL(pdfUrl);
    };
  }, [pdfUrl]);

  useEffect(() => {
    fetch('/health')
      .then((r) => r.json())
      .then((data) => {
        setHealth(data);
        if (!data?.model_server?.adapter_loaded) setRightMode('rope');
      })
      .catch(() => setHealth({ status: 'offline' }));

    fetch('/api/samples')
      .then((r) => r.json())
      .then((data) => {
        const list = data.samples || [];
        setSamples(list);
        if (list.length > 0) {
          const ext = list.find((s) => s.id === 'extended') || list[0];
          setDocText(ext.text);
          setDocName(ext.label);
        }
      })
      .catch(() => {});
  }, []);

  const estTokens = useMemo(() => approxTokens(docText), [docText]);
  const meterPct = Math.min(100, (estTokens / 6144) * 100);
  const meterClass = estTokens > 4096 ? 'err' : estTokens > 2048 ? 'warn' : '';
  const adapterLoaded = Boolean(health?.model_server?.adapter_loaded);
  const ropeInfo = health?.model_server?.rope_scaling;
  const ropeAvailable = Boolean(ropeInfo?.enabled);
  const ropeLabel = ropeAvailable ? `${ropeInfo.rope_type} ×${ropeInfo.factor}` : 'disabled';
  const apiOnline = health?.status === 'ok';

  async function handleFileUpload(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    setError('');
    setUploading(true);
    try {
      const fd = new FormData();
      fd.append('file', file);
      const resp = await fetch('/api/upload', { method: 'POST', body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || 'Upload failed');
      setDocText(data.text);
      setDocName(file.name);
      if (pdfUrl) URL.revokeObjectURL(pdfUrl);
      if (file.name.toLowerCase().endsWith('.pdf')) {
        setPdfUrl(URL.createObjectURL(file));
      } else {
        setPdfUrl(null);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
      e.target.value = '';
    }
  }

  function loadSample(s) {
    if (pdfUrl) URL.revokeObjectURL(pdfUrl);
    setPdfUrl(null);
    setDocText(s.text);
    setDocName(s.label);
    setError('');
  }

  async function handleRunCompare() {
    if (docText.trim().length < 20) {
      setError('Please paste or upload a contract (at least 20 characters).');
      return;
    }
    if (task === 'qa' && !question.trim()) {
      setError('Please enter a question for Contract QA.');
      return;
    }
    setError('');
    setLoading(true);
    setCompareResult(null);
    try {
      const resp = await fetch('/api/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          document: docText,
          task,
          question: task === 'qa' ? question : null,
          left_mode: leftMode,
          right_mode: rightMode,
          left_context_limit: leftCtx,
          right_context_limit: rightCtx,
          max_new_tokens: task === 'extract' ? 384 : 160,
          temperature: 0.0,
          allow_overflow_fallback: allowOverflow,
          enable_repair_retry: enableRepair,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `Request failed (${resp.status})`);
      setCompareResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="studio-shell">
      <input
        ref={fileInputRef}
        type="file"
        accept=".pdf,.txt,.md"
        onChange={handleFileUpload}
        hidden
      />

      {/* Morphing Left Rail / Drawer (TokenToInk signature) */}
      <aside className={`sb ${sidebarOpen ? 'open' : ''}`} aria-label="Workspace navigation">
        {/* Collapsed 48px Vertical Rail */}
        <div className="sb-rail">
          <button
            type="button"
            className="rail-logo-btn"
            onClick={() => setSidebarOpen(true)}
            title="Expand ClauseInk sidebar"
            aria-label="Expand sidebar"
          >
            <BrandGlyph size={18} />
          </button>
          <button
            type="button"
            className="rail-icon-btn"
            onClick={() => fileInputRef.current?.click()}
            title="Upload PDF / TXT contract"
            aria-label="Upload contract"
          >
            <Plus size={16} />
          </button>
          <button
            type="button"
            className={`rail-icon-btn ${view === 'product' ? 'active' : ''}`}
            onClick={() => setView('product')}
            title="Studio (Product View)"
            aria-label="Studio view"
          >
            <Sparkles size={15} />
          </button>
          <button
            type="button"
            className={`rail-icon-btn ${view === 'lab' ? 'active' : ''}`}
            onClick={() => setView('lab')}
            title="Evaluator Lab (4-Mode Compare)"
            aria-label="Evaluator Lab view"
          >
            <FlaskConical size={15} />
          </button>
          <div className="rail-spacer" />
          <button
            type="button"
            className="rail-icon-btn"
            onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
            title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
            aria-label="Toggle color theme"
          >
            {theme === 'dark' ? <Sun size={15} /> : <Moon size={15} />}
          </button>
          <button
            type="button"
            className="rail-vertical-label"
            onClick={() => setSidebarOpen(true)}
            aria-label="Open ClauseInk menu"
          >
            CLAUSEINK
          </button>
        </div>

        {/* Expanded 284px Drawer */}
        <div className="sb-drawer">
          <div className="sb-head">
            <div className="sb-brand">
              <div className="sb-logo">
                <BrandGlyph size={19} />
              </div>
              <div>
                <div className="sb-name">ClauseInk</div>
                <div className="sb-sub">
                  <span className={`status-dot ${apiOnline ? 'ok' : 'err'}`} />
                  {apiOnline ? 'Ready' : 'Offline'}
                </div>
              </div>
            </div>
            <div className="chip-group">
              <button
                type="button"
                className="icon-chip"
                onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
                title="Toggle theme"
              >
                {theme === 'dark' ? <Sun size={14} /> : <Moon size={14} />}
              </button>
              <button
                type="button"
                className="icon-chip"
                onClick={() => setSidebarOpen(false)}
                title="Collapse sidebar"
              >
                <PanelLeftClose size={14} />
              </button>
            </div>
          </div>

          <button
            type="button"
            className="primary-pill-btn"
            onClick={() => fileInputRef.current?.click()}
          >
            <Upload size={14} />
            Upload Contract (PDF / TXT)
          </button>

          <div className="sb-card">
            <div className="sb-section-head">Workspace</div>
            <button
              type="button"
              className={`sb-item ${view === 'product' ? 'active' : ''}`}
              onClick={() => setView('product')}
            >
              <span>Studio (Product View)</span>
              <Sparkles size={13} />
            </button>
            <button
              type="button"
              className={`sb-item ${view === 'lab' ? 'active' : ''}`}
              onClick={() => setView('lab')}
            >
              <span>Evaluator Lab (4-Mode)</span>
              <FlaskConical size={13} />
            </button>
          </div>

          <div className="sb-card">
            <div className="sb-section-head">Sample Contracts</div>
            {samples.map((s) => (
              <button
                key={s.id}
                type="button"
                className={`sb-item ${docName === s.label ? 'active' : ''}`}
                onClick={() => loadSample(s)}
              >
                <span>{s.label.replace(/ \(.*\)/, '')}</span>
                <span className="sb-badge">~{(s.approx_tokens / 1000).toFixed(1)}K</span>
              </button>
            ))}
          </div>

          <div className="sb-card" style={{ marginTop: 'auto' }}>
            <div className="sb-section-head">Runtime</div>
            <div className="sb-status-row">
              <span>Engine</span>
              <span className={`sb-status-val ${apiOnline ? 'ok' : ''}`}>
                {apiOnline ? 'Ready' : health?.status || 'checking'}
              </span>
            </div>
            <div className="sb-status-row">
              <span>RoPE</span>
              <span className={`sb-status-val ${ropeAvailable ? 'ok' : ''}`}>{ropeLabel}</span>
            </div>
            <div className="sb-status-row">
              <span>LoRA</span>
              <span className={`sb-status-val ${adapterLoaded ? 'ok' : ''}`}>
                {adapterLoaded ? 'Loaded' : 'Off'}
              </span>
            </div>
            {health?.model_server?.device && (
              <div className="sb-status-row">
                <span>Device</span>
                <span className="sb-status-val">
                  {health.model_server.device.toUpperCase()}
                  {health.model_server.quantized_4bit ? ' 4-bit' : ''}
                </span>
              </div>
            )}
          </div>
        </div>
      </aside>

      {/* Main Content Stage */}
      <main className="stage">
        {error && <div className="error-toast" role="alert">{error}</div>}

        {view === 'product' ? (
          <ProductView
            docText={docText}
            setDocText={setDocText}
            pdfUrl={pdfUrl}
            docName={docName}
            onUpload={handleFileUpload}
            uploading={uploading}
            apiOnline={apiOnline}
          />
        ) : (
          <div className="lab-scroll">
            <div className="lab-controls">
              <section className="island lab-pad">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 6 }}>
                  <span className="island-title">Evaluator Lab — Contract Input</span>
                  <div className="chip-group">
                    {samples.map((s) => (
                      <button key={s.id} type="button" className={`mini-chip ${docName === s.label ? 'soft-active' : ''}`} onClick={() => loadSample(s)}>
                        {s.id === 'short' ? '1.1K' : s.id === 'extended' ? '3.3K' : '5.1K'}
                      </button>
                    ))}
                    <label className="mini-chip" style={{ cursor: 'pointer' }}>
                      <Upload size={12} />
                      Upload
                      <input type="file" accept=".txt,.md,.pdf" onChange={handleFileUpload} hidden />
                    </label>
                  </div>
                </div>
                <textarea className="lab-textarea" value={docText} onChange={(e) => setDocText(e.target.value)} />
                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '10.5px', color: 'var(--muted)', marginBottom: 4 }}>
                    <span>{docText.length.toLocaleString()} chars</span>
                    <span>~{estTokens.toLocaleString()} / 6,144 tokens</span>
                  </div>
                  <div className="token-track">
                    <div className={`token-fill ${meterClass}`} style={{ width: `${meterPct}%` }} />
                  </div>
                </div>
              </section>

              <section className="island lab-pad">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span className="island-title">4-Mode Comparison</span>
                  <div className="chip-group">
                    <button type="button" className={`mini-chip ${task === 'extract' ? 'soft-active' : ''}`} onClick={() => setTask('extract')}>Extract</button>
                    <button type="button" className={`mini-chip ${task === 'qa' ? 'soft-active' : ''}`} onClick={() => setTask('qa')}>QA</button>
                  </div>
                </div>

                {task === 'qa' && (
                  <div>
                    <input className="lab-input" value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="Ask a question..." />
                    <div className="chip-group" style={{ marginTop: 6 }}>
                      {PRESET_QUESTIONS.map((p) => (
                        <button key={p.label} type="button" className="mini-chip" onClick={() => setQuestion(p.q)}>{p.label}</button>
                      ))}
                    </div>
                  </div>
                )}

                <div className="lab-two-col">
                  <div>
                    <label className="field-label" htmlFor="left-mode">Left Mode</label>
                    <select id="left-mode" className="lab-select" value={leftMode} onChange={(e) => setLeftMode(e.target.value)}>
                      <option value="base">Base (No-RoPE)</option>
                      <option value="rope" disabled={!ropeAvailable}>Base + RoPE ({ropeLabel})</option>
                      <option value="lora" disabled={!adapterLoaded}>LoRA (No-RoPE)</option>
                      <option value="rope_lora" disabled={!adapterLoaded || !ropeAvailable}>LoRA + RoPE ({ropeLabel})</option>
                    </select>
                  </div>
                  <div>
                    <label className="field-label" htmlFor="right-mode">Right Mode</label>
                    <select id="right-mode" className="lab-select" value={rightMode} onChange={(e) => setRightMode(e.target.value)}>
                      <option value="base">Base (No-RoPE)</option>
                      <option value="rope" disabled={!ropeAvailable}>Base + RoPE ({ropeLabel})</option>
                      <option value="lora" disabled={!adapterLoaded}>LoRA (No-RoPE)</option>
                      <option value="rope_lora" disabled={!adapterLoaded || !ropeAvailable}>LoRA + RoPE ({ropeLabel})</option>
                    </select>
                  </div>
                </div>

                <div className="lab-two-col">
                  <div>
                    <label className="field-label" htmlFor="left-ctx">Left Budget</label>
                    <select id="left-ctx" className="lab-select" value={leftCtx} onChange={(e) => setLeftCtx(Number(e.target.value))}>
                      {CONTEXT_OPTIONS.map((v) => <option key={v} value={v}>{v.toLocaleString()} tok</option>)}
                    </select>
                  </div>
                  <div>
                    <label className="field-label" htmlFor="right-ctx">Right Budget</label>
                    <select id="right-ctx" className="lab-select" value={rightCtx} onChange={(e) => setRightCtx(Number(e.target.value))}>
                      {CONTEXT_OPTIONS.map((v) => <option key={v} value={v}>{v.toLocaleString()} tok</option>)}
                    </select>
                  </div>
                </div>

                <div className="lab-check-row">
                  <label><input type="checkbox" checked={allowOverflow} onChange={(e) => setAllowOverflow(e.target.checked)} /> Chunked RAG overflow</label>
                  <label><input type="checkbox" checked={enableRepair} onChange={(e) => setEnableRepair(e.target.checked)} /> Auto JSON repair</label>
                </div>

                <button type="button" className="primary-pill-btn" onClick={handleRunCompare} disabled={loading || !apiOnline}>
                  {loading ? <Loader2 size={14} className="spin" /> : <Play size={14} />}
                  {loading ? 'Running Comparison...' : 'Run Comparison'}
                </button>
              </section>
            </div>

            {compareResult && (
              <div className="compare-banner">
                <span>
                  <strong>Delta (Right − Left):</strong>{' '}
                  Latency {compareResult.delta_latency_ms >= 0 ? '+' : ''}{(compareResult.delta_latency_ms / 1000).toFixed(2)}s · Prompt tokens {compareResult.delta_prompt_tokens >= 0 ? '+' : ''}{compareResult.delta_prompt_tokens}
                </span>
                <span style={{ color: 'var(--muted)' }}>Green-tinted rows differ between Left and Right.</span>
              </div>
            )}

            <div className="compare-grid">
              <ResultCard title="Left" res={compareResult?.left} otherParsed={compareResult?.right?.parsed_output} task={task} sideId="left" />
              <ResultCard title="Right" res={compareResult?.right} otherParsed={compareResult?.left?.parsed_output} task={task} sideId="right" />
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
