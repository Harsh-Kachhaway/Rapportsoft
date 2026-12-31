import React, { useEffect, useId, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  FileText,
  Loader2,
  Play,
  Upload,
  XCircle,
} from 'lucide-react';

const PRESET_QUESTIONS = [
  { label: 'Vendor & Date (Start)', q: 'Who is the vendor and what is the effective date of this agreement?' },
  { label: 'SLA & Breach (Middle)', q: 'What monthly SLA uptime is guaranteed, and within how many hours must a data breach be reported?' },
  { label: 'Law & Liability (End)', q: 'What is the governing law, termination notice period, and limitation of liability cap?' },
];

const CONTEXT_OPTIONS = [2048, 4096, 6144];

function approxTokens(text) {
  return Math.max(0, Math.round((text || '').length / 3.8));
}

function ResultCard({ title, res, otherParsed, task, sideId }) {
  const [tab, setTab] = useState('structured');
  const baseId = useId();

  useEffect(() => {
    setTab(task === 'extract' ? 'structured' : 'raw');
  }, [task, res]);

  if (!res) {
    return (
      <section className="card">
        <div className="result-head">
          <div className="result-title">{title}</div>
        </div>
        <p style={{ color: 'var(--muted)', fontSize: '0.86rem', margin: 0 }}>
          Run a comparison to inspect model output, schema validity, token stats, and latency side by side.
        </p>
      </section>
    );
  }

  const parsedEntries = res.parsed_output ? Object.entries(res.parsed_output) : [];

  return (
    <section className="card" aria-label={title}>
      <div className="result-head">
        <div className="result-title">
          <span>{title}</span>
          <span className="pill">{res.mode.toUpperCase()} · {res.active_max_context} tok</span>
          <span className={`pill ${res.rope_enabled ? 'ok' : ''}`}>
            {res.rope_enabled
              ? `RoPE: ${res.rope_type} ×${res.rope_factor} (scale ${res.attention_scaling})`
              : 'No-RoPE (native)'}
          </span>
        </div>
        {task === 'extract' && (
          <span className={`pill ${res.schema_valid ? 'ok' : 'err'}`}>
            {res.schema_valid ? <CheckCircle2 size={14} /> : <XCircle size={14} />}
            {res.schema_valid ? 'Schema Valid' : 'Schema Invalid'}
            {res.repair_attempted ? ' (after repair)' : ''}
          </span>
        )}
      </div>

      <div className="metrics-grid">
        <div className="metric-box">
          <span className="k">Latency</span>
          <span className="v">{(res.latency_ms / 1000).toFixed(2)}s</span>
        </div>
        <div className="metric-box">
          <span className="k">Speed</span>
          <span className="v">{res.tokens_per_sec.toFixed(1)} tok/s</span>
        </div>
        <div className="metric-box">
          <span className="k">Peak VRAM</span>
          <span className="v">{res.peak_vram_mb.toFixed(0)} MB</span>
        </div>
        <div className="metric-box">
          <span className="k">Prompt Tokens</span>
          <span className="v">
            {res.prompt_tokens.toLocaleString()}
            {res.truncated ? ' (trunc)' : ''}
          </span>
        </div>
        <div className="metric-box">
          <span className="k">Output Tokens</span>
          <span className="v">{res.completion_tokens.toLocaleString()}</span>
        </div>
        <div className="metric-box">
          <span className="k">Strategy</span>
          <span className="v">
            {res.context_strategy === 'chunked_retrieval'
              ? `RAG ${res.chunks_selected}/${res.chunks_total}`
              : res.context_strategy === 'truncated_direct'
              ? 'Truncated'
              : 'Direct'}
          </span>
        </div>
      </div>

      {res.warnings?.length > 0 && (
        <ul className="warning-list">
          {res.warnings.map((w, i) => (
            <li key={i}>{w}</li>
          ))}
        </ul>
      )}

      {res.validation_errors?.length > 0 && (
        <ul className="err-list">
          {res.validation_errors.map((e, i) => (
            <li key={i}>{e}</li>
          ))}
        </ul>
      )}

      <div className="tablist" role="tablist" aria-label={`${title} output view`}>
        {task === 'extract' && (
          <button
            type="button"
            role="tab"
            id={`${baseId}-${sideId}-tab-structured`}
            aria-selected={tab === 'structured'}
            onClick={() => setTab('structured')}
          >
            Parsed Fields
          </button>
        )}
        {task === 'extract' && (
          <button
            type="button"
            role="tab"
            id={`${baseId}-${sideId}-tab-json`}
            aria-selected={tab === 'json'}
            onClick={() => setTab('json')}
          >
            JSON
          </button>
        )}
        <button
          type="button"
          role="tab"
          id={`${baseId}-${sideId}-tab-raw`}
          aria-selected={tab === 'raw'}
          onClick={() => setTab('raw')}
        >
          {task === 'extract' ? 'Raw Output' : 'Answer'}
        </button>
      </div>

      {task === 'extract' && (
        <div
          role="tabpanel"
          aria-labelledby={`${baseId}-${sideId}-tab-structured`}
          hidden={tab !== 'structured'}
        >
          <div className="panel-inner">
            {parsedEntries.length === 0 ? (
              <p style={{ color: 'var(--muted)', fontSize: '0.84rem', margin: 0 }}>
                No valid JSON object could be parsed from this response.
              </p>
            ) : (
              <table className="kv-table">
                <tbody>
                  {parsedEntries.map(([k, v]) => {
                    const formatted = Array.isArray(v) ? v.join('; ') : String(v);
                    const otherFormatted = otherParsed && k in otherParsed
                      ? (Array.isArray(otherParsed[k]) ? otherParsed[k].join('; ') : String(otherParsed[k]))
                      : undefined;
                    const differs = otherFormatted !== undefined && otherFormatted !== formatted;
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
          </div>
        </div>
      )}

      {task === 'extract' && (
        <div
          role="tabpanel"
          aria-labelledby={`${baseId}-${sideId}-tab-json`}
          hidden={tab !== 'json'}
        >
          <div className="panel-inner">
            <pre className="code-block">
              {res.parsed_output ? JSON.stringify(res.parsed_output, null, 2) : 'null'}
            </pre>
          </div>
        </div>
      )}

      <div
        role="tabpanel"
        aria-labelledby={`${baseId}-${sideId}-tab-raw`}
        hidden={tab !== 'raw'}
      >
        <div className="panel-inner">
          <pre className="code-block">{res.raw_output}</pre>
        </div>
      </div>
    </section>
  );
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [samples, setSamples] = useState([]);
  const [docText, setDocText] = useState('');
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

  useEffect(() => {
    fetch('/health')
      .then((r) => r.json())
      .then((data) => {
        setHealth(data);
        const adapterLoaded = Boolean(data?.model_server?.adapter_loaded);
        if (!adapterLoaded) {
          setRightMode('rope');
        }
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
  const modelId = health?.model_server?.model_id || 'Qwen/Qwen2.5-3B-Instruct';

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
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
      e.target.value = '';
    }
  }

  async function handleRunCompare() {
    if (docText.trim().length < 20) {
      setError('Please paste or upload a contract with at least 20 characters.');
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
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>Contract &amp; SLA AI Assistant</h1>
          <p>
            {modelId} · LangChain Orchestration · Side-by-Side Adaptation Comparison
          </p>
        </div>
        <div className="status-pills">
          <span className={`pill ${health?.status === 'ok' ? 'ok' : 'err'}`}>
            <Activity size={14} />
            API: {health?.status || 'checking'}
          </span>
          <span className={`pill ${ropeAvailable ? 'ok' : 'warn'}`}>
            RoPE: {ropeLabel}
          </span>
          <span className={`pill ${adapterLoaded ? 'ok' : 'warn'}`}>
            {adapterLoaded ? <CheckCircle2 size={14} /> : <AlertTriangle size={14} />}
            LoRA: {adapterLoaded ? 'Loaded' : 'Not Mounted (Base/RoPE Only)'}
          </span>
          {health?.model_server?.device && (
            <span className="pill">
              {health.model_server.device.toUpperCase()}
              {health.model_server.quantized_4bit ? ' · 4-bit NF4' : ''}
            </span>
          )}
        </div>
      </header>

      {error && <div className="error-banner" role="alert">{error}</div>}

      <div className="controls-grid">
        <section className="card">
          <div className="section-head">
            <h2><FileText size={16} style={{ verticalAlign: '-3px', marginRight: '0.35rem' }} />Contract Document</h2>
            <label className="upload-label">
              {uploading ? <Loader2 size={14} className="spin" /> : <Upload size={14} />}
              Upload .txt / .pdf
              <input type="file" accept=".txt,.md,.pdf" onChange={handleFileUpload} />
            </label>
          </div>

          <div className="sample-row">
            {samples.map((s) => (
              <button
                key={s.id}
                type="button"
                className="btn"
                onClick={() => setDocText(s.text)}
                title={s.description}
              >
                {s.label}
              </button>
            ))}
          </div>

          <textarea
            aria-label="Contract text"
            value={docText}
            onChange={(e) => setDocText(e.target.value)}
            placeholder="Paste a commercial contract / SaaS SLA here, upload a PDF/TXT, or pick a sample above..."
          />

          <div className="token-meter">
            <div className="token-meta">
              <span>{docText.length.toLocaleString()} chars</span>
              <span>~{estTokens.toLocaleString()} tokens (est.)</span>
            </div>
            <div className="meter-track">
              <div className={`meter-fill ${meterClass}`} style={{ width: `${meterPct}%` }} />
            </div>
            <div className="meter-markers">
              <span>0</span>
              <span>2K (tight budget)</span>
              <span>4K (default VRAM cap)</span>
              <span>6K+ (overflow RAG)</span>
            </div>
          </div>
        </section>

        <section className="card">
          <div className="section-head">
            <h2>Task &amp; Comparison Settings</h2>
          </div>

          <div className="form-stack">
            <div>
              <span className="field-label">Task</span>
              <div className="tablist" role="tablist" aria-label="Task type">
                <button
                  type="button"
                  role="tab"
                  aria-selected={task === 'extract'}
                  onClick={() => setTask('extract')}
                >
                  Structured Extraction (JSON)
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={task === 'qa'}
                  onClick={() => setTask('qa')}
                >
                  Contract QA
                </button>
              </div>
            </div>

            {task === 'qa' && (
              <div>
                <label className="field-label" htmlFor="qa-input">Question</label>
                <input
                  id="qa-input"
                  type="text"
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  placeholder="Ask a question about this contract..."
                />
                <div className="preset-row">
                  {PRESET_QUESTIONS.map((p) => (
                    <button
                      key={p.label}
                      type="button"
                      className="chip"
                      onClick={() => setQuestion(p.q)}
                    >
                      {p.label}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className="mode-row">
              <div>
                <label className="field-label" htmlFor="left-mode">Left Panel Model</label>
                <select id="left-mode" value={leftMode} onChange={(e) => setLeftMode(e.target.value)}>
                  <option value="base">Base (No-RoPE)</option>
                  <option value="rope" disabled={!ropeAvailable}>
                    Base + RoPE ({ropeLabel})
                  </option>
                  <option value="lora" disabled={!adapterLoaded}>
                    LoRA (No-RoPE) {!adapterLoaded ? '(not mounted)' : ''}
                  </option>
                  <option value="rope_lora" disabled={!adapterLoaded || !ropeAvailable}>
                    LoRA + RoPE ({ropeLabel}) {!adapterLoaded ? '(not mounted)' : ''}
                  </option>
                </select>
              </div>
              <div>
                <label className="field-label" htmlFor="right-mode">Right Panel Model</label>
                <select id="right-mode" value={rightMode} onChange={(e) => setRightMode(e.target.value)}>
                  <option value="base">Base (No-RoPE)</option>
                  <option value="rope" disabled={!ropeAvailable}>
                    Base + RoPE ({ropeLabel})
                  </option>
                  <option value="lora" disabled={!adapterLoaded}>
                    LoRA (No-RoPE) {!adapterLoaded ? '(not mounted)' : ''}
                  </option>
                  <option value="rope_lora" disabled={!adapterLoaded || !ropeAvailable}>
                    LoRA + RoPE ({ropeLabel}) {!adapterLoaded ? '(not mounted)' : ''}
                  </option>
                </select>
              </div>
            </div>

            <div className="mode-row">
              <div>
                <label className="field-label" htmlFor="left-ctx">Left Token Budget</label>
                <select id="left-ctx" value={leftCtx} onChange={(e) => setLeftCtx(Number(e.target.value))}>
                  {CONTEXT_OPTIONS.map((v) => (
                    <option key={v} value={v}>{v.toLocaleString()} tokens</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="field-label" htmlFor="right-ctx">Right Token Budget</label>
                <select id="right-ctx" value={rightCtx} onChange={(e) => setRightCtx(Number(e.target.value))}>
                  {CONTEXT_OPTIONS.map((v) => (
                    <option key={v} value={v}>{v.toLocaleString()} tokens</option>
                  ))}
                </select>
              </div>
            </div>

            <div className="checkbox-row">
              <label>
                <input
                  type="checkbox"
                  checked={allowOverflow}
                  onChange={(e) => setAllowOverflow(e.target.checked)}
                />
                Overflow chunked retrieval
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={enableRepair}
                  onChange={(e) => setEnableRepair(e.target.checked)}
                />
                Auto JSON repair retry
              </label>
            </div>

            <button
              type="button"
              className="btn btn-primary"
              onClick={handleRunCompare}
              disabled={loading || health?.status === 'offline'}
            >
              {loading ? <Loader2 size={16} className="spin" /> : <Play size={16} />}
              {loading ? 'Running Side-by-Side Comparison...' : 'Run Comparison'}
            </button>
          </div>
        </section>
      </div>

      {compareResult && (
        <div className="compare-banner">
          <span>
            <strong>Delta (Right − Left):</strong>{' '}
            Latency {compareResult.delta_latency_ms >= 0 ? '+' : ''}
            {(compareResult.delta_latency_ms / 1000).toFixed(2)}s · Prompt tokens{' '}
            {compareResult.delta_prompt_tokens >= 0 ? '+' : ''}
            {compareResult.delta_prompt_tokens}
          </span>
          <span style={{ color: 'var(--muted)' }}>
            Highlighted rows differ between Left and Right extractions.
          </span>
        </div>
      )}

      <div className="compare-grid">
        <ResultCard
          title="Left Panel"
          res={compareResult?.left}
          otherParsed={compareResult?.right?.parsed_output}
          task={task}
          sideId="left"
        />
        <ResultCard
          title="Right Panel"
          res={compareResult?.right}
          otherParsed={compareResult?.left?.parsed_output}
          task={task}
          sideId="right"
        />
      </div>
    </div>
  );
}
