import { StrictMode, useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  Activity, AudioLines, ChevronDown, ChevronLeft, ChevronRight, CircleAlert, Clock3, Database, FileUp,
  FlaskConical, MoonStar, Radar, Sun, TimerReset, Upload, Waves,
} from 'lucide-react'
import '@fontsource-variable/inter'
import '@fontsource-variable/space-grotesk'
import { readFeatureFile } from './input.js'
import './styles.css'

const empty = { status: 'idle' }
const pct = (value) => `${(100 * value).toFixed(1)}%`

function clock(seconds) {
  return [Math.floor(seconds / 3600), Math.floor((seconds % 3600) / 60), seconds % 60]
    .map((number) => String(number).padStart(2, '0')).join(':')
}

function offset(index, count, epochSeconds) {
  const seconds = (count - 1 - index) * epochSeconds
  if (seconds === 0) return 'Now'
  const minutes = Math.floor(seconds / 60)
  return [minutes && `${minutes} min`, seconds % 60 && `${seconds % 60} s`].filter(Boolean).join(' ') + ' ago'
}

async function api(path, options) {
  const response = await fetch(`/api${path}`, options)
  const body = await response.json().catch(() => null)
  if (!response.ok || !body) {
    const detail = body?.detail
    throw new Error(typeof detail === 'string' ? detail : 'The inference service could not complete this request.')
  }
  return body
}

function Banner({ children, retry }) {
  return <div className="error-banner" role="alert">
    <CircleAlert size={18} aria-hidden="true" /><span>{children}</span>
    {retry && <button className="text-button" onClick={retry}>Retry</button>}
  </div>
}

function Select({ id, label, value, change, options, disabled = false }) {
  return <div className="field">
    <label htmlFor={id}>{label}</label>
    <div className="select-wrap">
      <select id={id} value={value} onChange={(event) => change(event.target.value)} disabled={disabled}>
        {options.map(([key, text]) => <option key={key} value={key}>{text}</option>)}
      </select>
      <ChevronDown size={17} aria-hidden="true" />
    </div>
  </div>
}

function RecordingControls({ recordings, record, end, index, setIndex, choose, historySeconds, isReady }) {
  const ends = record?.window_ends_sec ?? []
  if (!isReady) return <p className="muted">Loading held-out recordings…</p>
  if (!ends.length) return <p className="muted">No held-out windows are available. You can still upload an EEG window.</p>
  // Move by one full window, stopping at the first or last available one.
  const jump = (direction) => {
    const target = end + direction * historySeconds
    const next = direction > 0 ? ends.findIndex((seconds) => seconds >= target) : ends.findLastIndex((seconds) => seconds <= target)
    setIndex(next >= 0 ? next : direction > 0 ? ends.length - 1 : 0)
  }
  return <div className="recording-controls">
    <Select id="recording" label="Held-out recording" value={record.id} change={choose}
      options={recordings.map((item) => [item.id, item.id])} />
    <Select id="window" label="Window end from recording start" value={index} change={(value) => setIndex(Number(value))}
      options={ends.map((seconds, i) => [i, clock(seconds)])} />
    <div className="window-nav">
      <button disabled={index === 0} onClick={() => jump(-1)}><ChevronLeft size={17} aria-hidden="true" />Back {historySeconds / 60} min</button>
      <button disabled={index >= ends.length - 1} onClick={() => jump(1)}>Next {historySeconds / 60} min<ChevronRight size={17} aria-hidden="true" /></button>
    </div>
    <label className="sr-only" htmlFor="window-position">Window position</label>
    <input id="window-position" className="scrubber" type="range" min="0" max={ends.length - 1} value={index}
      aria-valuetext={clock(end)} onChange={(event) => setIndex(Number(event.target.value))} />
    <div className="scrubber-labels"><span>{clock(ends[0])}</span><span>{clock(ends.at(-1))}</span></div>
    <div className="window-range">
      <Clock3 size={18} aria-hidden="true" />
      <div><span>EEG used for this prediction</span><strong>{clock(end - historySeconds)} – {clock(end)}</strong></div>
    </div>
  </div>
}

function UploadControls({ schema, request, upload, ready }) {
  const input = useRef(null)
  const [dragging, setDragging] = useState(false)
  return <div className="upload-controls">
    <button className={`drop-zone${dragging ? ' dragging' : ''}`} onClick={() => input.current.click()} disabled={!ready}
      onDragOver={(event) => { event.preventDefault(); if (ready) setDragging(true) }}
      onDragLeave={() => setDragging(false)} onDrop={(event) => {
        event.preventDefault()
        setDragging(false)
        if (ready && event.dataTransfer.files[0]) upload(event.dataTransfer.files[0])
      }}>
      <FileUp size={25} aria-hidden="true" />
      <strong>{request.fileName || 'Choose an EEG window'}</strong>
      <span>{request.status === 'loading' ? 'Analyzing window…' : 'Drop a CSV or NumPy file here'}</span>
    </button>
    <input ref={input} type="file" accept=".csv,.npy" aria-label="Upload an EEG window" hidden
      onChange={(event) => {
        const file = event.target.files[0]
        event.target.value = ''
        if (file) upload(file)
      }} />
    <p className="muted">Use {schema ? `${schema.shape[0]} rows of ${schema.shape[1]}` : 'rows of'} unscaled EEG features in chronological order, with the most recent epoch last.</p>
    {schema && <details>
      <summary>Feature column order</summary>
      <ol className="feature-list">{schema.feature_names.map((name) => <li key={name}>{name}</li>)}</ol>
    </details>}
  </div>
}

function Stat({ label, value, note, icon: Icon, tone = 'neutral', children }) {
  return <section className={`stat panel ${tone}`}>
    <div className="stat-top"><span>{label}</span><div className="stat-icon"><Icon size={19} aria-hidden="true" /></div></div>
    <div className="stat-value">{value}</div>
    <p>{note}</p>
    {children}
  </section>
}

function PanelTitle({ icon: Icon, title, description }) {
  return <div className="panel-title">
    <div className="panel-icon"><Icon size={19} aria-hidden="true" /></div>
    <div><h2>{title}</h2>{description && <p>{description}</p>}</div>
  </div>
}

const SCALE = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]

/** EEG strength as a monitor-style trace, colored by the model's sleep or wake decision. */
function Timeline({ result, epochSeconds, status }) {
  const [inspected, inspect] = useState(null)
  const asleep = result?.asleep_probabilities ?? []
  const count = asleep.length
  const index = inspected ?? count - 1
  const threshold = result?.state_threshold ?? 0.5
  // Band powers arrive as log1p(µV²). Their sum is the total EEG power, drawn on a log scale.
  const strength = (result?.eeg_log_power ?? []).map((bands) => bands.reduce((sum, value) => sum + Math.expm1(value), 0))
  const logs = strength.map((value) => Math.log(Math.max(value, 0.1)))
  const middle = (Math.min(...logs) + Math.max(...logs)) / 2
  const span = Math.max(2, (Math.max(...logs) - Math.min(...logs)) * 1.25)
  const height = (log) => 50 + 100 * (log - middle) / span
  const ticks = SCALE.filter((tick) => height(Math.log(tick)) > 4 && height(Math.log(tick)) < 96)
  // One mark every five minutes, counted back from now.
  const marks = Array.from({ length: Math.floor(count * epochSeconds / 300) + 1 }, (_, i) => i * 5).reverse()
  const across = (minutes) => Math.max(0, (count - 0.5 - minutes * 60 / epochSeconds) / count * 100)
  const runs = []
  asleep.forEach((value, i) => {
    const state = value >= threshold ? 'sleep' : 'wake'
    const point = `${i + 0.5},${100 - height(logs[i])}`
    if (runs.at(-1)?.state === state) runs.at(-1).points.push(point)
    else runs.push({ state, points: i ? [`${i - 0.5},${100 - height(logs[i - 1])}`, point] : [point] })
  })
  const select = (next) => inspect(Math.min(count - 1, Math.max(0, next)))
  const point = (event) => {
    const box = event.currentTarget.getBoundingClientRect()
    select(Math.floor((event.clientX - box.left) / box.width * count))
  }
  const state = asleep[index] >= threshold ? 'Asleep' : 'Awake'
  const value = strength[index] >= 10 ? Math.round(strength[index]).toLocaleString('en-US') : strength[index]?.toFixed(1)
  const when = offset(index, count, epochSeconds)
  return <section className="panel chart-panel" aria-labelledby="timeline-title">
    <div className="panel-head">
      <div className="panel-title">
        <div className="panel-icon"><Activity size={19} aria-hidden="true" /></div>
        <div><h2 id="timeline-title">Brain activity</h2><p>EEG strength in µV², over the last {count ? count * epochSeconds / 60 : 30} minutes</p></div>
      </div>
      <div className="legend"><span><i className="legend-sleep" />Asleep</span><span><i className="legend-wake" />Awake</span></div>
    </div>
    {count ? <>
      <div className="monitor">
        <div className="monitor-scale" aria-hidden="true">{ticks.map((tick) => <span key={tick}
          style={{ bottom: `${height(Math.log(tick))}%` }}>{tick.toLocaleString('en-US')}</span>)}</div>
        <div className="monitor-screen" role="slider" tabIndex={0} aria-label="Brain activity, selected time"
          aria-valuemin={0} aria-valuemax={count - 1} aria-valuenow={index}
          aria-valuetext={`${when}, ${value} square microvolts, ${state}, ${pct(asleep[index])} sleep probability`}
          onPointerMove={point} onPointerDown={point} onPointerLeave={() => inspect(null)}
          onKeyDown={(event) => {
            const next = { ArrowLeft: index - 1, ArrowRight: index + 1, Home: 0, End: count - 1 }[event.key]
            if (next === undefined) return
            event.preventDefault()
            select(next)
          }}>
          {ticks.map((tick) => <i key={tick} className="monitor-line" aria-hidden="true" style={{ bottom: `${height(Math.log(tick))}%` }} />)}
          {marks.map((minutes) => <i key={minutes} className="monitor-mark" aria-hidden="true" style={{ left: `${across(minutes)}%` }} />)}
          <svg viewBox={`0 0 ${count} 100`} preserveAspectRatio="none" aria-hidden="true">
            {runs.map((run, i) => <polyline key={i} className={run.state} points={run.points.join(' ')} />)}
          </svg>
          <i className="monitor-cursor" aria-hidden="true" style={{ left: `${(index + 0.5) / count * 100}%` }} />
          <i className={`monitor-dot ${state === 'Asleep' ? 'sleep' : 'wake'}`} aria-hidden="true"
            style={{ left: `${(index + 0.5) / count * 100}%`, bottom: `${height(logs[index])}%` }} />
        </div>
        <div className="monitor-times" aria-hidden="true">
          {marks.map((minutes) => <span key={minutes} style={{ left: `${across(minutes)}%` }}>{minutes ? `${minutes} min` : 'Now'}</span>)}
        </div>
      </div>
      <div className="chart-foot"><span><strong>{when}</strong> · {value} µV²</span>
        <span><strong>{state}</strong> · {pct(asleep[index])} sleep probability</span></div>
    </> : <div className="chart-placeholder"><AudioLines size={30} aria-hidden="true" />
      <p>{status === 'loading' ? 'Analyzing EEG window…' : 'Select a recording or upload a window to see its timeline.'}</p>
    </div>}
  </section>
}

// Conventional hypnogram order, from awake at the top to deep sleep at the bottom.
const STAGE_ROWS = ['Wake', 'REM', 'N1', 'N2', 'N3']
const STAGE_TITLES = { Wake: 'Awake', REM: 'Dreaming (REM)', N1: 'Falling asleep', N2: 'Light sleep', N3: 'Deep sleep' }

function StageTimeline({ result, epochSeconds }) {
  const [inspected, inspect] = useState(null)
  if (!result) return null
  const { stage_probabilities: probabilities, stage_names: names } = result
  const predictions = probabilities.map((row) => row.indexOf(Math.max(...row)))
  const index = inspected ?? predictions.length - 1
  const describe = (i) => `${offset(i, predictions.length, epochSeconds)}, ${STAGE_TITLES[names[predictions[i]]]}, ${pct(probabilities[i][predictions[i]])} confidence`
  return <section className="panel stage-panel" aria-labelledby="stage-title">
    <div className="panel-head">
      <div className="panel-title">
        <div className="panel-icon"><Activity size={19} aria-hidden="true" /></div>
        <div><h2 id="stage-title">Predicted sleep stage</h2><p>Most likely stage for each {epochSeconds}-second epoch</p></div>
      </div>
    </div>
    <div className="hypnogram" style={{ '--epochs': predictions.length }}>
      <div className="hypnogram-labels" aria-hidden="true">{STAGE_ROWS.map((name) => <span key={name}>{STAGE_TITLES[name]}</span>)}</div>
      <div className="hypnogram-plot" role="group" aria-label="Predicted sleep stages" onMouseLeave={() => inspect(null)}>
        {predictions.map((stage, i) => <button key={i} className="hypnogram-epoch" aria-pressed={i === index}
          onMouseEnter={() => inspect(i)} onFocus={() => inspect(i)} onClick={() => inspect(i)} aria-label={describe(i)}>
          <span className={`stage-${stage}`} style={{ gridRow: STAGE_ROWS.indexOf(names[stage]) + 1 }} />
        </button>)}
      </div>
    </div>
    <div className="stage-axis"><span>{offset(0, predictions.length, epochSeconds)}</span><span>Now</span></div>
    <p className="stage-current">{index === predictions.length - 1 ? 'Current stage' : `Stage at ${offset(index, predictions.length, epochSeconds)}`}: <strong>{STAGE_TITLES[names[predictions[index]]]}</strong>
      <span> · {pct(probabilities[index][predictions[index]])} classifier confidence</span></p>
  </section>
}

function Forecast({ result, status }) {
  const forecast = result?.forecast
  return <section className="panel forecast-panel">
    <div className="panel-head"><PanelTitle icon={TimerReset} title="Awakening forecast" description="Chance of a sustained awakening within each time limit" /></div>
    {forecast ? <>
      <div className="forecast-grid">
        {forecast.within.map(({ minutes, probability }) => <div key={minutes} className="forecast-limit">
          <span>Within {minutes} min</span>
          <strong>{pct(probability)}</strong>
          <div className="bin-track" aria-hidden="true"><span style={{ width: `${probability * 100}%` }} /></div>
        </div>)}
      </div>
      <p className="forecast-note">No awakening within 60 min: <strong>{pct(forecast.bins.at(-1).probability)}</strong></p>
    </> : <div className="forecast-empty"><MoonStar size={21} aria-hidden="true" />
      <span>{result ? 'Forecasts appear when the model predicts that the person is asleep.' :
        status === 'loading' ? 'Analyzing EEG window…' : 'Select an EEG window to start.'}</span>
    </div>}
  </section>
}

function App() {
  const [source, setSource] = useState('recording')
  const [context, setContext] = useState(null)
  const [contextError, setContextError] = useState('')
  const [contextRevision, refreshContext] = useState(0)
  const [recordId, setRecordId] = useState('')
  const [index, setIndex] = useState(0)
  const [request, setRequest] = useState(empty)
  const [uploadRequest, setUploadRequest] = useState(empty)
  const [requestRevision, retryRecording] = useState(0)
  const uploadController = useRef(null)

  useEffect(() => {
    const controller = new AbortController()
    const options = { signal: controller.signal }
    Promise.all([api('/model', options), api('/v1/schema', options), api('/v1/demo/recordings', options)])
      .then(([model, schema, catalog]) => {
        if (controller.signal.aborted) return
        setContext({ model, schema, recordings: catalog.recordings })
        const first = catalog.recordings[0]
        if (first) {
          setRecordId(first.id)
          setIndex(Math.floor(first.window_ends_sec.length / 2))
        }
      })
      .catch((error) => { if (!controller.signal.aborted) setContextError(error.message) })
    return () => controller.abort()
  }, [contextRevision])

  const recordings = context?.recordings ?? []
  const record = recordings.find((item) => item.id === recordId)
  const end = record?.window_ends_sec[index]
  const key = end === undefined ? '' : `${recordId}/${end}`
  const epochSeconds = context?.schema.epoch_seconds ?? 30
  const historySeconds = (context?.schema.shape[0] ?? 10) * epochSeconds

  useEffect(() => {
    if (source !== 'recording' || !key) return undefined
    const controller = new AbortController()
    const timer = setTimeout(() => {
      setRequest((previous) => previous.key === key && previous.result ? previous : { status: 'loading', key })
      api(`/v1/demo/recordings/${encodeURIComponent(recordId)}/${end}/prediction`, { signal: controller.signal })
        .then((result) => { if (!controller.signal.aborted) setRequest({ status: 'ready', key, result }) })
        .catch((error) => { if (!controller.signal.aborted) setRequest({ status: 'error', key, error: error.message }) })
    }, 130)
    return () => { clearTimeout(timer); controller.abort() }
  }, [source, recordId, end, key, requestRevision])

  useEffect(() => () => uploadController.current?.abort(), [])

  async function upload(file) {
    uploadController.current?.abort()
    const controller = new AbortController()
    uploadController.current = controller
    const fileName = file.name
    setUploadRequest({ status: 'loading', fileName })
    try {
      const features = await readFeatureFile(file, context.schema.shape)
      if (controller.signal.aborted) return
      const result = await api('/v1/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        signal: controller.signal, body: JSON.stringify({ features }) })
      if (!controller.signal.aborted) setUploadRequest({ status: 'ready', fileName, result })
    } catch (error) {
      if (!controller.signal.aborted) setUploadRequest({ status: 'error', fileName, error: error.message })
    }
  }

  function choose(id) {
    const selected = recordings.find((item) => item.id === id)
    setRecordId(id)
    setIndex(Math.floor(selected.window_ends_sec.length / 2))
  }

  const current = source === 'upload' ? uploadRequest : request.key === key ? request : { status: key ? 'loading' : 'idle' }
  const result = current.result
  const asleep = result?.state === 'asleep'
  const stateName = result ? (asleep ? 'Asleep' : 'Awake') : current.status === 'loading' ? 'Analyzing…' : '—'
  const modelId = result?.release_id ?? context?.model.release_id
  return <>
    <header className="topbar">
      <div className="topbar-inner">
        <div className="brand"><span className="brand-mark"><Waves size={23} aria-hidden="true" /></span>
          <span>SleepOps</span><span className="brand-divider" /><span className="product-label">EEG analysis</span></div>
        <div className={`connection ${context ? 'online' : ''}`} role="status"><i />{context ? 'Model online' : contextError ? 'Unavailable' : 'Connecting'}</div>
      </div>
    </header>
    <main className="shell">
      <div className="page-heading">
        <div><h1>Sleep &amp; wake analysis</h1><p>Explore sleep state and awakening probabilities from EEG.</p></div>
        {modelId && <div className="model-tag" title={modelId}><FlaskConical size={17} aria-hidden="true" /><span>Model <code>{modelId.slice(0, 12)}</code></span></div>}
      </div>
      {contextError && <Banner retry={() => { setContextError(''); refreshContext((value) => value + 1) }}>{contextError}</Banner>}
      <div className="dashboard">
        <aside className="sidebar">
          <section className="panel input-panel">
            <PanelTitle icon={Waves} title="EEG input" description="Select a recording or upload a window" />
            <div className="mode-switch" role="group" aria-label="EEG source">
              <button aria-pressed={source === 'recording'} onClick={() => setSource('recording')}><Database size={16} aria-hidden="true" />Recording</button>
              <button aria-pressed={source === 'upload'} onClick={() => setSource('upload')}><Upload size={16} aria-hidden="true" />Upload</button>
            </div>
            {source === 'recording' ? <RecordingControls recordings={recordings} record={record} index={index} end={end}
              setIndex={setIndex} choose={choose} historySeconds={historySeconds} isReady={!!context || !!contextError} /> :
              <UploadControls schema={context?.schema} request={uploadRequest} upload={upload} ready={!!context} />}
            {current.error && <Banner retry={source === 'recording' ? () => retryRecording((value) => value + 1) : null}>{current.error}</Banner>}
          </section>
          <section className="panel input-spec">
            <div className="spec-heading"><AudioLines size={18} aria-hidden="true" /><h2>Window format</h2></div>
            <dl><div><dt>History</dt><dd>{context ? `${historySeconds / 60} minutes` : '—'}</dd></div>
              <div><dt>Epoch duration</dt><dd>{epochSeconds} seconds</dd></div>
              <div><dt>Feature matrix</dt><dd>{context?.schema.shape.join(' × ') ?? '—'}</dd></div></dl>
          </section>
        </aside>
        <div className="analysis">
          <div className="stats" aria-live="polite">
            <Stat label="Current state" value={stateName} icon={asleep ? MoonStar : result ? Sun : Activity}
              tone={asleep ? 'sleep' : result ? 'wake' : 'neutral'}
              note={result ? `${pct(result.asleep_probabilities.at(-1))} sleep probability` : 'At the final epoch'}>
              {result && <div className="stat-track" aria-hidden="true"><span style={{ width: `${result.asleep_probabilities.at(-1) * 100}%` }} /></div>}
            </Stat>
            <Stat label="Window end" value={source === 'recording' && end !== undefined ? clock(end) : source === 'upload' && result ? 'Uploaded' : '—'}
              icon={Clock3} note={source === 'recording' ? 'Elapsed from recording start' : 'Most recent epoch in the file'} tone="indigo" />
            <Stat label="Awakening within 60 min" value={result?.forecast ? pct(result.forecast.within_hour_probability) : '—'}
              icon={Radar} note={result?.forecast ? 'Sustained awakening' : 'Available during sleep'} tone="teal" />
          </div>
          <Timeline key={source === 'recording' ? key : uploadRequest.fileName ?? 'upload'} result={result} epochSeconds={epochSeconds} status={current.status} />
          <StageTimeline key={`stages-${source === 'recording' ? key : uploadRequest.fileName}`} result={result} epochSeconds={epochSeconds} />
          <Forecast result={result} status={current.status} />
        </div>
      </div>
    </main>
  </>
}

createRoot(document.getElementById('root')).render(<StrictMode><App /></StrictMode>)
