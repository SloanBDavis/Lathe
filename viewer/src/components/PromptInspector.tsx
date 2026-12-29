import { useState } from 'react'
import { api } from '../api'
import type { BuildReport, SelectionContext } from '../types'

interface Props {
  selection: SelectionContext | null
  report: BuildReport | null
  busy: boolean
  onBusy: (busy: boolean) => void
  onReport: (report: BuildReport) => void
}

const format = (value: number) => Number(value.toFixed(3)).toString()
const vector = (values: number[]) => values.map(format).join(', ')

function Entity({ entity }: { entity: SelectionContext }) {
  return (
    <>
      <strong>
        {entity.body} · {entity.kind} #{entity.entity_id}
      </strong>
      <dl>
        <dt>Geometry</dt>
        <dd>{entity.geom_type}</dd>
        {entity.radius != null && (
          <>
            <dt>Radius</dt>
            <dd>{format(entity.radius)} mm</dd>
          </>
        )}
        <dt>{entity.kind === 'face' ? 'Area' : 'Length'}</dt>
        <dd>
          {format(entity.area_or_length)} {entity.kind === 'face' ? 'mm²' : 'mm'}
        </dd>
        <dt>Centroid</dt>
        <dd>{vector(entity.centroid)}</dd>
        {entity.normal_or_axis && (
          <>
            <dt>Normal / axis</dt>
            <dd>{vector(entity.normal_or_axis)}</dd>
          </>
        )}
        <dt>Hit point</dt>
        <dd>{vector(entity.hit_point)}</dd>
      </dl>
      <code>{entity.provenance || 'Source unavailable'}</code>
    </>
  )
}

function Verification({ report }: { report: BuildReport | null }) {
  return (
    <section>
      <h2>Verification</h2>
      {['Build', 'Validity', 'Engineering', 'Visual'].map((name, stage) => {
        const failed =
          report?.errors.some((e) => e.stage === stage) ||
          (!report?.ok && report?.stage_reached === stage && !report.errors.length)
        const status = failed
          ? 'Failed'
          : !report || stage > report.stage_reached
            ? 'Pending'
            : 'Passed'
        return (
          <div className="stage" key={name}>
            <span>
              {stage} · {name}
            </span>
            <span className={'tag ' + status}>{status}</span>
          </div>
        )
      })}
      {report?.errors.map((e, i) => (
        <p role="alert" key={i}>
          {e.code} {e.line && '· line ' + e.line} — {e.message}
        </p>
      ))}
      {report?.assertions
        .filter((a) => !a.passed)
        .map((a, i) => (
          <p role="alert" key={i}>
            {a.name} — {a.message}
          </p>
        ))}
      {report?.sweep?.ran && !report.sweep.passed && <p role="alert">Parameter sweep failed</p>}
      {report?.interferences.map((hit, i) => (
        <p role="alert" key={i}>
          Interference between {hit.part_a} and {hit.part_b}
          {' · '}
          {format(hit.overlap_volume)} mm³ overlap · {format(hit.min_distance)} mm gap
        </p>
      ))}
    </section>
  )
}

export default function PromptInspector({ selection, report, busy, onBusy, onReport }: Props) {
  const [prompt, setPrompt] = useState('')
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')

  async function run(exporting: boolean) {
    onBusy(true)
    setError('')
    setMessage(exporting ? 'Exporting STEP…' : 'Editing model…')
    try {
      if (exporting) {
        const result = await api.exportStep()
        if (!result.ok || result.roundtrip_valid === false)
          throw new Error('STEP export failed verification')
        setMessage('Saved ' + result.path)
      } else {
        const result = await api.prompt(prompt.trim(), selection)
        if (result.report) onReport(result.report)
        if (!result.ok) throw new Error(result.summary || 'Edit failed')
        setMessage(result.summary)
        setPrompt('')
      }
    } catch (err) {
      setError(String(err))
      setMessage('')
    } finally {
      onBusy(false)
    }
  }

  return (
    <aside className="inspector">
      <section>
        <h2>Selection</h2>
        {selection ? (
          <Entity entity={selection} />
        ) : (
          <p>Click a face or edge to inspect its source.</p>
        )}
        <form
          onSubmit={(e) => {
            e.preventDefault()
            void run(false)
          }}
        >
          <textarea
            aria-label="Edit prompt"
            placeholder="Describe a change to the model…"
            rows={3}
            disabled={busy}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
          />
          <button className="primary" disabled={busy || !prompt.trim()}>
            Send edit
          </button>
        </form>
        {message && <p role="status">{message}</p>}
        {error && <p role="alert">{error}</p>}
      </section>
      <Verification report={report} />
      <section>
        <h2>
          Bodies <small>{report?.bodies.length ?? 0}</small>
        </h2>
        {report?.bodies.map((body, i) => (
          <details key={body.name} open={i === 0}>
            <summary>{body.name}</summary>
            <dl>
              <dt>Bounds (mm)</dt>
              <dd>{body.bbox.max_pt.map((v, j) => format(v - body.bbox.min_pt[j])).join(' × ')}</dd>
              <dt>Volume</dt>
              <dd>{format(body.volume)} mm³</dd>
              <dt>Surface</dt>
              <dd>{format(body.surface_area)} mm²</dd>
              <dt>Mass center</dt>
              <dd>{vector(body.center_of_mass)}</dd>
            </dl>
            {body.issues.map((issue) => (
              <p role="alert" key={issue}>
                {issue}
              </p>
            ))}
          </details>
        ))}
        <button disabled={busy || !report?.ok} onClick={() => run(true)}>
          Export STEP
        </button>
      </section>
    </aside>
  )
}
