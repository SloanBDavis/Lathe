import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import type { BuildReport, ParamProperty, Params } from '../types'

interface Props {
  report: BuildReport | null
  dirty: boolean
  busy: boolean
  onBuild: (report: BuildReport, dirty: boolean) => void
  onPending: (pending: boolean) => void
}

function Field({
  name,
  property,
  value,
  change,
}: {
  name: string
  property: ParamProperty
  value: unknown
  change: (value: unknown) => void
}) {
  const { type, minimum, maximum, multipleOf, description } = property
  const bounds = {
    min: minimum,
    max: maximum,
    step: multipleOf ?? (type === 'integer' ? 1 : 'any'),
  }
  const current = String(value ?? property.default ?? '')
  const choices = property.enum
  const numeric = type === 'integer' || type === 'number'
  return (
    <div className="field">
      <label htmlFor={name}>
        {name} <small>{property['x-unit']}</small>
      </label>
      {choices?.length ? (
        <select id={name} value={current} onChange={(e) => change(choices[e.target.selectedIndex])}>
          {choices.map((option, index) => (
            <option key={index} value={String(option)}>{String(option)}</option>
          ))}
        </select>
      ) : type === 'boolean' ? (
        <input
          id={name}
          type="checkbox"
          checked={Boolean(value ?? property.default)}
          onChange={(e) => change(e.target.checked)}
        />
      ) : numeric ? (
        <input
          id={name}
          type="number"
          required
          {...bounds}
          value={current}
          onChange={(e) => change(e.target.value === '' ? '' : e.target.valueAsNumber)}
        />
      ) : (
        <input id={name} type="text" value={current} onChange={(e) => change(e.target.value)} />
      )}
      {!choices?.length && numeric && minimum != null && maximum != null && (
        <input
          type="range"
          aria-label={name + ' slider'}
          {...bounds}
          value={current}
          onChange={(e) => change(e.target.valueAsNumber)}
        />
      )}
      {description && <small>{description}</small>}
    </div>
  )
}

export default function ParamPanel({ report, dirty, busy, onBuild, onPending }: Props) {
  const form = useRef<HTMLFormElement>(null)
  const [draft, setDraft] = useState<Params | null>(null)
  const [action, setAction] = useState('')
  const [error, setError] = useState('')
  const fields = Object.entries(report?.params_schema.properties ?? {})
  const values = draft ?? report?.params_values ?? {}

  useEffect(() => {
    if (!draft || busy || action || error) return
    const timer = setTimeout(() => {
      if (form.current?.checkValidity()) form.current.requestSubmit()
    }, 300)
    return () => clearTimeout(timer)
  }, [draft, busy, action, error])

  async function apply(operation: 'Rebuild' | 'Commit' | 'Revert') {
    if (action || busy) return
    setAction(operation)
    onPending(true)
    setError('')
    try {
      const result =
        operation === 'Rebuild'
          ? await api.params(values)
          : operation === 'Commit'
            ? (await api.commit()).report
            : (await api.revert()).report
      onBuild(result, operation === 'Rebuild')
      setDraft(null)
      onPending(false)
    } catch (err) {
      setError(String(err))
      onPending(Boolean(draft))
    } finally {
      setAction('')
    }
  }

  return (
    <aside className="params">
      <section>
        <h2>Parameters {dirty && <span className="tag">Modified</span>}</h2>
        <form
          ref={form}
          onSubmit={(e) => {
            e.preventDefault()
            void apply('Rebuild')
          }}
        >
          <fieldset disabled={!!action || busy}>
            {!fields.length && <p>No parameters declared.</p>}
            {fields.map(([name, property]) => (
              <Field
                key={name}
                name={name}
                property={property}
                value={values[name]}
                change={(value) => {
                  setDraft({ ...values, [name]: value })
                  onPending(true)
                  setError('')
                }}
              />
            ))}
            <button type="submit" disabled={!fields.length}>
              Rebuild
            </button>
            <div className="pair">
              <button
                type="button"
                className="primary"
                disabled={!dirty || !!draft || !report?.ok}
                onClick={() => apply('Commit')}
              >
                Commit
              </button>
              <button type="button" disabled={!dirty && !draft} onClick={() => apply('Revert')}>
                Revert
              </button>
            </div>
          </fieldset>
        </form>
        <small>Changes rebuild automatically. Commit writes defaults to the model file.</small>
        {action && <p role="status">{action}…</p>}
        {error && <p role="alert">{error}</p>}
      </section>
    </aside>
  )
}
