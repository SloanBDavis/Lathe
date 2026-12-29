import { useEffect, useRef, useState } from 'react'
import { api, subscribe } from './api'
import ParamPanel from './components/ParamPanel'
import PromptInspector from './components/PromptInspector'
import Viewport3D from './components/Viewport3D'
import type { BuildReport, SelectionContext, ViewerState } from './types'

export default function App() {
  const [state, setState] = useState<ViewerState>({
    report: null,
    selection: null,
    model_path: '',
    dirty_params: false,
  })
  const [live, setLive] = useState(false)
  const [building, setBuilding] = useState(false)
  const [editing, setEditing] = useState(false)
  const [pending, setPending] = useState(false)
  const [progress, setProgress] = useState('')
  const [error, setError] = useState('')
  const { report, selection, model_path, dirty_params } = state
  const revision = useRef(0)
  const selectionRevision = useRef(0)
  const savingSelection = useRef(false)
  const selections = useRef(Promise.resolve())

  function updateReport(report: BuildReport, dirty?: boolean) {
    revision.current++
    setBuilding(false)
    setProgress('')
    setState((old) => ({
      ...old,
      report,
      model_path: report.model_path,
      dirty_params: dirty ?? old.dirty_params,
    }))
  }

  useEffect(() => {
    function refresh() {
      const request = ++revision.current
      const lastPick = selectionRevision.current
      api
        .state()
        .then((snapshot) => {
          if (revision.current !== request) return
          const keepPick = savingSelection.current || lastPick !== selectionRevision.current
          setState((old) => (keepPick ? { ...snapshot, selection: old.selection } : snapshot))
          setError('')
        })
        .catch((err) => {
          if (revision.current === request) setError(String(err))
        })
    }
    refresh()
    const unsubscribe = subscribe(
      (event) => {
        switch (event.type) {
          case 'build_started':
            setBuilding(true)
            setState((old) => ({ ...old, model_path: event.model_path }))
            break
          case 'build_complete':
            updateReport(event.report)
            // The socket report omits dirty_params, including changes in other tabs.
            refresh()
            break
          case 'selection_updated':
            if (savingSelection.current) break
            selectionRevision.current++
            setState((old) => ({ ...old, selection: event.selection }))
            break
          case 'agent_progress':
            setProgress(event.step + ' · ' + event.message)
            break
        }
      },
      (connected) => {
        setLive(connected)
        if (connected) refresh()
        else {
          setBuilding(false)
          setProgress('')
        }
      },
    )
    return () => {
      revision.current++
      unsubscribe()
    }
  }, [])

  function select(hit: SelectionContext) {
    const pick = ++selectionRevision.current
    savingSelection.current = true
    setState((old) => ({ ...old, selection: hit }))
    setError('')
    // Preserve click order in the backend's SelectionStore.
    selections.current = selections.current.then(async () => {
      try {
        const { selection } = await api.select(hit)
        if (pick === selectionRevision.current) {
          setState((old) => ({ ...old, selection }))
        }
      } catch (err) {
        if (pick === selectionRevision.current) setError(String(err))
      } finally {
        if (pick === selectionRevision.current) {
          selectionRevision.current++
          savingSelection.current = false
        }
      }
    })
  }

  const status = building ? 'Building' : !report ? 'Waiting' : report.ok ? 'Passed' : 'Failed'
  return (
    <>
      <header>
        <strong className="brand">Astra</strong>
        <span className="path" title={model_path}>
          {model_path.split(/[\\/]/).pop() || 'CAD viewer'}
        </span>
        {report && (
          <small>
            {report.kernel} · {Math.round(report.build_time_ms)} ms
          </small>
        )}
        <span className={'tag ' + status}>{status}</span>
        <span className="connection">{live ? '● Live' : '○ Connecting'}</span>
      </header>
      {(error || progress) && (
        <div className="notice" role={error ? 'alert' : 'status'}>
          {error || progress}
        </div>
      )}
      <div className="workspace">
        <ParamPanel
          report={report}
          dirty={dirty_params}
          busy={building || editing}
          onBuild={updateReport}
          onPending={setPending}
        />
        <Viewport3D
          hash={report?.bodies.length ? report.content_hash : ''}
          selection={selection}
          onSelect={select}
        />
        <PromptInspector
          selection={selection}
          report={report}
          busy={building || editing || pending}
          onBusy={setEditing}
          onReport={updateReport}
        />
      </div>
    </>
  )
}
