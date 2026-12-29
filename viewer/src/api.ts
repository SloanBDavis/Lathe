import type {
  BuildReport,
  Params,
  PickMap,
  SelectionContext,
  ViewerEvent,
  ViewerState,
} from './types'

async function request(path: string, body?: unknown, signal?: AbortSignal) {
  const response = await fetch('/api/' + path, {
    signal,
    ...(body === undefined
      ? {}
      : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        }),
  })
  if (!response.ok) {
    const detail = await response.text()
    throw new Error(`${path.split('?')[0]} (${response.status}) ${detail.slice(0, 300)}`)
  }
  return response
}

async function json<T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  return (await request(path, body, signal)).json()
}

type ParamResult = { ok: true; report: BuildReport }

export const api = {
  state: () => json<ViewerState>('state'),
  async model(hash: string, signal: AbortSignal) {
    const query = '?hash=' + encodeURIComponent(hash)
    const [binary, map] = await Promise.all([
      request('model.glb' + query, undefined, signal).then((response) => response.arrayBuffer()),
      json<PickMap>('pick-map' + query, undefined, signal),
    ])
    if (map.content_hash !== hash) throw new Error('Pick map belongs to another build')
    return { binary, map }
  },
  select: (selection: SelectionContext) =>
    json<{ ok: true; selection: SelectionContext }>('selection', selection),
  params: (params: Params) => json<BuildReport>('params', { params }),
  commit: () => json<ParamResult>('params/commit', {}),
  revert: () => json<ParamResult>('params/revert', {}),
  prompt: (prompt: string, selection: SelectionContext | null) =>
    json<{ ok: boolean; summary: string; report: BuildReport | null }>('prompt', {
      prompt,
      selection,
    }),
  exportStep: (output_path?: string) =>
    json<{ ok: boolean; path: string; roundtrip_valid?: boolean }>('export-step', { output_path }),
}

export function subscribe(
  onEvent: (event: ViewerEvent) => void,
  onConnection: (live: boolean) => void,
) {
  let socket: WebSocket
  let timer: number
  function connect() {
    const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:'
    socket = new WebSocket(`${protocol}//${location.host}/ws`)
    socket.onopen = () => onConnection(true)
    socket.onmessage = (event) => onEvent(JSON.parse(event.data))
    socket.onclose = () => {
      onConnection(false)
      timer = window.setTimeout(connect, 2000)
    }
  }
  connect()
  return () => {
    clearTimeout(timer)
    socket.onopen = socket.onclose = socket.onmessage = null
    socket.close()
  }
}
