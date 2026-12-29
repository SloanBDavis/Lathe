# T006: Thin Browser Viewer Frontend (`viewer/`)

**Dependencies:** T004

## Scope

Build the lean (~1.5–2k LOC) local browser viewer in `viewer/` using Vite + React + TypeScript + Three.js (`ARCHITECTURE.md` §2 & §6). It provides a 3D viewport with orbit/pan/zoom, standard camera views, a live section-plane slider, crisp B-Rep edge overlays from `PickMap`, exact click-a-face/edge raycasting that resolves `face_tri_ranges`/`edge_seg_ranges` into `SelectionContext` (with source-line provenance) and POSTs it back to the local backend (`get_human_selection`), an auto-generated live `PARAMS` panel from JSON Schema with rebuild/commit/revert controls, a natural-language edit prompt box, build status/verification badges, and STEP export.

## Files to Create / Modify

- `viewer/package.json` (create)
- `viewer/tsconfig.json` (create)
- `viewer/vite.config.ts` (create)
- `viewer/index.html` (create)
- `viewer/src/main.tsx` (create)
- `viewer/src/styles.css` (create)
- `viewer/src/types.ts` (create: TypeScript interfaces mirroring `BuildReport`, `PickMap`, `SelectionContext`, `ParamsSchema`, and WebSocket event payloads from `T004`)
- `viewer/src/api.ts` (create: HTTP & WebSocket client for `/api/state`, `/api/model.glb`, `/api/pick-map`, `/api/selection`, `/api/params`, `/api/params/commit`, `/api/params/revert`, `/api/prompt`, `/api/export-step`, and `/ws`)
- `viewer/src/lib/pickMap.ts` (create: pure TypeScript exact triangle-to-face & segment-to-edge lookup using `face_tri_ranges` / `edge_seg_ranges` + `SelectionContext` builder)
- `viewer/src/lib/pickMap.test.ts` (create: unit tests for `pickMap.ts` using `vitest`)
- `viewer/src/components/Viewport3D.tsx` (create: Three.js scene, `GLTFLoader`, `OrbitControls`, standard camera presets iso/front/top/right, section plane clipping slider, `LineSegments` B-Rep edge overlay, raycast face highlight overlay mesh, click handler emitting `SelectionContext`)
- `viewer/src/components/ParamPanel.tsx` (create: renders sliders/number/boolean/text controls from `BuildReport.params_schema`, debounced `POST /api/params`, Commit & Revert buttons)
- `viewer/src/components/PromptInspector.tsx` (create: displays selected entity metadata + provenance `model.py:line (feature)`, natural-language edit prompt form wired to `POST /api/prompt`, Stage 0–3 verification status badges, body mass/bbox summary, interference alerts, Export STEP button)
- `viewer/src/App.tsx` (create: integrates live WebSocket state sync, `Viewport3D`, `ParamPanel`, and `PromptInspector`)

## Concrete Interfaces & APIs

### Backend HTTP & WebSocket Contract (Consumed by `viewer/src/api.ts`, Implemented by `T010`)
- `GET /api/state` -> `{ report: BuildReport | null, selection: SelectionContext | null, model_path: string, dirty_params: boolean }`
- `GET /api/model.glb?hash=<content_hash>` -> binary glTF 2.0
- `GET /api/pick-map?hash=<content_hash>` -> `PickMap` JSON (`T004` schema)
- `POST /api/selection` -> body: `SelectionContext` JSON -> `{ ok: true, selection: SelectionContext }`
- `POST /api/params` -> body: `{ params: Record<string, unknown> }` -> `BuildReport` JSON
- `POST /api/params/commit` -> writes current param overrides into `model.py` defaults -> `{ ok: true, report: BuildReport }`
- `POST /api/params/revert` -> discards overrides and rebuilds -> `{ ok: true, report: BuildReport }`
- `POST /api/prompt` -> body: `{ prompt: string, selection?: SelectionContext | null }` -> `{ ok: boolean, summary: string, report: BuildReport | null }`
- `POST /api/export-step` -> body: `{ output_path?: string }` -> `{ ok: boolean, path: string }`
- `WS /ws` -> server pushes JSON messages:
  - `{ type: "build_started", model_path: string }`
  - `{ type: "build_complete", report: BuildReport }`
  - `{ type: "selection_updated", selection: SelectionContext | null }`
  - `{ type: "agent_progress", step: string, message: string }`

### `viewer/src/lib/pickMap.ts`
- `resolveFaceAtTriangle(body: PickMapBody, triangleIndex: number): EntitySummary | null` (binary search over `body.face_tri_ranges`)
- `getFaceTriangleRange(body: PickMapBody, entityId: number): [number, number] | null`
- `buildSelectionContext(body: PickMapBody, face: EntitySummary, hitPoint: [number, number, number]): SelectionContext`

### `viewer/package.json` Scripts
- `"dev": "vite"`
- `"build": "tsc --noEmit && vite build"`
- `"typecheck": "tsc --noEmit"`
- `"test": "vitest run"`

Dependencies: `react`, `react-dom`, `three`; devDependencies: `@types/react`, `@types/react-dom`, `@types/three`, `@vitejs/plugin-react`, `typescript`, `vite`, `vitest`.

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
pnpm --dir viewer install
pnpm --dir viewer typecheck
pnpm --dir viewer test
pnpm --dir viewer build
test -f viewer/dist/index.html
```

`viewer/src/lib/pickMap.test.ts` MUST test:
1. Binary-search face resolution across multiple `face_tri_ranges` including boundary triangle indices and out-of-range indices returning `null`.
2. `buildSelectionContext` produces exact `SelectionContext` payload preserving `body`, `entity_id`, `face_signature`, `geom_type`, `radius`, `centroid`, `normal_or_axis`, `hit_point`, and `provenance`.

## Out of Scope

- Do NOT write any Python code (`cad/server/` is `T010`).
- Do NOT implement a 2D sketcher, feature-tree editor, WASM CAD kernel, OPFS storage, or 2D drafting sheets (`ARCHITECTURE.md` §1 & §7).
