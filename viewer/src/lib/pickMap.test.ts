import { expect, it, vi } from 'vitest'
import { api } from '../api'
import type { EntitySummary, PickMapBody } from '../types'
import {
  buildSelectionContext,
  getEdgeSegmentRange,
  getFaceTriangleRange,
  resolveEdgeAtSegment,
  resolveFaceAtTriangle,
} from './pickMap'

const bore: EntitySummary = {
  id: 71,
  kind: 'face',
  geom_type: 'cylinder',
  radius: 5,
  signature: 'bore-5',
  bbox: { min_pt: [-5, -5, 0], max_pt: [5, 5, 8] },
  centroid: [0, 0, 4],
  normal_or_axis: [0, 0, 1],
  area_or_length: 251.327,
  provenance: 'model.py:42 (flange)',
}
const body: PickMapBody = {
  name: 'hub',
  mesh_index: 0,
  face_tri_ranges: [
    [0, 2],
    [2, 0],
    [2, 6],
    [9, 3],
  ],
  faces: [{ ...bore, id: 9 }, { ...bore, id: 5 }, bore, { ...bore, id: 8 }],
  edge_seg_ranges: [
    [0, 1],
    [1, 5],
  ],
  edges: [12, 42].map((id) => ({ ...bore, kind: 'edge', geom_type: 'circle', id })),
  edge_positions: [],
}

it('resolves first and last triangles across adjacent, empty and separated ranges', () => {
  for (const [triangle, id] of [
    [0, 9],
    [1, 9],
    [2, 71],
    [7, 71],
    [9, 8],
    [11, 8],
  ]) {
    expect(resolveFaceAtTriangle(body, triangle)?.id).toBe(id)
  }
  for (const index of [-1, 8, 12, 999, 0.5, NaN]) {
    expect(resolveFaceAtTriangle(body, index)).toBeNull()
  }
  expect(resolveFaceAtTriangle({ ...body, face_tri_ranges: [] }, 0)).toBeNull()
  expect(getFaceTriangleRange(body, 71)).toEqual([2, 6])
  expect(getFaceTriangleRange(body, 2)).toBeNull()
})

it('sends the exact face descriptor and model-space hit with source provenance', () => {
  expect(buildSelectionContext(body, bore, [3, 4, 7])).toStrictEqual({
    body: 'hub',
    kind: 'face',
    entity_id: 71,
    face_signature: 'bore-5',
    geom_type: 'cylinder',
    radius: 5,
    area_or_length: 251.327,
    centroid: [0, 0, 4],
    normal_or_axis: [0, 0, 1],
    hit_point: [3, 4, 7],
    provenance: 'model.py:42 (flange)',
    features: [],
    tags: [],
  })
})

it('looks up edges by segment and preserves their kind', () => {
  expect(resolveEdgeAtSegment(body, 0)?.id).toBe(12)
  expect(resolveEdgeAtSegment(body, 1)?.id).toBe(42)
  expect(resolveEdgeAtSegment(body, 5)?.id).toBe(42)
  expect(resolveEdgeAtSegment(body, 6)).toBeNull()
  expect(getEdgeSegmentRange(body, 42)).toEqual([1, 5])
  expect(buildSelectionContext(body, body.edges[1], [0, 5, 0])).toMatchObject({
    kind: 'edge',
    entity_id: 42,
    geom_type: 'circle',
  })
})

it.each([bore, body.edges[1]])('posts current and legacy $kind identity to selection', async (entity) => {
  const fetch = vi.spyOn(globalThis, 'fetch').mockImplementation(async (url, init) => {
    expect(url).toBe('/api/selection')
    expect(init?.method).toBe('POST')
    return Response.json({ ok: true, selection: JSON.parse(String(init?.body)) })
  })
  try {
    for (const identity of [{ features: ['drill'], tags: ['finish'] }, {}]) {
      const hit = buildSelectionContext(body, { ...entity, ...identity }, [0, 5, 0])
      expect((await api.select(hit)).selection).toMatchObject({
        kind: entity.kind, entity_id: entity.id, features: [], tags: [], ...identity,
      })
    }
  } finally {
    fetch.mockRestore()
  }
})
