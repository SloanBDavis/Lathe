import type { EntitySummary, PickMapBody, Range, SelectionContext, Vec3 } from '../types'

function lookup(ranges: Range[], entities: EntitySummary[], index: number) {
  if (!Number.isSafeInteger(index) || index < 0) return null
  let low = 0
  let high = ranges.length
  while (low < high) {
    const mid = Math.floor((low + high) / 2)
    const [start, count] = ranges[mid]
    if (index < start) high = mid
    else if (index >= start + count) low = mid + 1
    else return entities[mid] ?? null
  }
  return null
}

export function resolveFaceAtTriangle(
  body: PickMapBody,
  triangleIndex: number,
): EntitySummary | null {
  return lookup(body.face_tri_ranges, body.faces, triangleIndex)
}

export function resolveEdgeAtSegment(
  body: PickMapBody,
  segmentIndex: number,
): EntitySummary | null {
  return lookup(body.edge_seg_ranges, body.edges, segmentIndex)
}

export function getFaceTriangleRange(body: PickMapBody, entityId: number): Range | null {
  return body.face_tri_ranges[body.faces.findIndex((face) => face.id === entityId)] ?? null
}

export function getEdgeSegmentRange(body: PickMapBody, entityId: number): Range | null {
  return body.edge_seg_ranges[body.edges.findIndex((edge) => edge.id === entityId)] ?? null
}

export function buildSelectionContext(
  body: PickMapBody,
  face: EntitySummary,
  hitPoint: Vec3,
): SelectionContext {
  if (face.kind !== 'face' && face.kind !== 'edge') throw new Error('Unsupported selection kind')
  return {
    body: body.name,
    kind: face.kind,
    entity_id: face.id,
    face_signature: face.signature,
    geom_type: face.geom_type,
    radius: face.radius,
    area_or_length: face.area_or_length,
    centroid: face.centroid,
    normal_or_axis: face.normal_or_axis,
    hit_point: hitPoint,
    provenance: face.provenance,
    features: face.features ?? [],
    tags: face.tags ?? [],
  }
}
