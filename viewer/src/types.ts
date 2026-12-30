export type Vec3 = [number, number, number]
export type Params = Record<string, unknown>
export type Range = [start: number, count: number]

interface BBox {
  min_pt: Vec3
  max_pt: Vec3
}

export interface EntitySummary {
  id: number
  kind: string
  geom_type: string
  bbox: BBox
  centroid: Vec3
  area_or_length: number
  normal_or_axis: Vec3 | null
  radius: number | null
  signature: string
  provenance: string | null
  features?: string[]
  tags?: string[]
}

export interface PickMapBody {
  name: string
  mesh_index: number
  face_tri_ranges: Range[]
  edge_seg_ranges: Range[]
  edge_positions: number[]
  faces: EntitySummary[]
  edges: EntitySummary[]
}

export interface PickMap {
  version: string
  content_hash: string
  bodies: PickMapBody[]
}

export interface SelectionContext {
  body: string
  kind: 'face' | 'edge'
  entity_id: number
  face_signature: string
  geom_type: string
  radius: number | null
  area_or_length: number
  centroid: Vec3
  normal_or_axis: Vec3 | null
  hit_point: Vec3
  provenance: string | null
  features?: string[]
  tags?: string[]
  timestamp?: string
}

export interface ParamProperty {
  enum?: Array<string | number>
  type: 'integer' | 'number' | 'string' | 'boolean'
  default?: string | boolean | number
  minimum?: number
  maximum?: number
  multipleOf?: number
  'x-unit'?: string
  description?: string
}

export interface ParamsSchema {
  type?: 'object'
  properties?: Record<string, ParamProperty>
}

export interface BodyReport {
  name: string
  valid: boolean
  is_closed_manifold: boolean
  solid_count: number
  issues: string[]
  bbox: BBox
  volume: number
  surface_area: number
  center_of_mass: Vec3
  inertia_tensor: number[][]
  face_count: number
  edge_count: number
  hole_summary: Record<string, unknown>[]
}

export interface BuildReport {
  ok: boolean
  stage_reached: 0 | 1 | 2 | 3
  kernel: string
  model_path: string
  content_hash: string
  build_time_ms: number
  params_values: Params
  params_schema: ParamsSchema
  bodies: BodyReport[]
  interferences: {
    part_a: string
    part_b: string
    overlap_volume: number
    min_distance: number
  }[]
  clearances?: BuildReport['interferences']
  assertions: {
    name: string
    passed: boolean
    message: string
    actual: unknown
    expected: unknown
  }[]
  sweep: {
    ran: boolean
    passed: boolean
    samples: {
      label: string
      params: Params
      ok: boolean
      error: string | null
      total_volume: number | null
      valid: boolean
    }[]
  } | null
  artifacts: Record<string, string>
  errors: {
    stage: number
    code: string
    message: string
    line: number | null
    op: string | null
    traceback: string | null
  }[]
}

export interface ViewerState {
  report: BuildReport | null
  selection: SelectionContext | null
  model_path: string
  dirty_params: boolean
}

export type ViewerEvent =
  | { type: 'build_started'; model_path: string }
  | { type: 'build_complete'; report: BuildReport }
  | { type: 'selection_updated'; selection: SelectionContext | null }
  | { type: 'agent_progress'; step: string; message: string }
