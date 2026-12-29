# T017: Engineering Materials, Assembly Mass Properties (Parallel-Axis Inertia), BOM Export & XCAF STEP Assembly Wiring

**Dependencies:** T016, T019 (Audit Wave 4 — Capstone Integration)

## Scope

Add engineering materials, real-mass physical properties, structured Bill of Materials (BOM) generation, and complete the wiring of `T016` subassembly groups + colors into `T019`'s hierarchical XCAF STEP export:
1. **Material Library & Density (`cad/dsl/materials.py`)**: curated engineering material presets (metals, polymers, elastomers, composites) plus custom `Material(name, density_g_cm3, color, description)`.
2. **Part & Assembly Mass Properties**:
   - `Part.with_material(material)` and `Part.mass_g() -> float`.
   - `Assembly.mass_properties()` aggregating total mass (g), total volume (mm³), mass-weighted center of mass (mm), and exact combined inertia tensor (`g·mm²`) about the assembly CoM via the 3D parallel-axis theorem!
3. **Deduplicated Bill of Materials (`Assembly.bom()`)**:
   - Groups identical instanced parts (same prototype `part.shape_id` + `material` + `allow_multi_solid`) into BOM line items with `quantity`, `instance_names`, `material`, `unit_volume_mm3`, `unit_mass_g`, `total_mass_g`, and `bbox_size_mm`.
   - Exportable as JSON (`.to_json()`) and CSV (`.to_csv()`).
4. **CLI `cad bom` Subcommand (`cad/cli.py`)** + **STEP Export Wiring (`cad/dsl/assembly.py`, `cad/runtime/_worker.py`)**:
   - `cad bom <model.py> [--format json|csv|table] [--output path] [--param KEY=VAL] [--timeout S] [--kernel K]`.
   - Wire `colors` and `groups` from `Assembly` nodes into `kernel.export_step(..., colors=..., groups=...)` in both `Assembly.export_step()` and `_worker.py:_export()`.

## Files to Create / Modify

- `cad/dsl/materials.py` (create)
- `cad/dsl/part.py` (modify: add `material: Material | None = None`, `with_material()`, `mass_g()`)
- `cad/dsl/assembly.py` (modify: add `mass_properties()`, `bom()`, pass `colors` & `groups` in `export_step()`)
- `cad/dsl/__init__.py` (modify: export `Material`, `MATERIALS`, `AL_6061`, `STEEL_304`, etc., `AssemblyMassProperties`, `BomItem`, `BillOfMaterials`)
- `cad/runtime/_worker.py` (modify: add `bom` worker action and pass `colors`/`groups` in `_export()`)
- `cad/cli.py` (modify: add `cad bom` subcommand)
- `tests/test_materials_bom.py` (create)

## Concrete Interfaces & APIs

### 1. `cad/dsl/materials.py`
```python
@dataclass(frozen=True)
class Material:
    name: str
    density_g_cm3: float          # g/cm³ (= 1e-3 g/mm³); must be finite and > 0
    color: tuple[float, float, float] | None = None
    description: str = ""

    @property
    def density_g_mm3(self) -> float:
        return self.density_g_cm3 * 1e-3
```
- Built-in presets (validated handbook nominal densities in g/cm³):
  - `AL_6061` (`2.70`), `AL_7075` (`2.81`), `STEEL_304` (`8.00`), `STEEL_4140` (`7.85`), `TI_6AL4V` (`4.43`), `BRASS_C360` (`8.50`), `COPPER_C110` (`8.96`), `DELRIN_POM` (`1.41`), `NYLON_PA12` (`1.01`), `ABS` (`1.04`), `PLA` (`1.24`), `PETG` (`1.27`), `TPU_95A` (`1.21`), `CARBON_CF` (`1.55`).
  - `MATERIALS: dict[str, Material]` mapping canonical names/aliases.
- `AssemblyMassProperties`:
  ```python
  @dataclass(frozen=True)
  class BodyMassSummary:
      name: str
      material: str
      volume_mm3: float
      mass_g: float
      center_of_mass: Vec3

  @dataclass(frozen=True)
  class AssemblyMassProperties:
      total_volume_mm3: float
      total_mass_g: float
      center_of_mass: Vec3
      inertia_tensor_g_mm2: tuple[tuple[float, float, float], ...]
      bodies: tuple[BodyMassSummary, ...]
  ```
  - Exact parallel-axis theorem computation:
    - Each body $i$ has unit-density `mp = body.mass_properties()`, density $\rho_i = \text{material.density\_g\_mm3}$ (default `1.0e-3` g/mm³ i.e. `1.0 g/cm³` if unassigned and `default_material` is `None`), mass $m_i = \rho_i V_i$, local CoM inertia $I_i = \rho_i I_{\text{unit}, i}$.
    - Combined CoM: $\mathbf{c} = \frac{\sum m_i \mathbf{c}_i}{\sum m_i}$.
    - Combined inertia about $\mathbf{c}$: with $\mathbf{d}_i = \mathbf{c}_i - \mathbf{c}$,
      $$I_{\text{total}} = \sum_i \left( I_i + m_i \left( (\mathbf{d}_i \cdot \mathbf{d}_i)\mathbf{I}_3 - \mathbf{d}_i \otimes \mathbf{d}_i \right) \right)$$
- `BomItem` & `BillOfMaterials`:
  ```python
  @dataclass(frozen=True)
  class BomItem:
      part_key: str
      part_name: str
      quantity: int
      instance_names: tuple[str, ...]
      material: str
      unit_volume_mm3: float
      unit_mass_g: float
      total_mass_g: float
      bbox_size_mm: Vec3

  @dataclass(frozen=True)
  class BillOfMaterials:
      assembly_name: str
      total_parts: int
      unique_parts: int
      total_mass_g: float
      items: tuple[BomItem, ...]

      def to_dict(self) -> dict[str, Any]: ...
      def to_json(self, indent: int = 2) -> str: ...
      def to_csv(self) -> str: ...
  ```
  - Deduplication rule: group assembly nodes by `(node.part.shape_id, material.name)`. `part_name` uses `node.part.name` if non-empty else first instance name.

### 2. `cad/dsl/part.py` & `cad/dsl/assembly.py`
- On `Part`:
  - Add `material: Material | None = None` (default `None`).
  - `Part.with_material(self, material: Material) -> Part`: sets `material=material` and sets `color=material.color` if `self.color is None`.
  - `Part.mass_g(self, default_density_g_cm3: float = 1.0) -> float`: returns `self.mass_properties().volume * (self.material.density_g_mm3 if self.material else default_density_g_cm3 * 1e-3)`.
- On `Assembly`:
  - `Assembly.mass_properties(self, default_material: Material | None = None) -> AssemblyMassProperties`
  - `Assembly.bom(self, default_material: Material | None = None) -> BillOfMaterials`
  - Update `Assembly.export_step(self, path: str) -> None`: pass `colors={k: n.color for k, n in self.nodes.items() if n.color is not None}` and `groups={k: n.group for k, n in self.nodes.items() if n.group is not None}` to `current_context().kernel.export_step(parts, path, colors=colors or None, groups=groups or None)`.

### 3. `cad/runtime/_worker.py` & `cad/cli.py`
- In `_worker.py`:
  - In `_export()`: when `result` was an `Assembly`, preserve prototype `(node.part.shape_id, node.transform)` (resolved to world transform for articulated assemblies!) AND pass `colors` and `groups` to `kernel.export_step(...)` so CLI `cad export-step` produces full hierarchical colored instanced XCAF STEP files!
  - Add `action == "bom"`: compute `BillOfMaterials` + `AssemblyMassProperties` (wrapping a single `Part` in a 1-body `Assembly` if needed) and return JSON dict.
- In `cad/cli.py`:
  - Add `cad bom <model.py> [--format table|json|csv] [--output PATH] [--param KEY=VAL] [--timeout S] [--kernel K]`.
  - Protect `--output` against source collision via `_check_output_path()`.

### 4. Tests (`tests/test_materials_bom.py`)
- Verify `Part.with_material(AL_6061).mass_g()` for a `10×10×10 mm` (`1 cm³`) cube equals `2.70 g`.
- Verify `Assembly.mass_properties()` parallel-axis theorem against exact analytical CoM and inertia tensor for two offset cubes of different materials (`AL_6061` + `STEEL_304`).
- Verify `Assembly.bom()` deduplicates 4 identical `screw` instances into 1 line item with `quantity=4`, exact `unit_mass_g` and `total_mass_g`, and valid JSON & CSV output (parsed via `json.loads` and `csv.DictReader`).
- Verify `Assembly.export_step()` and `cad export-step` preserve colors, groups, and instancing end-to-end with `T019`.
- Verify `cad bom model.py --format json` and `--format csv` exit 0 with accurate output.

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_materials_bom.py tests/test_cli_e2e.py tests/test_step_xcaf.py -v
uv run ruff check cad/dsl/materials.py cad/dsl/part.py cad/dsl/assembly.py cad/dsl/__init__.py cad/runtime/_worker.py cad/cli.py tests/test_materials_bom.py
```

## Out of Scope

- Do NOT modify `cad/kernel/*` (`T019`).
- Do NOT modify `cad/dsl/kinematics.py`, `cad/dsl/params.py`, `cad/dsl/sketch.py`, or `viewer/*`.
