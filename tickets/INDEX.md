# Implementation Tickets Index

Complete end-to-end breakdown of Lathe (the Agent-Native CAD system specified in [ARCHITECTURE.md](../ARCHITECTURE.md)) and its OCCT 8.0 kernel expansion ([COVERAGE.md](../COVERAGE.md)). All 32 feature tickets (`T001`–`T032`) and 29 review/hardening fix tickets (`F001`–`F029`) are complete.

## Feature Tickets (`T001`–`T032`)

| ID | Title | Status | Commit | Dependencies | File |
| :--- | :--- | :---: | :---: | :--- | :--- |
| T001 | Project Scaffold, Kernel Protocol & Conformance Suite | Done | `29b2310` | none | [T001-project-scaffold-and-kernel-protocol.md](T001-project-scaffold-and-kernel-protocol.md) |
| T002 | Native OCCT Kernel Backend (`OcctKernel`) | Done | `d902571` | T001 | [T002-occt-kernel-backend.md](T002-occt-kernel-backend.md) |
| T003 | Second Swappable Kernel (`ManifoldKernel`) & External Adapters | Done | `d832c41` | T001 | [T003-manifold-kernel-and-external-adapters.md](T003-manifold-kernel-and-external-adapters.md) |
| T004 | Runtime Schemas, GLB/PickMap Artifacts & Headless Renderer | Done | `455f936` | T001 | [T004-runtime-models-artifacts-and-renderer.md](T004-runtime-models-artifacts-and-renderer.md) |
| T005 | Python Modeling DSL (`cad/dsl/`) | Done | `f44594a` | T001, T002 | [T005-python-modeling-dsl.md](T005-python-modeling-dsl.md) |
| T006 | Thin Browser Viewer Frontend (`viewer/`) | Done | `97a58c1` | T004 | [T006-thin-threejs-browser-viewer.md](T006-thin-threejs-browser-viewer.md) |
| T007 | Sandboxed Build & Verification Runtime (`cad/runtime/sandbox.py`) | Done | `f0521f6` | T002, T004, T005 | [T007-sandboxed-build-and-verify-runtime.md](T007-sandboxed-build-and-verify-runtime.md) |
| T008 | Agent Tool Surface & MCP Stdio Server (`cad/agent/`) | Done | `878fa00` | T007 | [T008-agent-tools-and-mcp-server.md](T008-agent-tools-and-mcp-server.md) |
| T009 | Autonomous Agent Edit-Verify-Fix Loop (`cad/agent/loop.py`) | Done | `fe13ae6` | T008 | [T009-autonomous-agent-loop.md](T009-autonomous-agent-loop.md) |
| T010 | Local FastAPI + WebSocket Daemon (`cad/server/`) | Done | `417d87f` | T008 | [T010-local-fastapi-websocket-server.md](T010-local-fastapi-websocket-server.md) |
| T011 | Eval Corpus: Tier 1 & Tier 2 Real-Part Cases (11 Parts) | Done | `01960e8` | T005, T007 | [T011-eval-corpus-tier1-and-tier2.md](T011-eval-corpus-tier1-and-tier2.md) |
| T012 | Eval Corpus: Tier 3 & Tier 4 Assemblies, Revisions & STEP (9 Cases) | Done | `fc154cf` | T005, T007 | [T012-eval-corpus-tier3-and-tier4.md](T012-eval-corpus-tier3-and-tier4.md) |
| T013 | Eval Runner, Scorecard & Head-to-Head Kernel Comparison | Done | `b71ac57` | T003, T007, T009, T011, T012 | [T013-eval-runner-and-kernel-comparison.md](T013-eval-runner-and-kernel-comparison.md) |
| T014 | Unified CLI Entrypoint & End-to-End Integration Suite | Done | `73fadc4` | T006, T008, T009, T010, T013 | [T014-unified-cli-and-e2e-integration.md](T014-unified-cli-and-e2e-integration.md) |
| T015 | Minimum Clearance Verification, `Param` Enum Choices & CLI/Toolset Ergonomics | Done | `8d5a6f9` | F015 | [T015-minimum-clearance-param-enums-and-cli-ergonomics.md](T015-minimum-clearance-param-enums-and-cli-ergonomics.md) |
| T016 | Articulated Assembly Kinematics, Joints/Mates, Named Poses, Motion Sweeps & Grouped Exploded Views | Done | `3cbea40` | T015 | [T016-articulated-kinematics-joints-poses-and-exploded-groups.md](T016-articulated-kinematics-joints-poses-and-exploded-groups.md) |
| T017 | Engineering Materials, Assembly Mass Properties (Parallel-Axis Inertia), BOM Export & XCAF STEP Assembly Wiring | Done | `76e5f7f` | T016, T019 | [T017-materials-mass-properties-and-bom-export.md](T017-materials-mass-properties-and-bom-export.md) |
| T018 | Standard Mechanical Features (ISO Holes, Counterbore/Countersink, Grid Patterns, Ribs) & 2D Sketch Helpers | Done | `7a307d9` | F015 | [T018-standard-mechanical-features-and-sketch-helpers.md](T018-standard-mechanical-features-and-sketch-helpers.md) |
| T019 | Hierarchical Colored XCAF STEP Assembly Export with Prototype Instancing | Done | `726e9c0` | F013, F014 | [T019-xcaf-hierarchical-colored-step-export.md](T019-xcaf-hierarchical-colored-step-export.md) |
| T020 | 3D Curves, Helices, Torus/Wedge Primitives, Advanced Pipe/Sweep, Guide-Curve Loft & ISO Threads | Done | `0df9a25` | T018, T019 | [T020-3d-curves-helices-advanced-sweep-and-loft.md](T020-3d-curves-helices-advanced-sweep-and-loft.md) |
| T021 | Variable-Radius Fillets, Distance-Angle Chamfers, Fillet Diagnostics, 3D Offset & Surface Thickening | Done | `7bdbb7b` | T019 | [T021-advanced-fillets-chamfers-offset-and-thicken.md](T021-advanced-fillets-chamfers-offset-and-thicken.md) |
| T022 | Freeform NURBS/Bezier Surfaces, Coons/Filling Patches & Surface-to-Solid Sewing | Done | `5f9ee74` | T021 | [T022-nurbs-surfaces-filling-sewing-and-surface-to-solid.md](T022-nurbs-surfaces-filling-sewing-and-surface-to-solid.md) |
| T023 | Fuzzy Booleans, General Splitter, Sectioning, Projection/Wrap/Emboss, Shape Healing & Defeaturing | Done | `4f02e82` | T020, T021 | [T023-fuzzy-booleans-split-section-projection-healing-and-defeaturing.md](T023-fuzzy-booleans-split-section-projection-healing-and-defeaturing.md) |
| T024 | Principal Inertia, Point-in-Solid Classification, Surface/Curve Curvature & Topology Adjacency Queries | Done | `b3e2cde` | T019 | [T024-geometric-queries-curvature-classification-and-adjacency.md](T024-geometric-queries-curvature-classification-and-adjacency.md) |
| T025 | 2D Hidden Line Removal (HLR) Projections & Pure-Python SVG / DXF Technical Drawing Export | Done | `24f3aa1` | T023 | [T025-hlr-2d-projections-and-svg-dxf-drawing-export.md](T025-hlr-2d-projections-and-svg-dxf-drawing-export.md) |
| T026 | Multi-Format Interop (IGES, BREP, STL, glTF, OBJ, AP242 Materials) & Adaptive Meshing Controls | Done | `e087aff` | T017, T019 | [T026-multi-format-interop-xcaf-metadata-and-meshing-controls.md](T026-multi-format-interop-xcaf-metadata-and-meshing-controls.md) |
| T027 | Kernel Stress Corpus & Planetary Gearbox Grader Fix | Done | `f65cd5d` (merged `45a1890`) | T026 | [T027-kernel-stress-corpus-and-gearbox-grader-fix.md](T027-kernel-stress-corpus-and-gearbox-grader-fix.md) |
| T028 | Real-World Agent Evals: Drawing-to-3D, STEP-Edit & CADGenBench Adapter | Done | `58d6d69` (merged `acf7f56`) | T027 | [T028-real-world-agent-evals-drawing-and-step-edit.md](T028-real-world-agent-evals-drawing-and-step-edit.md) |
| T029 | Build, Verification & Rendering Performance Optimization | Done | `8954bc7` (merged `862dc05`) | T027 | [T029-build-and-verification-performance-optimization.md](T029-build-and-verification-performance-optimization.md) |
| T030 | Kernel Robustness, Logged Recovery & History-Preserving Healing | Done | `2710975` (merged `c40faa9`) | T027, T029 | [T030-kernel-robustness-and-logged-recovery.md](T030-kernel-robustness-and-logged-recovery.md) |
| T031 | Persistent Feature Identity & Feature-Tagged Selectors | Done | `bb61d54` (merged `59dd3cb`) | T029, T030 | [T031-persistent-feature-identity-and-selectors.md](T031-persistent-feature-identity-and-selectors.md) |
| T032 | Agent Surface Refresh, Multimodal Image Inputs & 12 MCP Tools | Done | `644d73e` (merged `fb67a15`) | T028, T030, T031 | [T032-agent-surface-and-mcp-expansion.md](T032-agent-surface-and-mcp-expansion.md) |

## Fix Tickets (`F001`–`F029`)

| ID | Description | Status | Commit | Fixes | File |
| :--- | :--- | :---: | :---: | :--- | :--- |
| F001 | Fix `OcctKernel` face orientation collisions, outward shell, validation & XCAF instance names | Done | `7f46a0c` | T002 | [F001-occt-kernel-correctness-fixes.md](F001-occt-kernel-correctness-fixes.md) |
| F002 | Fix `ManifoldKernel` hole winding, 3D loft alignment, boolean cylinder classification, non-orthogonal draft & axis-crossing revolve | Done | `ec7b859` | T003 | [F002-manifold-kernel-correctness-fixes.md](F002-manifold-kernel-correctness-fixes.md) |
| F003 | Fix sandbox runtime entity ID consistency, per-sample sweep isolation, Stage 1 error handling & cache preservation | Done | `76e8e25` | T007 | [F003-sandbox-runtime-correctness-fixes.md](F003-sandbox-runtime-correctness-fixes.md) |
| F004 | Verify that Tier 4 models use the STEP fixture | Done | `525db38` | T012 | [F004-step-import-verification.md](F004-step-import-verification.md) |
| F005 | Preserve complete rendered cache entries and repair F003 acceptance | Done | `be64df8` | F003 | [F005-sandbox-cache-consistency.md](F005-sandbox-cache-consistency.md) |
| F006 | Guard agent edits and validate critic responses and diff insertions | Done | `cbb98f7` | T009 | [F006-agent-edit-safety.md](F006-agent-edit-safety.md) |
| F007 | Wire the default prompt runner and protect model and export writes | Done | `193f31f` | T010 | [F007-server-edit-and-export-safety.md](F007-server-edit-and-export-safety.md) |
| F008 | Grade the visual rubric independently in agent evals | Done | `c79f90b` | T013 | [F008-independent-visual-rubric.md](F008-independent-visual-rubric.md) |
| F009 | Reject custom view outputs hard-linked to the model | Done | `e6a694d` | F006 | [F009-agent-view-hard-links.md](F009-agent-view-hard-links.md) |
| F010 | Reject hard-linked STEP targets and shadowed parameter defaults | Done | `771eb33` | F007 | [F010-server-export-and-parameter-collisions.md](F010-server-export-and-parameter-collisions.md) |
| F011 | Protect CLI model sources and eval baselines from output collisions | Done | `2ff369f` | T014 | [F011-cli-output-collisions.md](F011-cli-output-collisions.md) |
| F012 | Reject global `PARAMS` rebinding in nested scopes | Done | `65534dd` | F010 | [F012-server-global-params-rebinding.md](F012-server-global-params-rebinding.md) |
| F013 | Fix `OcctKernel` single-solid & non-manifold validation, 2D sketch winding extrusion, and kernel contract parity | Done | `08bdf5a` | T001, T002, F001 | [F013-occt-validity-winding-and-contract-fixes.md](F013-occt-validity-winding-and-contract-fixes.md) |
| F014 | Fix `ManifoldKernel` single-solid & non-manifold validation, 2D sketch integrity, rigid transforms & interference parity | Done | `1c39ed6` | T003, F002 | [F014-manifold-validity-sketch-and-contract-fixes.md](F014-manifold-validity-sketch-and-contract-fixes.md) |
| F015 | Fix DSL & runtime verification correctness, deduplicate interference checks, and add `Assembly.bbox()` / degree rotation helper | Done | `c500724` | T005, T007 | [F015-dsl-runtime-verification-correctness-and-dedup.md](F015-dsl-runtime-verification-correctness-and-dedup.md) |
| F016 | Fix Wave 0+1 review findings: OCCT containment & vertex fan, Manifold edge contact/spline OOM/nested hole, and loft holes | Done | `14744d3` | F013, F014, F015 | [F016-wave01-review-correctness-fixes.md](F016-wave01-review-correctness-fixes.md) |
| F017 | Fix Wave 2 review findings: displaced param sweep defaults and countersink / through-all hole cutters | Done | `15cd5a5` | T015, T018 | [F017-wave2-review-fixes.md](F017-wave2-review-fixes.md) |
| F018 | Fix T016 kinematics review findings: empty pose sweeps, strict overlap tolerance, and ball/cylindrical joint defaults | Done | `20df09b` | T016 | [F018-t016-kinematics-review-fixes.md](F018-t016-kinematics-review-fixes.md) |
| F019 | Fix Wave 3B–5A & server review findings: sweep defaults, BOM densities, fillet stations, ellipse closure, legacy keywords & param revert | Done | `b1f8b09` | F017, T017, T020, T021 | [F019-wave3b-5a-review-and-server-fixes.md](F019-wave3b-5a-review-and-server-fixes.md) |
| F020 | Fix 16 Wave 6–7 review findings across freeform surfaces, BOP/healing/defeaturing, geometric queries & HLR drawings | Done | `f721189` (merged `b35dfc7`) | T022, T023, T024, T025 | [F020-wave6-7-review-fixes.md](F020-wave6-7-review-fixes.md) |
| F021 | Fix 13 T026 interop & meshing review findings: glTF sidecar/source path safety, multi-body BREP, cavity nesting, sphere STL, per-part mesh quality & Manifold parity | Done | `0c57e73` (merged `48e2269`) | T026 | [F021-t026-interop-meshing-review-fixes.md](F021-t026-interop-meshing-review-fixes.md) |
| F022 | Harden stress corpus v2 (72 cases + negative controls), stricter invariants, gearbox grader & Manifold fixes | Done | `c42a38a` (merged `bcd2c9e`) | T027 | review-driven |
| F023 | Fix T028 review findings: area-weighted face types, fixture isolation, disjoint guard & external backend CLI | Done | `d604fc1` (merged `b37a979`) | T028 | review-driven |
| F024 | Fix T029 review findings: restore exact collision verification, mesh isolation & worker/renderer lifecycle | Done | `119931d` (merged `a194fbc`) | T029 | review-driven |
| F025 | Fix T030 review findings: verify OCCT recovery geometry, preserve feature history, reject singular contacts & clean-boolean fast path | Done | `21f2b77` (merged `226bb7f`) | T030 | review-driven |
| F026 | Fix 12 T031 & F024 review findings: hollow-body collision checks, Q*P^-1 assembly transforms, VTK cache safety, persistent lineage & <=3.8 s cold hand build | Done | `5696369` (merged `9b94813`) | T031, F024 | review-driven |
| F027 | Fix F025 review findings: blind-bore floor protection, disconnected vertex fan rejection & complete pre-heal face ancestry | Done | `d01c01d` (merged `fdafa2e`) | F025 | review-driven |
| F028 | Fix T032 review findings: JSON joint pose tuple normalization, inward-facing STEP hole detection, MCP output guard on all 4 writers & JPEG load() | Done | `cdcb567` (merged `4b3cd42`) | T032 | review-driven |
| F029 | Fix F026 review finding: split Manifold smooth face clusters at provenance boundaries | Done | `9e39c5d` (merged `2b2c004`) | F026 | review-driven |

## Dependency Graph & Parallel Waves

```text
Wave 0 (Foundation)
  [T001] Scaffold + Kernel Protocol + Conformance Suite
     │
     ├──────────────────────────────┬──────────────────────────────┐
     ▼                              ▼                              ▼
Wave 1 (3-way parallel — zero shared files)
  [T002] OcctKernel           [T003] ManifoldKernel          [T004] Runtime Models,
  (cad/kernel/occt.py)        + SMLib/RustBrep Adapters      GLB/PickMap & Renderer
     │                        (cad/kernel/manifold.py,       (cad/runtime/models.py,
     │                         cad/kernel/adapters.py)        artifacts.py, renderer.py)
     ├──────────────────────┐       │                              │
     │                      ▼       │                              ├──────────────────┐
Wave 2 (2-way parallel)     │       │                              │                  ▼
  [T005] Python Modeling DSL│       │                              │   [T006] Thin Browser Viewer
  (cad/dsl/*)               │       │                              │   (viewer/* — Vite+React+Three)
     │                      │       │                              │                  │
     └──────────┬───────────┘       │                              │                  │
                ▼                   │                              │                  │
Wave 3 (Build Runtime Gate)         │                              │                  │
  [T007] Sandboxed Build & Verify   │◄─────────────────────────────┘                  │
  (cad/runtime/sandbox.py,          │                                                 │
   cad/runtime/_worker.py)          │                                                 │
     │                              │                                                 │
     ├──────────────────────────────┼──────────────────────────────┐                  │
     ▼                              ▼                              ▼                  │
Wave 4 (3-way parallel — zero shared files)                                           │
  [T008] Agent Tools &        [T011] Eval Corpus:            [T012] Eval Corpus:      │
  MCP Stdio Server            Tier 1 & Tier 2 (11 cases)     Tier 3 & Tier 4 (9 cases)│
  (cad/agent/tools.py,        (evals/cases/t1_*, t2_*)       (evals/cases/t3_*, t4_*) │
   cad/agent/mcp_server.py)         │                              │                  │
     │                              │                              │                  │
     ├───────────────┐              │                              │                  │
     ▼               ▼              │                              │                  │
Wave 5 (2-way parallel — zero shared files)                                           │
  [T009] Agent Loop  [T010] FastAPI + WS Server                                       │
  (cad/agent/loop.py,(cad/server/*) │                              │                  │
   cad/agent/llm.py)        │       │                              │                  │
     │                      │       │                              │                  │
     ├──────────────────────┼───────┴──────────────────────────────┘                  │
     ▼                      │                                                         │
Wave 6 (Eval Scorecard)     │                                                         │
  [T013] Eval Runner &      │  (also consumes T003 ManifoldKernel)                    │
  Head-to-Head Kernel Eval  │                                                         │
  (evals/schema.py,         │                                                         │
   evals/runner.py)         │                                                         │
     │                      │                                                         │
     └──────────────────────┴──────────────────────────┬──────────────────────────────┘
                                                       ▼
Wave 7 (Final Wiring & E2E Verification)
  [T014] Unified CLI (`cad/cli.py`) & End-to-End Integration Suite (`tests/test_cli_e2e.py`)
```

## Parallel Execution Notes

- **Dependency lock stability:** `T001` declares all Python dependencies in `pyproject.toml` upfront so Waves 1–6 workers never contend on `pyproject.toml` or `uv.lock`.
- **Zero-collision kernel registry:** `cad/kernel/__init__.py` (created in `T001`) lazily resolves built-in backends (`occt`, `manifold`, `smlib`, `rust_brep`) by module path via `importlib`, so `T002` and `T003` never modify `__init__.py`.
- **Frontend isolation:** `T006` lives entirely inside `viewer/` with its own `package.json` and `pnpm-lock.yaml`, parallelizing cleanly against Python work in Wave 2+.
- **Eval corpus isolation:** `T011` owns `evals/cases/t1_*` and `evals/cases/t2_*`; `T012` owns `evals/cases/t3_*` and `evals/cases/t4_*`; `T013` owns `evals/__init__.py`, `evals/schema.py`, and `evals/runner.py`.

---

## Audit & Hardening Wave Plan (`F013`–`F015`, `T015`–`T019`)

Derived from the Principal CAD Architect audit. Every parallel wave below had **zero shared files** between sibling tickets so parallel workers could execute in separate git worktrees without merge conflicts.

```text
Audit Wave 0 (Kernel Protocol + OCCT Correctness Gate)
  [F013] OCCT Single-Solid & Non-Manifold Validation, 2D Sketch Winding & Contract Parity
  (cad/kernel/protocol.py, adapters.py, occt.py, tests/kernel_conformance.py, test_kernel_occt.py)
     │
     ├──────────────────────────────────────────────┐
     ▼                                              ▼
Audit Wave 1 (2-way parallel — zero shared files)
  [F014] Manifold Validity, 2D Sketch &             [F015] DSL & Runtime Verification Correctness,
         Rigid Transform / Interference Parity             Interference Dedup & Expect Fixes
  (cad/kernel/manifold.py,                          (cad/dsl/context.py, part.py, assembly.py,
   tests/test_kernel_manifold.py)                    __init__.py, cad/runtime/_worker.py,
     │                                               tests/test_dsl.py, test_sandbox_runtime.py)
     │                                                 │
     │             ┌───────────────────────────────────┴────────────────────────────────┐
     │             ▼                                                                    ▼
     │   Audit Wave 2 (2-way parallel — zero shared files)
     │     [T015] Min-Clearance Verification,                                   [T018] Standard Mechanical
     │            Param Enum Choices & CLI Ergonomics                                  Features & 2D Sketch Helpers
     │     (cad/dsl/params.py, context.py, __init__.py,                         (cad/dsl/features.py, sketch.py,
     │      cad/runtime/models.py, sandbox.py,                                   part.py,
     │      cad/agent/tools.py, cad/cli.py,                                      tests/test_features_and_sketch.py)
     │      viewer/src/types.ts, ParamPanel.tsx,
     │      tests/test_dsl_params_clearance.py, test_cli_e2e.py)
     │             │
     │             ▼
     ├─────────────┼──────────────────────────────────┐
     ▼             ▼                                  │
Audit Wave 3 (2-way parallel — zero shared files)     │
  [T019] Hierarchical Colored XCAF STEP               [T016] Articulated Assembly Kinematics, Joints/Mates,
         Export with Prototype Instancing                    Named Poses, Motion Sweeps & Grouped Exploded Views
  (cad/kernel/protocol.py, occt.py,                   (cad/dsl/kinematics.py, assembly.py, __init__.py,
   manifold.py, adapters.py,                           cad/runtime/renderer.py, _worker.py,
   tests/test_step_xcaf.py)                            tests/test_kinematics.py, test_renderer.py)
     │                                                   │
     └─────────────────────────┬─────────────────────────┘
                               ▼
Audit Wave 4 (Capstone Integration)
  [T017] Engineering Materials, Assembly Mass Properties (Parallel-Axis Inertia), BOM Export & STEP Wiring
  (cad/dsl/materials.py, part.py, assembly.py, __init__.py, cad/runtime/_worker.py, cad/cli.py,
   tests/test_materials_bom.py)
```

## OCCT 8.0 Kernel Expansion Waves (`T020`–`T026`, `F016`–`F021`)

All seven OCCT 8.0 expansion tickets landed behind dedicated `_occt_*.py` modules with follow-up correctness review passes (`F016`–`F021`). See [COVERAGE.md](../COVERAGE.md) for the complete before/after capability matrix.

```text
Wave 5 (Core Geometry, Features & Queries)
  [T020] 3D Curves, Helices, Torus/Wedge, PipeShell, Guide-Loft & ISO Threads (_occt_curves.py, curves3d.py)
  [T021] Variable Fillets, DA Chamfers, Diagnostics, 3D Offset & Thicken      (_occt_features.py)
  [T024] Principal Inertia, Point-in-Solid, Curvature & Topology Adjacency    (_occt_queries.py, selectors.py)
     │
     ├──────────────────────────────────────────────────────┐
     ▼                                                      ▼
Wave 6 (Surfaces & Advanced Booleans/Healing)
  [T022] NURBS/Bezier Surfaces, Coons/Filling & Sewing      [T023] Fuzzy Booleans, Splitter, Section,
         (_occt_surfaces.py, surfaces.py)                          Projection, Wrap/Emboss, Healing & Defeaturing
                                                                   (_occt_bop.py)
     │                                                      │
     └──────────────────────────┬───────────────────────────┘
                                ▼
Wave 7 (2D Drawings & Full Interop / Adaptive Meshing)
  [T025] HLR 2D Projections & SVG / DXF Drawing Export      [T026] Multi-Format Interop (IGES/BREP/STL/
         (_occt_hlr.py, drawing.py, cli `export-drawing`)          glTF/OBJ/AP242) & Adaptive Meshing
                                                                   (_occt_interop.py, cli `export`)
```
