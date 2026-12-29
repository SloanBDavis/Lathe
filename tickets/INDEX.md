# Implementation Tickets Index

Complete end-to-end breakdown of the Agent-Native CAD system specified in [ARCHITECTURE.md](../ARCHITECTURE.md). All four architectural phases are decomposed into 14 modular tickets with explicit file ownership so up to 3 tickets can execute in parallel in separate git worktrees without merge conflicts.

## Ticket Table

| ID | Title | Status | Dependencies | File |
| :--- | :--- | :--- | :--- | :--- |
| T001 | Project Scaffold, Kernel Protocol & Conformance Suite | done | none | [T001-project-scaffold-and-kernel-protocol.md](T001-project-scaffold-and-kernel-protocol.md) |
| T002 | Native OCCT Kernel Backend (`OcctKernel`) | done | T001 | [T002-occt-kernel-backend.md](T002-occt-kernel-backend.md) |
| T003 | Second Swappable Kernel (`ManifoldKernel`) & External Adapters | done | T001 | [T003-manifold-kernel-and-external-adapters.md](T003-manifold-kernel-and-external-adapters.md) |
| T004 | Runtime Schemas, GLB/PickMap Artifacts & Headless Renderer | done | T001 | [T004-runtime-models-artifacts-and-renderer.md](T004-runtime-models-artifacts-and-renderer.md) |
| T005 | Python Modeling DSL (`cad/dsl/`) | done | T001, T002 | [T005-python-modeling-dsl.md](T005-python-modeling-dsl.md) |
| T006 | Thin Browser Viewer Frontend (`viewer/`) | done | T004 | [T006-thin-threejs-browser-viewer.md](T006-thin-threejs-browser-viewer.md) |
| T007 | Sandboxed Build & Verification Runtime (`cad/runtime/sandbox.py`) | done | T002, T004, T005 | [T007-sandboxed-build-and-verify-runtime.md](T007-sandboxed-build-and-verify-runtime.md) |
| T008 | Agent Tool Surface & MCP Stdio Server (`cad/agent/`) | done | T007 | [T008-agent-tools-and-mcp-server.md](T008-agent-tools-and-mcp-server.md) |
| T009 | Autonomous Agent Edit-Verify-Fix Loop (`cad/agent/loop.py`) | done | T008 | [T009-autonomous-agent-loop.md](T009-autonomous-agent-loop.md) |
| T010 | Local FastAPI + WebSocket Daemon (`cad/server/`) | done | T008 | [T010-local-fastapi-websocket-server.md](T010-local-fastapi-websocket-server.md) |
| T011 | Eval Corpus: Tier 1 & Tier 2 Real-Part Cases (11 Parts) | done | T005, T007 | [T011-eval-corpus-tier1-and-tier2.md](T011-eval-corpus-tier1-and-tier2.md) |
| T012 | Eval Corpus: Tier 3 & Tier 4 Assemblies, Revisions & STEP (9 Cases) | done | T005, T007 | [T012-eval-corpus-tier3-and-tier4.md](T012-eval-corpus-tier3-and-tier4.md) |
| T013 | Eval Runner, Scorecard & Head-to-Head Kernel Comparison | done | T003, T007, T009, T011, T012 | [T013-eval-runner-and-kernel-comparison.md](T013-eval-runner-and-kernel-comparison.md) |
| T014 | Unified CLI Entrypoint & End-to-End Integration Suite | done | T006, T008, T009, T010, T013 | [T014-unified-cli-and-e2e-integration.md](T014-unified-cli-and-e2e-integration.md) |
| F001 | Fix `OcctKernel` Face Orientation Collisions, Outward Shell, Validation & XCAF Instance Names | done | T002 | [F001-occt-kernel-correctness-fixes.md](F001-occt-kernel-correctness-fixes.md) |
| F002 | Fix `ManifoldKernel` Hole Winding, 3D Loft Alignment, Boolean Cylinder Classification, Non-Orthogonal Draft & Axis-Crossing Revolve | done | T003 | [F002-manifold-kernel-correctness-fixes.md](F002-manifold-kernel-correctness-fixes.md) |
| F003 | Fix Sandbox Runtime Entity ID Consistency, Per-Sample Sweep Isolation, Stage 1 Error Handling & Cache Preservation | done | T007 | [F003-sandbox-runtime-correctness-fixes.md](F003-sandbox-runtime-correctness-fixes.md) |
| F004 | Verify that Tier 4 models use the STEP fixture | done | T012 | [F004-step-import-verification.md](F004-step-import-verification.md) |
| F005 | Preserve complete rendered cache entries and repair F003 acceptance | done | F003 | [F005-sandbox-cache-consistency.md](F005-sandbox-cache-consistency.md) |
| F006 | Guard agent edits and validate critic responses and diff insertions | done | T009 | [F006-agent-edit-safety.md](F006-agent-edit-safety.md) |
| F007 | Wire the default prompt runner and protect model and export writes | done | T010 | [F007-server-edit-and-export-safety.md](F007-server-edit-and-export-safety.md) |
| F008 | Grade the visual rubric independently in agent evals | done | T013 | [F008-independent-visual-rubric.md](F008-independent-visual-rubric.md) |
| F009 | Reject custom view outputs hard-linked to the model | done | F006 | [F009-agent-view-hard-links.md](F009-agent-view-hard-links.md) |
| F010 | Reject hard-linked STEP targets and shadowed parameter defaults | done | F007 | [F010-server-export-and-parameter-collisions.md](F010-server-export-and-parameter-collisions.md) |
| F011 | Protect CLI model sources and eval baselines from output collisions | done | T014 | [F011-cli-output-collisions.md](F011-cli-output-collisions.md) |
| F012 | Reject global PARAMS rebinding in nested scopes | done | F010 | [F012-server-global-params-rebinding.md](F012-server-global-params-rebinding.md) |
| F013 | Fix `OcctKernel` Single-Solid & Non-Manifold Validation, 2D Sketch Winding Extrusion, and Kernel Contract Parity | done | none | [F013-occt-validity-winding-and-contract-fixes.md](F013-occt-validity-winding-and-contract-fixes.md) |
| F014 | Fix `ManifoldKernel` Single-Solid & Non-Manifold Validation, 2D Sketch Integrity, Rigid Transforms & Interference Parity | todo | F013 | [F014-manifold-validity-sketch-and-contract-fixes.md](F014-manifold-validity-sketch-and-contract-fixes.md) |
| F015 | Fix DSL & Runtime Verification Correctness, Deduplicate Interference Checks, and Add `Assembly.bbox()` / Degree Transform Helper | todo | F013 | [F015-dsl-runtime-verification-correctness-and-dedup.md](F015-dsl-runtime-verification-correctness-and-dedup.md) |
| T015 | Minimum Clearance Verification, `Param` Enum Choices & CLI/Toolset Ergonomics | todo | F015 | [T015-minimum-clearance-param-enums-and-cli-ergonomics.md](T015-minimum-clearance-param-enums-and-cli-ergonomics.md) |
| T016 | Articulated Assembly Kinematics, Joints/Mates, Named Poses, Motion Sweeps & Grouped Exploded Views | todo | T015 | [T016-articulated-kinematics-joints-poses-and-exploded-groups.md](T016-articulated-kinematics-joints-poses-and-exploded-groups.md) |
| T017 | Engineering Materials, Assembly Mass Properties (Parallel-Axis Inertia), BOM Export & XCAF STEP Assembly Wiring | todo | T016, T019 | [T017-materials-mass-properties-and-bom-export.md](T017-materials-mass-properties-and-bom-export.md) |
| T018 | Standard Mechanical Features (ISO Holes, Counterbore/Countersink, Grid Patterns, Ribs) & 2D Sketch Helpers | todo | F015 | [T018-standard-mechanical-features-and-sketch-helpers.md](T018-standard-mechanical-features-and-sketch-helpers.md) |
| T019 | Hierarchical Colored XCAF STEP Assembly Export with Prototype Instancing | todo | F013, F014 | [T019-xcaf-hierarchical-colored-step-export.md](T019-xcaf-hierarchical-colored-step-export.md) |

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

Derived from the Principal CAD Architect audit (`/workspace/cad-agent-runs/audit-2026-12-29/AUDIT_REPORT.md`). Every parallel wave below has **zero shared files** between sibling tickets so parallel Neon and Astra workers can execute in separate git worktrees without merge conflicts.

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

### Audit Wave File-Ownership Guardrails

- **Wave 1 (`F014` ∥ `F015`):** `F014` touches only `cad/kernel/manifold.py` + `tests/test_kernel_manifold.py`; `F015` touches only `cad/dsl/*` + `cad/runtime/_worker.py` + DSL/sandbox tests.
- **Wave 2 (`T015` ∥ `T018`):** `T015` owns `params.py`, `context.py`, `__init__.py`, `models.py`, `sandbox.py`, `tools.py`, `cli.py`, and `viewer/`; `T018` owns `features.py`, `sketch.py`, and `part.py` (methods attach directly to `Sketch` and `Part`, avoiding `__init__.py`).
- **Wave 3 (`T016` ∥ `T019`):** `T016` owns `cad/dsl/kinematics.py`, `assembly.py`, `__init__.py`, `cad/runtime/renderer.py`, `_worker.py`; `T019` owns `cad/kernel/*` + `tests/test_step_xcaf.py`.
- **Wave 4 (`T017`):** Integrates `materials.py` + `Assembly.bom()` / `Assembly.mass_properties()` + `cad bom` CLI + wires `T016` groups/colors into `T019` `export_step()`.
