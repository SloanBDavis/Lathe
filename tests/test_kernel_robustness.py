"""Tests for T030: kernel robustness, logged recovery & history-preserving healing."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from cad.dsl import Part, Plane, Sketch, Y, build_context, feature
from cad.kernel.adapters import RustBrepKernel
from cad.kernel.manifold import ManifoldKernel
from cad.kernel.occt import OcctKernel
from cad.kernel.protocol import FallbackRecord, KernelError
from cad.runtime.models import BuildReport
from cad.runtime.sandbox import BuildOptions, build_model
from evals.stress import run_stress_eval

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def occt():
    kernel = OcctKernel()
    try:
        yield kernel
    finally:
        kernel.close()


@pytest.fixture
def ctx(occt):
    with build_context(occt) as context:
        yield context


def _cad_command(*args: str) -> list[str]:
    cad_bin = Path(sys.executable).parent / "cad"
    if cad_bin.is_file():
        return [str(cad_bin), *args]
    return [sys.executable, "-m", "cad.cli", *args]


# --- 1. Boolean Recovery & Logging ---


def test_boolean_recovery_and_logging(ctx, occt):
    """Near-coplanar rotated cylinder cut fails with allow_fallback=False and recovers cleanly."""
    base = Part.cylinder(5.0, 10.0)
    cutter = Part.cylinder(5.0, 10.0).rotate(Y, 1e-5).translate(0.0, 0.0, 5.0)

    occt.clear_fallbacks()
    with pytest.raises(KernelError) as exc:
        base.cut(cutter, allow_fallback=False)
    assert exc.value.code == "BOOLEAN_FAILED"
    assert exc.value.op == "boolean"
    assert occt.fallbacks() == []

    recovered = base.cut(cutter, allow_fallback=True)
    report = recovered.validate()
    assert report.valid and report.is_closed_manifold and report.solid_count == 1
    assert recovered.mass_properties().volume == pytest.approx(
        math.pi * 25.0 * 5.0, rel=1e-4
    )

    fbs = occt.fallbacks()
    assert len(fbs) == 1
    rec = fbs[0]
    assert isinstance(rec, FallbackRecord)
    assert rec.op == "boolean:cut"
    assert rec.strategy
    assert rec.reason
    assert rec.geometry_changed is False
    assert rec.applied_params["fuzzy_tol"] > rec.original_params["fuzzy_tol"]

    occt.clear_fallbacks()
    assert occt.fallbacks() == []


def test_boolean_all_stages_fail_reports_strategies_without_logging_fallback(ctx, occt):
    """Disjoint intersection fails cleanly and summarizes attempted recovery strategies."""
    b1 = Part.box(10, 10, 10)
    b2 = Part.box(10, 10, 10).translate(50, 0, 0)

    occt.clear_fallbacks()
    with pytest.raises(KernelError) as exc:
        b1.intersect(b2, allow_fallback=True)
    assert exc.value.code == "BOOLEAN_FAILED"
    assert "fuzzy_tol" in exc.value.message
    assert "pre_heal_and_simplify" in exc.value.message
    assert exc.value.message.endswith("Empty result")
    assert occt.fallbacks() == []


# --- 2. Fillet Diagnostics & Opt-In Radius Fallback ---


def test_fillet_max_feasible_radius_diagnostic_no_silent_shrink(ctx, occt):
    """Oversized fillet must raise FILLET_FAILED with actionable max_feasible_radius and 0 fallbacks."""
    box = Part.box(10, 10, 10)
    edges = box.edges()

    occt.clear_fallbacks()
    with pytest.raises(KernelError) as exc:
        box.fillet(edges, 6.0)
    err = exc.value
    assert err.code == "FILLET_FAILED"
    assert err.op == "fillet"
    assert occt.fallbacks() == []
    assert "max_feasible_radius=" in err.message
    assert err.details["requested_radius"] == pytest.approx(6.0)
    assert err.details["faulty_edge_ids"]
    max_r = err.details["max_feasible_radius"]
    assert isinstance(max_r, float) and math.isfinite(max_r) and 0.0 < max_r < 6.0

    # Passing the reported max_feasible_radius back to fillet() must actually succeed!
    ok_part = box.fillet(edges, max_r)
    rep = ok_part.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1
    assert occt.fallbacks() == []


def test_fillet_opt_in_radius_fallback_and_min_ratio_guard(ctx, occt):
    """Opt-in allow_radius_fallback=True shrinks radius with geometry_changed=True logged."""
    box = Part.box(10, 10, 10)
    edges = box.edges()

    occt.clear_fallbacks()
    shrunk = box.fillet(edges, 6.0, allow_radius_fallback=True)
    rep = shrunk.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1

    fbs = occt.fallbacks()
    assert len(fbs) == 1
    rec = fbs[0]
    assert rec.op == "fillet"
    assert rec.strategy == "radius_reduction"
    assert rec.geometry_changed is True
    assert rec.original_params["radius"] == pytest.approx(6.0)
    assert 0.0 < rec.applied_params["radius"] < 6.0

    # Hugely oversized radius violates min_radius_ratio (max_r < 50 * 0.25) and must still fail.
    occt.clear_fallbacks()
    with pytest.raises(KernelError) as exc:
        box.fillet(edges, 50.0, allow_radius_fallback=True)
    assert exc.value.code == "FILLET_FAILED"
    assert occt.fallbacks() == []


def test_fillet_same_radius_recovery_competing_roots_and_quasi_angular(
    ctx, occt, monkeypatch
):
    """Same-radius recovery strategies preserve exact radius and mark geometry_changed=False."""
    p = Part.box(32, 20, 5).union(
        *(Part.cylinder(5, 9).translate(x, 10, 4) for x in (10, 22.000001))
    )
    edges = p.edges().circular().bottom()

    occt.clear_fallbacks()
    with pytest.raises(KernelError) as exc:
        p.fillet(edges, 1.0, allow_fallback=False)
    assert exc.value.code == "FILLET_FAILED"
    assert occt.fallbacks() == []

    recovered = p.fillet(edges, 1.0, allow_fallback=True)
    rep = recovered.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1
    fbs = occt.fallbacks()
    assert len(fbs) == 1
    assert fbs[0].op == "fillet"
    assert fbs[0].strategy == "sequential_contours"
    assert fbs[0].geometry_changed is False
    assert fbs[0].applied_params["radius"] == pytest.approx(1.0)

    # Verify same-radius rational -> quasi_angular fallback path explicitly.
    from OCP.ChFi3d import ChFi3d_Rational

    from cad.kernel import _occt_features

    real_try = _occt_features._try_fillet_build

    def fail_rational(base, sel, radius, shape_enum, **kwargs):
        if shape_enum == ChFi3d_Rational:
            return None, None, "simulated rational failure", None
        return real_try(base, sel, radius, shape_enum, **kwargs)

    monkeypatch.setattr(_occt_features, "_try_fillet_build", fail_rational)
    occt.clear_fallbacks()
    box = Part.box(10, 10, 10)
    qa_part = box.fillet([box.edges().first()], 1.0, fillet_shape="rational")
    assert qa_part.validate().valid
    qa_fbs = occt.fallbacks()
    assert len(qa_fbs) == 1
    assert qa_fbs[0].op == "fillet"
    assert qa_fbs[0].strategy == "fillet_shape_quasi_angular"
    assert qa_fbs[0].geometry_changed is False
    assert qa_fbs[0].applied_params["radius"] == pytest.approx(1.0)
    assert qa_fbs[0].applied_params["fillet_shape"] == "quasi_angular"


# --- 3. Chamfer Diagnostics & Opt-In Distance Fallback ---


def test_chamfer_max_feasible_distance_and_opt_in_fallback(ctx, occt):
    """Oversized chamfer reports max_feasible_distance without silent shrink; opt-in reduces & logs."""
    box = Part.box(10, 10, 10)
    edges = box.edges().top()

    occt.clear_fallbacks()
    with pytest.raises(KernelError) as exc:
        box.chamfer(edges, 6.0)
    err = exc.value
    assert err.code == "FILLET_FAILED"
    assert err.op == "chamfer"
    assert occt.fallbacks() == []
    assert "max_feasible_distance=" in err.message
    max_d = err.details["max_feasible_distance"]
    assert isinstance(max_d, float) and math.isfinite(max_d) and 0.0 < max_d < 6.0

    # Passing max_feasible_distance back to chamfer() succeeds cleanly.
    ok_part = box.chamfer(edges, max_d)
    assert ok_part.validate().valid
    assert occt.fallbacks() == []

    # Opt-in allow_radius_fallback=True shrinks and logs geometry_changed=True.
    shrunk = box.chamfer(edges, 6.0, allow_radius_fallback=True)
    assert shrunk.validate().valid
    fbs = occt.fallbacks()
    assert len(fbs) == 1
    assert fbs[0].op == "chamfer"
    assert fbs[0].strategy == "radius_reduction"
    assert fbs[0].geometry_changed is True
    assert fbs[0].original_params["d1"] == pytest.approx(6.0)
    assert 0.0 < fbs[0].applied_params["d1"] < 6.0


# --- 4. Shell & 3D Offset Recovery + Logging ---


def test_shell_and_offset_3d_recovery_and_disable_flag(ctx, occt):
    """Shell and offset_3d recover cleanly with allow_fallback=True and fail when disabled."""
    # Shell case: thin_concave_return fails primary at tol=1e-5, recovers at tol=1e-6.
    body = Part.box(30, 20, 12).cut(Part.box(12, 10, 14).translate(9, 4.00001, -1))
    top = body.faces().top()

    occt.clear_fallbacks()
    with pytest.raises(KernelError) as exc:
        body.shell(top, 2.0, allow_fallback=False)
    assert exc.value.code == "SHELL_FAILED"
    assert occt.fallbacks() == []

    shelled = body.shell(top, 2.0, allow_fallback=True)
    rep = shelled.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1
    fbs = occt.fallbacks()
    assert len(fbs) == 1
    assert fbs[0].op == "shell"
    assert fbs[0].geometry_changed is False
    assert fbs[0].applied_params["tolerance"] != fbs[0].original_params["tolerance"]

    # Offset_3d case: collapsing_offset fails primary (no solid), recovers via shell_to_solid.
    tube = Part.cylinder(10, 10).cut(Part.cylinder(8, 12).translate(0, 0, -1))
    occt.clear_fallbacks()
    with pytest.raises(KernelError) as exc_off:
        tube.offset_3d(-0.95, allow_fallback=False)
    assert exc_off.value.code == "SHELL_FAILED"
    assert occt.fallbacks() == []

    eroded = tube.offset_3d(-0.95, allow_fallback=True)
    rep_off = eroded.validate()
    assert rep_off.valid and rep_off.is_closed_manifold and rep_off.solid_count == 1
    assert eroded.mass_properties().volume == pytest.approx(45.8044, abs=1e-2)
    off_fbs = occt.fallbacks()
    assert len(off_fbs) == 1
    assert off_fbs[0].op == "offset_3d"
    assert off_fbs[0].strategy == "shell_to_solid"
    assert off_fbs[0].geometry_changed is False


# --- 5. History-Preserving heal() ---


def test_history_preserving_heal_unify_imprint_and_sew(ctx, occt):
    """heal() must preserve complete face history through unify, imprint, and sew."""
    # 1. Coplanar union split box (10 faces -> 6 unified faces; 4 merged faces map to 2 ancestors each).
    with feature("left_half"):
        b1 = Part.box(10, 10, 10)
    with feature("right_half"):
        b2 = Part.box(10, 10, 10).translate(10, 0, 0)
    split_box = b1.union(b2, simplify=False)
    pre_ids = set(split_box.faces().ids())
    assert len(pre_ids) == 10

    with feature("healed_box"):
        healed = split_box.heal(unify_same_domain=True)
    rep = healed.validate()
    assert rep.valid and rep.is_closed_manifold and rep.solid_count == 1
    out_ids = set(healed.faces().ids())
    assert len(out_ids) == 6

    history = occt.last_face_history()
    assert history is not None
    assert set(history.keys()) == out_ids
    merged_count = 0
    for out_fid in out_ids:
        ancestors = history[out_fid]
        assert ancestors
        assert set(ancestors).issubset(pre_ids)
        if len(ancestors) == 2:
            merged_count += 1
    assert merged_count == 4

    # Provenance chain stays intact across heal(): unmerged end faces retain
    # their original feature labels, and merged 2-parent faces are tracked.
    prov = ctx.face_provenance(healed.shape_id)
    assert len(prov) == 6
    assert any("(left_half)" in label for label in prov.values())
    assert any("(right_half)" in label for label in prov.values())

    # 2. Imprinted box -> heal(unify_same_domain=True) maps unified top face back to both imprinted halves.
    box = Part.box(10, 10, 10)
    imprinted = box.imprint(Sketch(Plane.xy(12)).circle(2.0, (5.0, 5.0)))
    imp_pre_ids = set(imprinted.faces().ids())
    assert len(imp_pre_ids) == 7

    un_imp = imprinted.heal(unify_same_domain=True)
    imp_out_ids = set(un_imp.faces().ids())
    assert len(imp_out_ids) == 6
    imp_hist = occt.last_face_history()
    assert imp_hist is not None
    assert set(imp_hist.keys()) == imp_out_ids
    for out_fid, anc in imp_hist.items():
        assert anc and set(anc).issubset(imp_pre_ids)
    assert any(len(anc) == 2 for anc in imp_hist.values())

    # 3. Sew disconnected faces compound back into a solid with complete face history.
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound

    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    box_faces = list(box.faces())
    box_fids = {f.id for f in box_faces}
    for f in box_faces:
        builder.Add(compound, occt._faces[f.id])
    unsewn_id = occt._store(compound)
    sewn_id = occt.heal(unsewn_id, sew=True, tolerance=1e-4)
    assert occt.validate(sewn_id).valid
    sewn_hist = occt.last_face_history()
    sewn_out_ids = {f.id for f in occt.entities(sewn_id, "face")}
    assert sewn_hist is not None
    assert set(sewn_hist.keys()) == sewn_out_ids
    for anc in sewn_hist.values():
        assert anc and set(anc).issubset(box_fids)


# --- 6. BuildReport, CLI Surfacing, Manifold & Adapter Contracts ---


def test_build_report_and_cli_surface_fallbacks(tmp_path: Path):
    """build_model() and cad build (human + --json) must explicitly surface triggered fallbacks."""
    model_path = tmp_path / "fallback_model.py"
    model_path.write_text(
        """\
from cad.dsl import Part

def build():
    box = Part.box(10, 10, 10)
    return box.fillet(box.edges(), 6.0, allow_radius_fallback=True).named("rounded")
""",
        encoding="utf-8",
    )

    report = build_model(
        model_path,
        BuildOptions(kernel="occt", render_views=False, use_cache=False),
    )
    assert report.ok is True
    assert len(report.fallbacks) == 1
    fb = report.fallbacks[0]
    assert fb.op == "fillet"
    assert fb.strategy == "radius_reduction"
    assert fb.geometry_changed is True
    assert fb.original_params["radius"] == pytest.approx(6.0)
    assert 0.0 < fb.applied_params["radius"] < 6.0

    # Human-readable CLI output must show "Fallbacks (1):"
    human_proc = subprocess.run(
        _cad_command("build", str(model_path), "--no-render", "--no-cache"),
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert human_proc.returncode == 0, human_proc.stderr
    assert "Fallbacks (1):" in human_proc.stdout
    assert "radius_reduction" in human_proc.stdout
    assert "GEOMETRY CHANGED" in human_proc.stdout

    # JSON CLI output must include "fallbacks"
    json_proc = subprocess.run(
        _cad_command("build", str(model_path), "--no-render", "--no-cache", "--json"),
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert json_proc.returncode == 0, json_proc.stderr
    payload = json.loads(json_proc.stdout)
    assert "fallbacks" in payload
    assert len(payload["fallbacks"]) == 1
    assert payload["fallbacks"][0]["strategy"] == "radius_reduction"
    parsed = BuildReport.model_validate(payload)
    assert len(parsed.fallbacks) == 1


def test_manifold_and_adapter_fallback_protocol(monkeypatch):
    """ManifoldKernel returns empty fallbacks; _NativeAdapter delegates fallbacks & kwargs."""
    mk = ManifoldKernel()
    try:
        assert mk.fallbacks() == []
        mk.clear_fallbacks()
        b1 = mk.make_box(10, 10, 10, Plane.xy())
        b2 = mk.make_box(10, 10, 10, Plane((5, 0, 0), (0, 0, 1), (1, 0, 0)))
        res = mk.boolean("union", b1, [b2], allow_fallback=False)
        assert mk.validate(res).valid
        assert mk.fallbacks() == []
    finally:
        mk.close()

    calls: list[tuple[str, tuple, dict]] = []
    sample = FallbackRecord(op="fillet", strategy="radius_reduction", reason="test")

    def rec(name: str):
        def _fn(*args, **kwargs):
            calls.append((name, args, kwargs))
            return [sample] if name == "fallbacks" else 1

        return _fn

    bridge = SimpleNamespace(
        make_box=rec("make_box"),
        fallbacks=rec("fallbacks"),
        clear_fallbacks=rec("clear_fallbacks"),
        boolean=rec("boolean"),
        fillet=rec("fillet"),
        chamfer=rec("chamfer"),
        shell=rec("shell"),
        offset_3d=rec("offset_3d"),
        thicken=rec("thicken"),
    )
    monkeypatch.setitem(
        sys.modules,
        "brep_kernel",
        SimpleNamespace(__version__="1.0", Kernel=lambda: bridge),
    )

    adapter = RustBrepKernel()
    assert adapter.fallbacks() == [sample]
    adapter.clear_fallbacks()
    adapter.boolean("cut", 1, [2], allow_fallback=False)
    adapter.fillet(1, [2], 1.0, allow_fallback=False, allow_radius_fallback=True)
    adapter.chamfer(1, [2], 1.0, allow_fallback=False, allow_radius_fallback=True)
    adapter.shell(1, [2], 1.0, allow_fallback=False)
    adapter.offset_3d(1, 1.0, allow_fallback=False)
    adapter.thicken(1, 1.0, allow_fallback=False)

    by_name = {name: kwargs for name, _, kwargs in calls}
    assert by_name["boolean"] == {"allow_fallback": False}
    assert by_name["fillet"] == {
        "allow_fallback": False,
        "allow_radius_fallback": True,
    }
    assert by_name["chamfer"] == {
        "allow_fallback": False,
        "allow_radius_fallback": True,
    }
    assert by_name["shell"] == {"allow_fallback": False}
    assert by_name["offset_3d"]["allow_fallback"] is False
    assert by_name["thicken"]["allow_fallback"] is False


# --- 7. Stress Corpus Acceptance Gate (>= 90% pass rate) ---


def test_stress_corpus_target_pass_rate_and_fallback_logging():
    """Hardened OcctKernel achieves >= 90% positive pass rate with all fallbacks logged."""
    card = run_stress_eval(kernels=("occt",))
    (summary,) = card.summaries
    assert summary.total == 72
    assert summary.pass_rate >= 0.90
    assert summary.negative_passed == summary.negative_total == 2
    assert summary.altered_geometry_passed == 0
    assert summary.fallback_count > 0
    assert summary.fallback_count == sum(r.fallback_count for r in card.results)

    for row in card.results:
        assert row.fallback_count == len(row.fallbacks)
        if row.passed and row.kind == "positive":
            assert row.valid_manifold
            assert all(not fb["geometry_changed"] for fb in row.fallbacks)
        for fb in row.fallbacks:
            assert fb["op"] and fb["strategy"] and fb["reason"]
            assert isinstance(fb["original_params"], dict)
            assert isinstance(fb["applied_params"], dict)
            assert isinstance(fb["geometry_changed"], bool)
