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
    assert summary.passed >= 66
    assert summary.negative_passed == summary.negative_total == 2
    assert summary.altered_geometry_passed == 0
    # Independent operation witnesses, including sliver_heal which also
    # passed on the pre-T030 kernel without the stricter blend predicate.
    expected = {
        "collapsing_offset": "shell_to_solid",
        "eccentric_erosion": "shell_to_solid",
        "sliver_heal": "limit_tolerance",
        "collapsing_side": "limit_tolerance",
        "paired_lip_chamfers": "sequential_contours",
        "competing_roots": "sequential_contours",
        "thin_concave_return": "tolerance_tightening_1e-06",
        "pocket_against_wall": "tolerance_tightening_1e-06",
        "split_stock": "pre_unify_same_domain",
        "nozzle_seam": "pre_unify_same_domain",
    }
    disabled = run_stress_eval(
        kernels=("occt",), case_ids=tuple(expected), disable_recovery=True
    )
    for row in disabled.results:
        assert not row.passed and not row.fallbacks
        assert row.error_code in ("FILLET_FAILED", "SHELL_FAILED")
    assert {
        r.case_id: r.fallbacks[0]["strategy"] for r in card.results if r.fallbacks
    } == expected
    assert summary.fallback_count == len(expected)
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


def test_shell_preserves_partial_roof(ctx, occt):
    box = Part.box(10, 10, 10)
    stock = box.union(box.translate(10, 0, 0), simplify=False)
    left = stock.faces().top().filter(lambda f: f.centroid[0] < 10)
    try:
        result = stock.shell(left, 1)
    except KernelError as err:
        assert err.code == "SHELL_FAILED"
        assert "pre_heal_and_retry" in err.details["attempted_strategies"]
        assert not occt.fallbacks()
    else:
        assert result.classify_points([(5, 5, 9.5), (15, 5, 9.5)]) == ["out", "in"]


def test_clean_boolean_defers_diagnostics(ctx, monkeypatch):
    from cad.kernel import _occt_bop as bop

    def unexpected(*args, **kwargs):
        pytest.fail("Recovery diagnostics on clean boolean")

    monkeypatch.setattr(bop, "_analyze_boolean_inputs", unexpected)
    monkeypatch.setattr(bop, "_inspect_manifold_contact", unexpected)
    box = Part.box(10, 10, 10)
    assert box.union(box.translate(5, 0, 0)).mass_properties().volume == pytest.approx(
        1500
    )


def _force_boolean_stage(monkeypatch, stage):
    from cad.kernel import _occt_bop as bop

    run = bop._run_boolean_once
    calls = []

    def attempt(*args, **kwargs):
        calls.append((kwargs["fuzzy_tol"], kwargs["glue_enum"], kwargs["simplify"]))
        if (
            stage == "fuzzy"
            and kwargs["fuzzy_tol"] > 0
            or stage == "glue"
            and kwargs["glue_enum"] == bop.BOPAlgo_GlueShift
            or stage == "heal"
            and kwargs["simplify"]
        ):
            return run(*args, **kwargs)
        raise RuntimeError("forced primary failure")

    monkeypatch.setattr(bop, "_run_boolean_once", attempt)
    return calls


def test_boolean_gap_and_thin_wall(ctx, occt, monkeypatch):
    a = Part.box(10, 10, 10)
    b = a.translate(10.000005, 0, 0)
    assert a.union(b).mass_properties().volume == pytest.approx(2000)
    _force_boolean_stage(monkeypatch, "fuzzy")
    with pytest.raises(KernelError, match="forced primary"):
        a.union(b)
    tool = Part.box(3, 12, 12).translate(1, -1, -1)
    try:
        cut = a.cut(tool, tool.translate(3.000005, 0, 0))
    except KernelError as exc:
        assert exc.code == "BOOLEAN_FAILED"
    else:
        assert cut.classify_points([(4.0000025, 5, 5), (2, 5, 5), (6, 5, 5)]) == [
            "in",
            "out",
            "out",
        ]
    assert not occt.fallbacks()


@pytest.mark.parametrize("floor", [1e-6, 1.5e-6])
def test_forced_fuzzy_blind_bore(ctx, occt, monkeypatch, floor):
    stock = Part.box(10, 10, 10)
    tool = Part.cylinder(1, 11).translate(2, 2, floor)
    probes = [(2, 2, z) for z in (floor / 2, floor, 2 * floor)]
    expected = ["in", "on", "out"]
    assert stock.cut(tool).classify_points(probes, tol=1e-8) == expected
    calls = _force_boolean_stage(monkeypatch, "fuzzy")
    try:
        result = stock.cut(tool)
    except KernelError as exc:
        assert exc.code == "BOOLEAN_FAILED"
        assert "material" in exc.details["failures"]["fuzzy_tol_1e-05"]
        assert not occt.fallbacks()
    else:
        assert result.classify_points(probes, tol=1e-8) == expected
    assert calls[1][0] == 1e-5


@pytest.mark.parametrize(
    ("stage", "strategy"), [("glue", "glue_shift"), ("heal", "pre_heal_and_simplify")]
)
def test_forced_union_recovery(ctx, occt, monkeypatch, stage, strategy):
    a = Part.box(10, 10, 10)
    b = a.translate(10, 0, 0)
    original = [*a.faces(), *b.faces()]
    calls = _force_boolean_stage(monkeypatch, stage)
    result = a.union(b)
    assert result.mass_properties().volume == pytest.approx(2000)
    assert result.classify_points([(5, 5, 5), (15, 5, 5)]) == ["in", "in"]
    history = occt.last_face_history()
    assert history and set(history) == set(result.faces().ids())
    for face in result.faces():
        parents = {
            f.id
            for f in original
            if f.normal_or_axis == face.normal_or_axis
            and (stage == "heal" or f.centroid == pytest.approx(face.centroid))
            and f.centroid[0] != 10
        }
        assert parents and set(history[face.id]) == parents
    if stage == "heal":
        assert sorted(map(len, history.values())) == [1, 1, 2, 2, 2, 2]
    (event,) = occt.fallbacks()
    assert [c[0] for c in calls[:4]] == [0, 1e-5, 1e-4, 1e-3]
    assert event.strategy == strategy and not event.geometry_changed
    assert event.applied_params["glue"] == ("shift" if stage == "glue" else "off")
    assert event.applied_params["simplify"] == (stage == "heal")


@pytest.mark.parametrize("axis", [0, 1])
def test_incomplete_pre_heal_history_rejected(ctx, occt, monkeypatch, axis):
    from cad.kernel import _occt_bop as bop

    a = Part.box(10, 10, 10)
    b = a.translate(10, 0, 0)
    # Drop either the outer end or just one parent of a merged side.
    missing = next(f.id for f in a.faces() if f.centroid[axis] == 0)
    heal = bop._pre_heal_for_boolean

    def incomplete(*args):
        shape, lineage = heal(*args)
        return shape, {k: v for k, v in lineage.items() if missing not in v}

    monkeypatch.setattr(bop, "_pre_heal_for_boolean", incomplete)
    _force_boolean_stage(monkeypatch, "heal")
    stored = set(occt._shapes)
    with pytest.raises(KernelError) as err:
        a.union(b)
    assert "ancestry" in err.value.details["failures"]["pre_heal_and_simplify"]
    assert set(occt._shapes) == stored
    assert not occt.fallbacks()


@pytest.mark.parametrize("fault", ["missing", "empty", "store"])
def test_pre_heal_publication_failure(ctx, occt, monkeypatch, fault):
    from cad.kernel import _occt_bop as bop

    a = Part.box(10, 10, 10)
    b = a.translate(10, 0, 0)
    _force_boolean_stage(monkeypatch, "heal")
    compose = bop._compose_boolean_history

    def incomplete(*args):
        history = compose(*args)
        key, _ = history.popitem()
        if fault == "empty":
            history[key] = ()
        return history

    def unavailable(*args):
        raise RuntimeError("storage unavailable")

    if fault == "store":
        monkeypatch.setattr(occt, "_store", unavailable)
    else:
        monkeypatch.setattr(bop, "_compose_boolean_history", incomplete)
    stored = set(occt._shapes)
    with pytest.raises(KernelError) as err:
        a.union(b)
    reason = err.value.details["failures"]["pre_heal_and_simplify"]
    assert ("storage" if fault == "store" else "ancestry") in reason
    assert set(occt._shapes) == stored
    assert not occt.fallbacks()


def test_overlapping_tool_pair_prohibits_glue(ctx, occt, monkeypatch):
    from cad.kernel import _occt_bop as bop

    a = Part.box(10, 10, 10)
    calls = _force_boolean_stage(monkeypatch, "glue")
    with pytest.raises(KernelError):
        a.union(a.translate(10, 0, 0), a.translate(15, 0, 0))
    assert all(mode != bop.BOPAlgo_GlueShift for _, mode, _ in calls)
    assert not occt.fallbacks()


def test_failed_history_has_no_phantom_event(ctx, occt, monkeypatch):
    a = Part.box(10, 10, 10)
    _force_boolean_stage(monkeypatch, "fuzzy")
    feature = occt._feature

    def broken(*args, **kwargs):
        monkeypatch.setattr(occt, "_feature", feature)
        raise RuntimeError("history unavailable")

    monkeypatch.setattr(occt, "_feature", broken)
    result = a.union(a.translate(5, 0, 0))
    assert result.mass_properties().volume == pytest.approx(1500)
    (event,) = occt.fallbacks()
    assert event.applied_params["fuzzy_tol"] == 1e-4


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("simplify", [False, True])
def test_single_shell_disconnected_fan(ctx, occt, enabled, simplify):
    a = Part.box(10, 10, 10)
    bridge = (
        Part.box(2, 2, 15)
        .translate(3, 3, 1)
        .union(Part.box(11, 11, 2).translate(3, 3, 13))
    )
    b = Part.box(10, 10, 10).translate(10, 10, 10).union(bridge)
    with pytest.raises(KernelError) as err:
        a.union(b, allow_fallback=enabled, simplify=simplify)
    assert err.value.code == "BOOLEAN_FAILED"
    evidence = err.value.details["contact_evidence"]
    assert evidence["shell_count"] == 1
    assert evidence["disconnected_vertex_fan"]
    assert not occt.fallbacks()


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("shift", [(10, 10, 10), (10, 10, 0)])
def test_nonmanifold_contact_rejected(ctx, occt, shift, enabled):
    a = Part.box(10, 10, 10)
    with pytest.raises(KernelError) as err:
        a.union(a.translate(*shift), allow_fallback=enabled)
    assert err.value.code == "BOOLEAN_FAILED"
    evidence = err.value.details["contact_evidence"]
    assert evidence["max_vertex_shell_uses"] == 2
    assert evidence["non_manifold_edge_count"] == int(shift[2] == 0)
    assert not occt.fallbacks()


def test_grazing_cut_sections_and_adaptive_volume(ctx, occt):
    from evals.stress.cases import grazing_skew_cutter
    from evals.stress.verification import adaptive

    p = grazing_skew_cutter()
    assert adaptive(p) == pytest.approx(15999.99999597, abs=2e-7, rel=0)
    a = math.radians(27)

    def point(u, depth):
        return (20 + u * math.cos(a), 20 + u * math.sin(a), 10 - depth)

    assert p.classify_points(
        [point(12, 5e-6), point(-12, 12.5e-6), point(-12, 11.5e-6)], tol=1e-7
    ) == ["in", "in", "out"]
    assert not occt.fallbacks()


def test_stock_strips_before_and_after_step(ctx, occt):
    from evals.stress.verification import step_copy

    box = Part.box(20, 20, 5)
    source = box.union(box.translate(19.999999, 0, 0), simplify=False)
    imported = step_copy(source, "stock")
    for stock in [source, imported]:
        spans = [f.bbox.size[0] for f in stock.faces()]
        assert sum(abs(x - 1e-6) < 1e-8 for x in spans) == 4
        assert any(abs(e.bbox.size[0] - 1e-6) < 1e-8 for e in stock.edges())
    original = set(imported.faces().ids())
    result = imported.fillet(imported.edges().top(), 1.5)
    assert sum(abs((f.radius or 0) - 1.5) < 1e-8 for f in result.faces()) >= 4
    history = occt.last_face_history()
    assert history and all(set(ids) <= original for ids in history.values())
    (event,) = occt.fallbacks()
    assert (
        event.strategy == "pre_unify_same_domain"
        and event.applied_params["radius"] == 1.5
    )


@pytest.mark.parametrize("name", ["fillet", "chamfer"])
def test_strict_reduction_switches(ctx, occt, name):
    p = Part.box(10, 10, 10)
    edges = p.edges()
    for option in ["allow_fallback", "allow_radius_fallback"]:
        for bad in ["False", 1, 0, None]:
            with pytest.raises(TypeError):
                getattr(p, name)(edges, 6, **{option: bad})
            with pytest.raises(KernelError) as err:
                getattr(occt, name)(p.shape_id, edges.ids(), 6, **{option: bad})
            assert err.value.code == "INVALID_INPUT"
    for flags in [{}, {"allow_radius_fallback": False}]:
        with pytest.raises(KernelError):
            getattr(occt, name)(p.shape_id, edges.ids(), 6, **flags)
    with pytest.raises(KernelError):
        getattr(p, name)(edges, 30, allow_radius_fallback=True)
    assert not occt.fallbacks()
    reduced = getattr(occt, name)(
        p.shape_id, edges.ids(), 6, allow_fallback=False, allow_radius_fallback=True
    )
    assert occt.validate(reduced).valid
    (event,) = occt.fallbacks()
    assert event.geometry_changed and event.strategy == "radius_reduction"


@pytest.mark.parametrize("second", [None, 8.0])
def test_chamfer_exact_replay(ctx, occt, second):
    box = Part.box(20, 10, 4)
    edges = box.edges().top()
    ref = box.faces().top().single() if second else None
    with pytest.raises(KernelError) as exc:
        box.chamfer(
            edges, 4.031395275590551, second, ref_face=ref, allow_fallback=False
        )
    details = exc.value.details
    assert details["reason"] and details["requested_d2"] == second
    d1, d2 = details["max_feasible_distance"], details["max_feasible_d2"]
    if second:
        assert d2 / d1 == pytest.approx(second / 4.031395275590551)
    result = box.chamfer(edges, d1, d2, ref_face=ref, allow_fallback=False)
    assert result.validate().valid and not occt.fallbacks()


@pytest.mark.parametrize(
    ("name", "factory"),
    [("fillet", "BRepFilletAPI_MakeFillet"), ("chamfer", "BRepFilletAPI_MakeChamfer")],
)
def test_native_add_and_probe_exceptions(ctx, occt, monkeypatch, name, factory):
    from cad.kernel import _occt_features as features

    real = getattr(features, factory)
    attempts = []

    class Broken:
        def SetFilletShape(self, *args):
            pass

        def Add(self, *args):
            raise RuntimeError("primary Add failure")

    def make(base):
        attempts.append(base)
        if len(attempts) == 1:
            return Broken()
        if len(attempts) == 3:
            raise RuntimeError("later probe failure")
        return real(base)

    monkeypatch.setattr(features, factory, make)
    box = Part.box(10, 10, 10)
    edges = box.edges().top()
    with pytest.raises(KernelError) as exc:
        getattr(box, name)(edges, 2, allow_fallback=False)
    assert len(attempts) == 8
    assert exc.value.details["reason"] == "primary Add failure"
    assert set(exc.value.entity_ids) == set(edges.ids())
    assert exc.value.details["max_feasible_radius"] > 0 and not occt.fallbacks()


@pytest.mark.parametrize("swap", [False, True])
def test_symmetric_fuse_is_explicit(ctx, occt, monkeypatch, swap):
    from cad.dsl.surfaces import Surface
    from cad.kernel import _occt_features as features

    face = Part.box(10, 10, 10).faces().top().single()
    sheet = Surface(face.id)
    calls = []
    native = features._thicken_one_sided

    def attempt(shape, d, t, join):
        calls.append(d)
        if d == 2 or (swap and join == features.GeomAbs_Arc):
            raise KernelError("SHELL_FAILED", "thicken", "shifted failed")
        return native(shape, d, t, join)

    monkeypatch.setattr(features, "_thicken_one_sided", attempt)
    with pytest.raises(KernelError, match="shifted failed"):
        sheet.thicken(2, symmetric=True, allow_fallback=False)
    assert calls == [2] and not occt.fallbacks()
    solid = sheet.thicken(2, symmetric=True)
    assert solid.mass_properties().volume == pytest.approx(200)
    assert solid.classify_points([(5, 5, z) for z in (8.9, 9.1, 10.9, 11.1)]) == [
        "out",
        "in",
        "in",
        "out",
    ]
    (event,) = occt.fallbacks()
    assert event.geometry_changed is swap
    assert "shifted failed" in event.reason
    assert event.applied_params["construction"] == "symmetric_fuse"
    assert event.applied_params["join"] == ("intersection" if swap else "arc")
    assert calls[-2:] == [1, -1]
    history = occt.last_face_history()
    assert set(history) == set(solid.faces().ids())
    assert all(ids == (face.id,) for ids in history.values())


@pytest.mark.parametrize("stage", ["pre_heal_and_retry", "join_mode_fallback"])
def test_forced_shell_stages(ctx, occt, monkeypatch, stage):
    from cad.kernel import _occt_features as features

    box = Part.box(10, 10, 10)
    original = set(box.faces().ids())
    native = features._try_shell_once
    calls = []

    def attempt(shape, remove, wall, tol, mode, **kwargs):
        calls.append(tol)
        healed = not shape.IsSame(occt._shapes[box.shape_id])
        if (
            stage == "pre_heal_and_retry" and healed
        ) or mode == features.GeomAbs_Intersection:
            return native(shape, remove, wall, tol, mode, **kwargs)
        raise RuntimeError("forced offset failure")

    monkeypatch.setattr(features, "_try_shell_once", attempt)
    solid = box.shell(box.faces().top(), 1)
    assert calls[:5] == [1e-5, 1e-6, 1e-7, 1e-4, 1e-3]
    assert solid.mass_properties().volume == pytest.approx(424)
    assert solid.classify_points([(5, 5, 9.5), (5, 5, 0.5), (0.5, 5, 5)]) == [
        "out",
        "in",
        "in",
    ]
    history = occt.last_face_history()
    assert history and all(set(ids) <= original for ids in history.values())
    (event,) = occt.fallbacks()
    assert event.strategy == stage and event.geometry_changed == (
        stage == "join_mode_fallback"
    )
    assert event.applied_params["thickness"] == 1


def test_missing_history_planar_overlap(ctx, occt):
    from cad.kernel import _occt_bop as bop

    def top(p):
        return occt._faces[p.faces().top().single().id]

    a = Part.box(10, 10, 10)
    left, right = top(a), top(a.translate(10, 0, 0))
    full = top(Part.box(20, 10, 10))
    inputs = [(1, left), (2, right), (3, top(a.translate(0, 0, 5e-6)))]
    assert bop._match_face_geometrically(left, inputs, 1e-4) == (1,)
    assert bop._match_face_geometrically(full, inputs, 1e-4) == (1, 2)
    assert bop._match_face_geometrically(left, inputs + [(4, left)], 1e-4) == ()
    assert bop._match_face_geometrically(left, inputs[1:], 1e-4) == ()


def test_selection_coverage(ctx, occt):
    from cad.kernel import _occt_features as features

    a = Part.box(10, 10, 10)
    b = a.translate(10, 0, 0)
    base = occt._shapes[a.shape_id]
    assert not features._match_edges_on_shape(
        base, [occt._edges[p.edges().first().id] for p in (a, b)]
    )
    stock = a.union(b, simplify=False)
    selected = (
        stock.edges().top().filter(lambda e: e.centroid[0] < 10 and e.centroid[1] == 0)
    )
    edge = occt._edges[selected.single().id]
    _, mapped, *_ = features._unify_and_remap_edges(
        occt, occt._shapes[stock.shape_id], [edge]
    )
    assert not mapped or sum(
        features._props(e, "edge").Mass() for e in mapped
    ) == pytest.approx(10)


@pytest.mark.parametrize("paired", [True, False])
def test_chamfer_history_through_recovery(ctx, occt, paired):
    if paired:
        p = Part.box(20, 10, 10).cut(Part.box(18, 8, 12).translate(1, 1, -1))
    else:
        p = Part.box(20, 10, 4)
    original = set(p.faces().ids())
    result = p.chamfer(p.edges().top(), 0.499999 if paired else 3.9999)
    history = occt.last_face_history()
    assert history and set(history) == set(result.faces().ids())
    assert all(ids and set(ids) <= original for ids in history.values())
    (event,) = occt.fallbacks()
    assert event.strategy == ("sequential_contours" if paired else "limit_tolerance")


def test_error_report_keeps_committed_recovery(tmp_path):
    path = tmp_path / "failed.py"
    path.write_text("""from cad.dsl import Part

def build():
    p=Part.box(10,10,10)
    p.fillet(p.edges(),6,allow_radius_fallback=True)
    return p.intersect(p.translate(20,0,0))
""")
    report = build_model(path, BuildOptions(render_views=False, use_cache=False))
    assert not report.ok and len(report.fallbacks) == 1
    for args in [[], ["--json"]]:
        proc = subprocess.run(
            _cad_command("build", str(path), "--no-render", "--no-cache", *args),
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert proc.returncode != 0
        if args:
            assert json.loads(proc.stdout)["fallbacks"] == [
                report.fallbacks[0].model_dump()
            ]
        else:
            assert "Fallbacks (1):" in proc.stdout and "GEOMETRY CHANGED" in proc.stdout


def test_tangent_through_bore_single_shell(ctx, occt):
    tool = Part.cylinder(2, 12).translate(2, 5, -1)
    with pytest.raises(KernelError) as err:
        Part.box(10, 10, 10).cut(tool)
    evidence = err.value.details["contact_evidence"]
    assert evidence["solid_count"] == 1 and evidence["max_edge_face_uses"] == 4
    assert not occt.fallbacks()


def test_asymmetric_reduction_keeps_reference_side(ctx, occt):
    box = Part.box(20, 10, 4)
    result = box.chamfer(
        box.edges().top(),
        4,
        8,
        ref_face=box.faces().top().single(),
        allow_fallback=False,
        allow_radius_fallback=True,
    )
    (event,) = occt.fallbacks()
    d1 = event.applied_params["d1"]
    d2 = event.applied_params["d2"]
    assert event.geometry_changed and d2 == 2 * d1
    assert event.original_params == {"d1": 4, "d2": 8}
    # At a quarter of d2 down from the top, the bevel crosses 3/4 of d1.
    assert result.classify_points([(10, d1 * y, 4 - d2 / 4) for y in (0.7, 0.8)]) == [
        "out",
        "in",
    ]


def test_forced_offset_join_and_history(ctx, occt, monkeypatch):
    from cad.kernel import _occt_features as features

    box = Part.box(10, 10, 10)
    original = set(box.faces().ids())
    native = features._try_offset_3d_once

    def attempt(shape, value, tol, mode, **kwargs):
        if mode == features.GeomAbs_Arc:
            raise RuntimeError("first join failed")
        return native(shape, value, tol, mode, **kwargs)

    monkeypatch.setattr(features, "_try_offset_3d_once", attempt)
    with pytest.raises(KernelError, match="first join failed"):
        box.offset_3d(1, allow_fallback=False)
    result = box.offset_3d(1)
    assert result.mass_properties().volume == pytest.approx(12**3)
    assert result.classify_points([(-0.9, -0.9, -0.9), (-1.1, 5, 5)]) == ["in", "out"]
    history = occt.last_face_history()
    assert history and all(set(ids) <= original for ids in history.values())
    (event,) = occt.fallbacks()
    assert event.strategy == "join_mode_fallback" and event.geometry_changed
    assert event.original_params["join"] == "arc"
    assert event.applied_params["join"] == "intersection"
