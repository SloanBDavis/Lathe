"""Tests for the autonomous CAD edit-verify-fix loop and LLM/VLM clients."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx
import pytest
from PIL import Image

from cad.agent.llm import (
    HeuristicVisualCritic,
    LLMClient,
    LLMMessage,
    LLMResponse,
    OpenAICompatibleClient,
    ScriptedLLMClient,
    VisualCritic,
    VisualCritique,
    apply_unified_diff,
    extract_code_update,
)
from cad.agent.loop import (
    AgentLoop,
    AgentLoopConfig,
    GitGuard,
    _invoke_suggested_custom_view,
)
from cad.agent.tools import CadToolset, SelectionStore
from cad.runtime.models import BuildReport, BuildStageError, SelectionContext

# --- Model fixtures used across tests ---

# Iteration 1: fails Stage 0 via bad selector (.single() on 12 edges raises ValueError)
BROKEN_STAGE0_MODEL = """\
from cad.dsl import Param, Params, Part

class PARAMS(Params):
    width = Param(20.0, min=10.0, max=40.0)

def build(p: PARAMS):
    box = Part.box(p.width, 20.0, 10.0)
    # Deliberately invalid selector: 12 edges != 1
    bad_edge = box.edges().single()
    return box.fillet([bad_edge], 1.0)
"""

# Iteration 2: valid geometry, but volume is 20*20*10 = 4000 mm^3 vs expected 8000 mm^3
WRONG_VOLUME_STAGE2_MODEL = """\
from cad.dsl import Param, Params, Part, expect_volume

class PARAMS(Params):
    width = Param(20.0, min=10.0, max=40.0)

def build(p: PARAMS):
    box = Part.box(p.width, 20.0, 10.0)
    expect_volume(box, p.width * 20.0 * 20.0, tol_pct=1.0, name="target_volume")
    return box
"""

# Iteration 3: valid geometry passing Stages 0-2 (including sweep) and real Stage 3 render
VALID_CONVERGED_MODEL = """\
from cad.dsl import Param, Params, Part, Z, expect_volume

class PARAMS(Params):
    width = Param(20.0, min=10.0, max=40.0)

def build(p: PARAMS):
    box = Part.box(p.width, 20.0, 20.0)
    expect_volume(box, p.width * 20.0 * 20.0, tol_pct=1.0, name="target_volume")
    return box
"""

# Valid box without fillet (for visual critic rejection test)
SIMPLE_BOX_MODEL = """\
from cad.dsl import Param, Params, Part

class PARAMS(Params):
    width = Param(30.0, min=20.0, max=50.0)

def build(p: PARAMS):
    return Part.box(p.width, 20.0, 12.0)
"""

# Valid filleted box (fix after visual critic rejection)
FILLETED_BOX_MODEL = """\
from cad.dsl import Param, Params, Part, Z

class PARAMS(Params):
    width = Param(30.0, min=20.0, max=50.0)

def build(p: PARAMS):
    box = Part.box(p.width, 20.0, 12.0)
    return box.fillet(box.edges().parallel_to(Z), 2.0)
"""


def test_multi_iteration_self_healing_convergence(tmp_path: Path):
    """AC1: Stage 0 error -> Stage 2 assertion delta -> Stage 3 real visual approval."""
    model_path = tmp_path / "model.py"
    toolset = CadToolset(tmp_path)
    llm = ScriptedLLMClient(
        revisions=[
            BROKEN_STAGE0_MODEL,
            WRONG_VOLUME_STAGE2_MODEL,
            VALID_CONVERGED_MODEL,
        ],
        # None => uses real HeuristicVisualCritic on the rendered contact_sheet.png
        visual_critiques=None,
    )
    assert isinstance(llm, LLMClient)
    assert isinstance(HeuristicVisualCritic(), VisualCritic)

    loop = AgentLoop(
        toolset=toolset,
        llm=llm,
        config=AgentLoopConfig(
            max_iterations=5,
            run_sweep=True,
            enable_visual_critic=True,
            git_guard=True,
            kernel="occt",
        ),
    )

    result = loop.run(
        model_path=model_path,
        brief="Create a parametric rectangular block of width x 20 x 20 mm.",
    )

    assert result.ok is True
    assert result.rolled_back is False
    assert len(result.iterations) == 3
    assert result.total_tokens > 0
    assert result.elapsed_ms > 0
    assert result.final_report is not None
    assert result.final_report.ok is True
    assert Path(result.final_report.artifacts["contact_sheet"]).is_file()

    # Iteration 1: failed Stage 0, visual critic NOT called
    it1, it2, it3 = result.iterations
    assert it1.iteration == 1
    assert it1.ok is False
    assert it1.stage_reached == 0
    assert it1.visual_critique is None
    assert any("Expected one entity" in e for e in it1.errors)

    # Check Stage 0 diagnostic was fed back into iteration 2 prompt
    iter2_messages = llm.edit_calls[1]["messages"]
    assert "Expected one entity" in iter2_messages[-1]["content"]

    # Iteration 2: passed Stages 0-1, failed Stage 2 expect_volume, visual critic NOT called
    assert it2.iteration == 2
    assert it2.ok is False
    assert it2.stage_reached == 2
    assert it2.visual_critique is None
    assert any("target_volume" in e for e in it2.errors)

    # Check exact numeric delta (-4000 / -50.00%) was fed back into iteration 3 prompt
    iter3_feedback = llm.edit_calls[2]["messages"][-1]["content"]
    assert "target_volume" in iter3_feedback
    assert "4000" in iter3_feedback
    assert "8000" in iter3_feedback
    assert "-4000" in iter3_feedback

    # Visual critic was invoked ONLY ONCE (on iteration 3 after Stages 0-2 passed)
    assert len(llm.critique_calls) == 1
    assert llm.critique_calls[0]["image_path"].name == "contact_sheet.png"
    assert llm.critique_calls[0]["image_path"].is_file()

    # Iteration 3: approved by HeuristicVisualCritic on real PNG contact sheet
    assert it3.iteration == 3
    assert it3.ok is True
    assert it3.stage_reached == 3
    assert it3.visual_critique is not None
    assert it3.visual_critique.passed is True


def test_visual_critic_rejection_and_custom_view_triggers_fix(tmp_path: Path):
    """AC2: Visual critic rejection on iter 1 (+ suggested_custom_view) triggers iter 2 fix."""
    model_path = tmp_path / "model.py"
    toolset = CadToolset(tmp_path)
    custom_view_rel = ".cad-cache/critic_closeup.png"

    llm = ScriptedLLMClient(
        revisions=[SIMPLE_BOX_MODEL, FILLETED_BOX_MODEL],
        visual_critiques=[
            VisualCritique(
                passed=False,
                summary="Vertical corners are sharp; design brief requires 2 mm corner fillets.",
                defects=["Missing 2 mm fillets on vertical Z-parallel edges"],
                suggested_custom_view={
                    "camera": {"preset": "iso", "zoom": 1.4},
                    "output_path": custom_view_rel,
                },
            ),
            VisualCritique(
                passed=True,
                summary="2 mm vertical fillets clearly visible in all views.",
                defects=[],
                suggested_custom_view=None,
            ),
        ],
    )

    loop = AgentLoop(
        toolset=toolset,
        llm=llm,
        config=AgentLoopConfig(
            max_iterations=4,
            run_sweep=False,
            enable_visual_critic=True,
            git_guard=True,
        ),
    )

    result = loop.run(
        model_path=model_path,
        brief="Create a 30x20x12 mm block with 2 mm fillets on vertical edges.",
    )

    assert result.ok is True
    assert len(result.iterations) == 2
    assert len(llm.critique_calls) == 2

    # Iteration 1 passed Stages 0-2 but was rejected at Stage 3
    assert result.iterations[0].ok is False
    assert result.iterations[0].stage_reached == 3
    assert result.iterations[0].visual_critique is not None
    assert result.iterations[0].visual_critique.passed is False

    # Suggested custom view was rendered onto disk as a valid PNG
    custom_png = tmp_path / custom_view_rel
    assert custom_png.is_file()
    with Image.open(custom_png) as img:
        assert img.format == "PNG"
        assert img.width > 0 and img.height > 0

    # Visual defects and rendered custom view path were fed to iteration 2 prompt
    iter2_feedback = llm.edit_calls[1]["messages"][-1]["content"]
    assert "Missing 2 mm fillets on vertical Z-parallel edges" in iter2_feedback
    assert "critic_closeup.png" in iter2_feedback

    # Iteration 2 passed Stage 3
    assert result.iterations[1].ok is True
    assert result.iterations[1].stage_reached == 3
    assert "fillet" in model_path.read_text(encoding="utf-8")


def test_git_guard_rollback_on_budget_exhaustion(tmp_path: Path):
    """AC3: Exhausting max_iterations restores original model.py via GitGuard."""
    # Initialize a real git repository to verify GitGuard repo detection too
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    model_path = tmp_path / "model.py"
    original_code = SIMPLE_BOX_MODEL
    model_path.write_text(original_code, encoding="utf-8")

    guard = GitGuard(tmp_path)
    assert guard.is_git_repo is True
    stats = guard.diff_stats("a = 1\nb = 2\n", "a = 1\nb = 3\nc = 4\n")
    assert stats == {"added": 2, "removed": 1}

    toolset = CadToolset(tmp_path)
    llm = ScriptedLLMClient(revisions=[BROKEN_STAGE0_MODEL])
    loop = AgentLoop(
        toolset=toolset,
        llm=llm,
        config=AgentLoopConfig(
            max_iterations=2,
            run_sweep=False,
            enable_visual_critic=True,
            git_guard=True,
        ),
    )

    result = loop.run(model_path=model_path, brief="Impossible broken edit")

    assert result.ok is False
    assert result.rolled_back is True
    assert len(result.iterations) == 2
    assert len(llm.critique_calls) == 0
    # Original model.py must be intact after rollback
    assert model_path.read_text(encoding="utf-8") == original_code


def test_selection_context_provenance_injected_into_prompt(tmp_path: Path):
    """AC4: SelectionContext provenance is injected from arg and from SelectionStore."""
    model_path = tmp_path / "model.py"
    model_path.write_text(SIMPLE_BOX_MODEL, encoding="utf-8")
    toolset = CadToolset(tmp_path)

    selection = SelectionContext(
        body="bracket",
        kind="face",
        entity_id=7,
        face_signature="plane:0,0,12:0,0,1:600",
        geom_type="plane",
        radius=None,
        area_or_length=600.0,
        centroid=(15.0, 10.0, 12.0),
        normal_or_axis=(0.0, 0.0, 1.0),
        hit_point=(14.5, 9.5, 12.0),
        provenance="model.py:7 (top_flange)",
    )

    # 1. Explicit SelectionContext passed to run()
    llm_explicit = ScriptedLLMClient(revisions=[SIMPLE_BOX_MODEL])
    loop_explicit = AgentLoop(
        toolset=toolset,
        llm=llm_explicit,
        config=AgentLoopConfig(
            max_iterations=2,
            run_sweep=False,
            enable_visual_critic=False,
        ),
    )
    res_explicit = loop_explicit.run(
        model_path=model_path,
        brief="Thicken the selected flange face by 4 mm.",
        selection=selection,
    )
    assert res_explicit.ok is True
    prompt_explicit = llm_explicit.edit_calls[0]["messages"][0]["content"]
    assert "model.py:7 (top_flange)" in prompt_explicit
    assert "plane:0,0,12:0,0,1:600" in prompt_explicit
    assert "bracket" in prompt_explicit

    # 2. Implicit SelectionContext fetched via toolset.get_human_selection()
    SelectionStore(tmp_path).set_selection(selection)
    llm_stored = ScriptedLLMClient(revisions=[SIMPLE_BOX_MODEL])
    loop_stored = AgentLoop(
        toolset=toolset,
        llm=llm_stored,
        config=AgentLoopConfig(
            max_iterations=2,
            run_sweep=False,
            enable_visual_critic=False,
        ),
    )
    edit_dict = loop_stored.run_edit(
        model_path=model_path,
        prompt="Add counterbore on the clicked face.",
        selection=None,
        kernel="occt",
    )
    assert edit_dict["ok"] is True
    assert edit_dict["report"] is not None
    prompt_stored = llm_stored.edit_calls[0]["messages"][0]["content"]
    assert "model.py:7 (top_flange)" in prompt_stored
    assert "entity_id: 7" in prompt_stored


def test_unified_diff_extraction_and_loop_application(tmp_path: Path):
    """Unified diff patches emitted by an LLM are extracted and applied cleanly."""
    model_path = tmp_path / "model.py"
    model_path.write_text(SIMPLE_BOX_MODEL, encoding="utf-8")

    diff_response = """\
Here is a minimal patch changing default width from 30.0 to 40.0:

```diff
--- a/model.py
+++ b/model.py
@@ -1,6 +1,6 @@
 from cad.dsl import Param, Params, Part
 
 class PARAMS(Params):
-    width = Param(30.0, min=20.0, max=50.0)
+    width = Param(40.0, min=20.0, max=50.0)
 
 def build(p: PARAMS):
```
"""
    extracted = extract_code_update(diff_response)
    assert extracted is not None
    patched = apply_unified_diff(SIMPLE_BOX_MODEL, extracted)
    assert "Param(40.0, min=20.0, max=50.0)" in patched

    toolset = CadToolset(tmp_path)
    llm = ScriptedLLMClient(revisions=[diff_response])
    loop = AgentLoop(
        toolset=toolset,
        llm=llm,
        config=AgentLoopConfig(
            max_iterations=2, run_sweep=False, enable_visual_critic=False
        ),
    )
    res = loop.run(model_path=model_path, brief="Increase default width to 40 mm.")
    assert res.ok is True
    assert res.final_report is not None
    assert abs(res.final_report.bodies[0].volume - 40.0 * 20.0 * 12.0) < 1e-3


def test_openai_compatible_client_and_heuristic_critic(tmp_path: Path):
    """OpenAICompatibleClient parses fenced Python, sends base64 PNG to VLM, and falls back."""
    captured_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        if body["model"] == "test-vlm":
            return httpx.Response(
                200,
                json={
                    "model": "test-vlm",
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "passed": True,
                                        "summary": "All views look clean.",
                                        "defects": [],
                                        "suggested_custom_view": None,
                                    }
                                )
                            }
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "test-llm",
                "usage": {"prompt_tokens": 120, "completion_tokens": 45},
                "choices": [
                    {
                        "message": {
                            "content": "Updated model:\n```python\n"
                            + SIMPLE_BOX_MODEL
                            + "```\n"
                        }
                    }
                ],
            },
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as http_client:
        client = OpenAICompatibleClient(
            api_key="sk-test",
            base_url="https://example.invalid/v1",
            model="test-llm",
            vlm_model="test-vlm",
            http_client=http_client,
        )
        msg = LLMMessage(role="user", content="Make a box")
        resp = client.generate_model_edit(
            system_prompt="You are a CAD engineer.",
            messages=[msg.to_dict()],
        )
        assert resp.code_update is not None
        assert "Part.box" in resp.code_update
        assert resp.prompt_tokens == 120
        assert resp.completion_tokens == 45
        assert resp.model == "test-llm"

        png_path = tmp_path / "sheet.png"
        Image.new("RGB", (600, 400), (246, 249, 252)).save(png_path, format="PNG")
        critique = client.critique_contact_sheet(
            brief="Box",
            image_path=png_path,
            report_summary={"ok": True, "bodies": [{"name": "box", "volume": 100.0}]},
        )
        assert critique.passed is True
        assert len(captured_requests) == 2
        user_content = captured_requests[1]["messages"][1]["content"]
        assert any(
            part.get("type") == "image_url"
            and part["image_url"]["url"].startswith("data:image/png;base64,")
            for part in user_content
        )

    # HeuristicVisualCritic rejects a blank PNG contact sheet
    blank_png = tmp_path / "blank.png"
    Image.new("RGB", (1800, 1200), (246, 249, 252)).save(blank_png, format="PNG")
    heuristic = HeuristicVisualCritic()
    blank_critique = heuristic.critique_contact_sheet(
        brief="Box",
        image_path=blank_png,
        report_summary={"ok": True, "bodies": [{"name": "box", "volume": 100.0}]},
    )
    assert blank_critique.passed is False
    assert blank_critique.defects

    # OpenAICompatibleClient without API key falls back to HeuristicVisualCritic offline
    offline_client = OpenAICompatibleClient(api_key="", base_url="https://api.openai.com/v1")
    offline_critique = offline_client.critique_contact_sheet(
        brief="Box",
        image_path=blank_png,
        report_summary={"ok": True, "bodies": [{"name": "box", "volume": 100.0}]},
    )
    assert offline_critique.passed is False


def _stub_report(*, ok: bool, stage_reached: int = 2, sheet: Path | None = None) -> dict:
    report = BuildReport(
        ok=ok,
        stage_reached=stage_reached,
        kernel="occt",
        model_path="model.py",
        content_hash="stubhash",
        build_time_ms=1.0,
        params_values={},
        params_schema={},
        bodies=[],
        interferences=[],
        assertions=[],
        artifacts={"contact_sheet": str(sheet)} if sheet is not None else {},
        errors=[]
        if ok
        else [
            BuildStageError(
                stage=stage_reached, code="BUILD_FAILED", message="broken"
            )
        ],
    )
    return report.model_dump()


def test_git_guard_preserves_crlf_and_removes_absent_model(tmp_path: Path):
    """GitGuard preserves CRLF line endings on snapshot/rollback and removes new files."""
    guard = GitGuard(tmp_path)

    crlf_model = tmp_path / "crlf_model.py"
    original_bytes = b"from cad.dsl import Part\r\n\r\ndef build(p):\r\n    return Part.box(10, 10, 10)\r\n"
    crlf_model.write_bytes(original_bytes)

    snap = guard.snapshot(crlf_model)
    assert snap == original_bytes.decode("utf-8")
    assert "\r\n" in snap

    crlf_model.write_text("def broken(\n", encoding="utf-8")
    guard.rollback(crlf_model, snap)
    assert crlf_model.read_bytes() == original_bytes

    absent_model = tmp_path / "absent_model.py"
    assert guard.snapshot(absent_model) is None
    absent_model.write_text("def broken(\n", encoding="utf-8")
    assert absent_model.is_file()
    guard.rollback(absent_model, None)
    assert not absent_model.exists()


def test_agent_loop_rolls_back_on_exceptions_and_respects_guard_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """AgentLoop rolls back on any unsuccessful exit after a write and respects git_guard=False."""
    original_crlf = b"x = 1\r\ny = 2\r\n"
    broken_edit = "def broken(\n"

    # 1. Verification raises RuntimeError on existing CRLF model -> restores exact CRLF bytes
    ws_verify = tmp_path / "verify_err"
    ws_verify.mkdir()
    model_verify = ws_verify / "model.py"
    model_verify.write_bytes(original_crlf)
    toolset_verify = CadToolset(ws_verify)

    def _boom_verify(**kwargs):
        raise RuntimeError("verification crashed")

    monkeypatch.setattr(toolset_verify, "build_and_verify", _boom_verify)
    loop_verify = AgentLoop(
        toolset=toolset_verify,
        llm=ScriptedLLMClient(revisions=[broken_edit]),
        config=AgentLoopConfig(max_iterations=2, git_guard=True, enable_visual_critic=False),
    )
    with pytest.raises(RuntimeError, match="verification crashed"):
        loop_verify.run(model_path=model_verify, brief="Edit model")
    assert model_verify.read_bytes() == original_crlf

    # 2. Verification raises RuntimeError on absent model -> removes newly created file
    ws_absent = tmp_path / "absent_err"
    ws_absent.mkdir()
    model_absent = ws_absent / "new_model.py"
    toolset_absent = CadToolset(ws_absent)
    monkeypatch.setattr(toolset_absent, "build_and_verify", _boom_verify)
    loop_absent = AgentLoop(
        toolset=toolset_absent,
        llm=ScriptedLLMClient(revisions=[broken_edit]),
        config=AgentLoopConfig(max_iterations=2, git_guard=True, enable_visual_critic=False),
    )
    with pytest.raises(RuntimeError, match="verification crashed"):
        loop_absent.run(model_path=model_absent, brief="Create model")
    assert not model_absent.exists()

    # 3. Visual critique raises RuntimeError -> rolls back existing CRLF model
    ws_critique = tmp_path / "critique_err"
    ws_critique.mkdir()
    model_critique = ws_critique / "model.py"
    model_critique.write_bytes(original_crlf)
    sheet_path = ws_critique / "sheet.png"
    sheet_path.write_bytes(b"fake")
    toolset_critique = CadToolset(ws_critique)
    monkeypatch.setattr(
        toolset_critique,
        "build_and_verify",
        lambda **kwargs: _stub_report(ok=True, stage_reached=2, sheet=sheet_path),
    )

    class _FailingCriticLLM(ScriptedLLMClient):
        def critique_contact_sheet(self, **kwargs):
            raise RuntimeError("critic failed")

    loop_critique = AgentLoop(
        toolset=toolset_critique,
        llm=_FailingCriticLLM(revisions=[broken_edit]),
        config=AgentLoopConfig(max_iterations=2, git_guard=True, enable_visual_critic=True),
    )
    with pytest.raises(RuntimeError, match="critic failed"):
        loop_critique.run(model_path=model_critique, brief="Edit model")
    assert model_critique.read_bytes() == original_crlf

    # 4. Later edit request raises RuntimeError after iteration 1 wrote -> rolls back
    ws_later = tmp_path / "later_edit_err"
    ws_later.mkdir()
    model_later = ws_later / "model.py"
    model_later.write_bytes(original_crlf)
    toolset_later = CadToolset(ws_later)
    monkeypatch.setattr(
        toolset_later,
        "build_and_verify",
        lambda **kwargs: _stub_report(ok=False, stage_reached=0),
    )

    class _FailSecondEditLLM(ScriptedLLMClient):
        def generate_model_edit(self, *, system_prompt, messages):
            if len(self.edit_calls) >= 1:
                raise RuntimeError("second edit request failed")
            return super().generate_model_edit(
                system_prompt=system_prompt, messages=messages
            )

    loop_later = AgentLoop(
        toolset=toolset_later,
        llm=_FailSecondEditLLM(revisions=[broken_edit]),
        config=AgentLoopConfig(max_iterations=3, git_guard=True, enable_visual_critic=False),
    )
    with pytest.raises(RuntimeError, match="second edit request failed"):
        loop_later.run(model_path=model_later, brief="Edit model")
    assert model_later.read_bytes() == original_crlf

    # 5. Guard opt-out (git_guard=False) keeps writes on exception and on budget exhaustion
    ws_optout = tmp_path / "optout"
    ws_optout.mkdir()
    model_optout = ws_optout / "model.py"
    model_optout.write_bytes(original_crlf)
    toolset_optout = CadToolset(ws_optout)
    monkeypatch.setattr(toolset_optout, "build_and_verify", _boom_verify)
    loop_optout = AgentLoop(
        toolset=toolset_optout,
        llm=ScriptedLLMClient(revisions=[broken_edit]),
        config=AgentLoopConfig(max_iterations=2, git_guard=False, enable_visual_critic=False),
    )
    with pytest.raises(RuntimeError, match="verification crashed"):
        loop_optout.run(model_path=model_optout, brief="Edit model")
    assert model_optout.read_text(encoding="utf-8") == broken_edit

    model_optout.write_bytes(original_crlf)
    monkeypatch.setattr(
        toolset_optout,
        "build_and_verify",
        lambda **kwargs: _stub_report(ok=False, stage_reached=0),
    )
    res_optout = loop_optout.run(model_path=model_optout, brief="Edit model")
    assert res_optout.ok is False
    assert res_optout.rolled_back is False
    assert model_optout.read_text(encoding="utf-8") == broken_edit

    # 6. Successful edit is kept when git_guard=True
    ws_ok = tmp_path / "success_keep"
    ws_ok.mkdir()
    model_ok = ws_ok / "model.py"
    model_ok.write_bytes(original_crlf)
    toolset_ok = CadToolset(ws_ok)
    monkeypatch.setattr(
        toolset_ok,
        "build_and_verify",
        lambda **kwargs: _stub_report(ok=True, stage_reached=2),
    )
    good_edit = "x = 42\n"
    loop_ok = AgentLoop(
        toolset=toolset_ok,
        llm=ScriptedLLMClient(
            revisions=[LLMResponse(content=good_edit, code_update=good_edit)]
        ),
        config=AgentLoopConfig(max_iterations=2, git_guard=True, enable_visual_critic=False),
    )
    res_ok = loop_ok.run(model_path=model_ok, brief="Set x to 42")
    assert res_ok.ok is True
    assert res_ok.rolled_back is False
    assert model_ok.read_text(encoding="utf-8") == good_edit


def test_suggested_custom_view_path_validation_with_render_spy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """_invoke_suggested_custom_view restricts outputs to safe PNGs inside .cad-cache/."""
    ws = tmp_path / "workspace"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    cache_dir = ws / ".cad-cache"
    cache_dir.mkdir()
    model_file = ws / "model.py"
    model_file.write_text("x = 1\n", encoding="utf-8")

    # Symlink escape fixtures
    (cache_dir / "dir_escape").symlink_to(outside)
    (cache_dir / "file_escape.png").symlink_to(outside / "pwn.png")
    (cache_dir / "to_model.png").symlink_to(model_file)
    (cache_dir / "ws_escape").symlink_to(ws)

    toolset = CadToolset(ws)
    render_calls: list[dict] = []

    def _render_spy(**kwargs):
        render_calls.append(kwargs)
        return {"ok": True, "image_path": str(ws / kwargs["output_path"])}

    monkeypatch.setattr(toolset, "render_custom_view", _render_spy)

    unsafe_paths: list[object] = [
        str(outside / "abs.png"),
        "/tmp/escape.png",
        "../escape.png",
        ".cad-cache/../escape.png",
        ".cad-cache/sub/../../escape.png",
        "closeup.png",
        "views/closeup.png",
        ".cad-cache-evil/closeup.png",
        ".cad-cache/not_png.txt",
        ".cad-cache/model.py",
        ".cad-cache/.png",
        ".cad-cache/dir_escape/view.png",
        ".cad-cache/file_escape.png",
        ".cad-cache/to_model.png",
        ".cad-cache/ws_escape/view.png",
        "model.py",
        "",
        123,
    ]

    for bad_path in unsafe_paths:
        with pytest.raises(ValueError):
            _invoke_suggested_custom_view(
                toolset,
                "model.py",
                {"camera": {"preset": "iso"}, "output_path": bad_path},
                iteration=1,
            )
    assert render_calls == []

    # Direct model collision when model itself sits inside .cad-cache/ with .png suffix
    with pytest.raises(ValueError):
        _invoke_suggested_custom_view(
            toolset,
            ".cad-cache/model.png",
            {"camera": {"preset": "iso"}, "output_path": ".cad-cache/model.png"},
            iteration=1,
        )
    assert render_calls == []

    # Symlinked .cad-cache directory itself is also rejected before rendering
    ws_sym = tmp_path / "ws_symlink_cache"
    ws_sym.mkdir()
    (ws_sym / ".cad-cache").symlink_to(outside)
    sym_toolset = CadToolset(ws_sym)
    monkeypatch.setattr(sym_toolset, "render_custom_view", _render_spy)
    with pytest.raises(ValueError):
        _invoke_suggested_custom_view(
            sym_toolset,
            "model.py",
            {"camera": {"preset": "iso"}, "output_path": ".cad-cache/closeup.png"},
            iteration=1,
        )
    with pytest.raises(ValueError):
        _invoke_suggested_custom_view(
            sym_toolset,
            "model.py",
            {"camera": {"preset": "iso"}},
            iteration=1,
        )
    assert render_calls == []

    # Hard-linked cache PNG sharing file identity with model.py is rejected before rendering
    original_model_bytes = model_file.read_bytes()
    dest = cache_dir / "critic_closeup.png"
    dest.hardlink_to(model_file)
    assert dest.samefile(model_file)
    with pytest.raises(ValueError):
        _invoke_suggested_custom_view(
            toolset,
            "model.py",
            {
                "camera": {"preset": "iso", "zoom": 1.5},
                "output_path": ".cad-cache/critic_closeup.png",
            },
            iteration=1,
        )
    assert render_calls == []
    assert model_file.read_bytes() == original_model_bytes

    # Unlinking the alias allows the same name for a new PNG and an independent existing PNG
    dest.unlink()

    # Safe names inside .cad-cache/ are preserved and forwarded to render_custom_view
    res_named = _invoke_suggested_custom_view(
        toolset,
        "model.py",
        {
            "camera": {"preset": "iso", "zoom": 1.5},
            "output_path": ".cad-cache/critic_closeup.png",
        },
        iteration=1,
    )
    assert res_named is not None and res_named["ok"] is True

    dest.write_bytes(b"\x89PNG\r\n\x1a\n")
    assert not dest.samefile(model_file)
    res_existing = _invoke_suggested_custom_view(
        toolset,
        "model.py",
        {
            "camera": {"preset": "iso", "zoom": 1.5},
            "output_path": ".cad-cache/critic_closeup.png",
        },
        iteration=1,
    )
    assert res_existing is not None and res_existing["ok"] is True

    res_nested = _invoke_suggested_custom_view(
        toolset,
        "model.py",
        {
            "camera": {"preset": "top"},
            "output_path": ".cad-cache/views/detail.png",
        },
        iteration=2,
    )
    assert res_nested is not None and res_nested["ok"] is True

    res_default = _invoke_suggested_custom_view(
        toolset,
        "model.py",
        {"preset": "front"},
        iteration=3,
    )
    assert res_default is not None and res_default["ok"] is True

    assert [c["output_path"] for c in render_calls] == [
        ".cad-cache/critic_closeup.png",
        ".cad-cache/critic_closeup.png",
        ".cad-cache/views/detail.png",
        ".cad-cache/custom_view_iter_3.png",
    ]
    assert model_file.read_bytes() == original_model_bytes

    # End-to-end inside AgentLoop: unsafe VLM output_path is rejected without rendering
    render_calls.clear()
    sheet_path = cache_dir / "contact_sheet.png"
    sheet_path.write_bytes(b"fake")
    monkeypatch.setattr(
        toolset,
        "build_and_verify",
        lambda **kwargs: _stub_report(ok=True, stage_reached=2, sheet=sheet_path),
    )
    llm_unsafe = ScriptedLLMClient(
        revisions=["x = 1\n", "x = 2\n"],
        visual_critiques=[
            VisualCritique(
                passed=False,
                summary="Check outside path",
                defects=["needs closeup"],
                suggested_custom_view={
                    "camera": {"preset": "iso"},
                    "output_path": "../escape.png",
                },
            ),
            VisualCritique(passed=True, summary="ok", defects=[]),
        ],
    )
    loop = AgentLoop(
        toolset=toolset,
        llm=llm_unsafe,
        config=AgentLoopConfig(max_iterations=2, enable_visual_critic=True, git_guard=True),
    )
    loop_res = loop.run(model_path=model_file, brief="Check unsafe view rejection")
    assert loop_res.ok is True
    assert render_calls == []
    assert not (outside / "escape.png").exists()


def test_openai_critic_verdict_validation_via_mock_transport(tmp_path: Path):
    """OpenAICompatibleClient accepts only JSON boolean true as approval."""
    png_path = tmp_path / "sheet.png"
    Image.new("RGB", (64, 64), (246, 249, 252)).save(png_path, format="PNG")
    report_summary = {"ok": True, "bodies": [{"name": "part", "volume": 100.0}]}

    def _run_verdict(payload: dict) -> VisualCritique:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "test-vlm",
                    "choices": [{"message": {"content": json.dumps(payload)}}],
                },
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
            client = OpenAICompatibleClient(
                api_key="sk-test",
                base_url="https://example.invalid/v1",
                vlm_model="test-vlm",
                http_client=http_client,
            )
            return client.critique_contact_sheet(
                brief="Plate with center hole",
                image_path=png_path,
                report_summary=report_summary,
            )

    # True boolean approves
    ok_res = _run_verdict({"passed": True, "summary": "Verified.", "defects": []})
    assert ok_res.passed is True
    assert ok_res.defects == []

    # False boolean rejects cleanly
    false_res = _run_verdict(
        {"passed": False, "summary": "Missing hole.", "defects": ["missing hole"]}
    )
    assert false_res.passed is False
    assert false_res.defects == ["missing hole"]

    # String "false" MUST NOT be treated as truthy approval
    str_false = _run_verdict({"passed": "false", "defects": ["missing hole"]})
    assert str_false.passed is False
    assert "missing hole" in str_false.defects
    assert any("non-boolean" in d.lower() for d in str_false.defects)
    assert "non-boolean" in str_false.summary.lower()

    # String "true" is also non-boolean and must fail with diagnostic
    str_true = _run_verdict({"passed": "true", "summary": "Looks ok", "defects": []})
    assert str_true.passed is False
    assert any("non-boolean" in d.lower() for d in str_true.defects)
    assert "non-boolean" in str_true.summary.lower()

    # Integer 1 / None are non-boolean and must fail with diagnostic
    int_res = _run_verdict({"passed": 1, "defects": []})
    assert int_res.passed is False
    assert any("non-boolean" in d.lower() for d in int_res.defects)

    null_res = _run_verdict({"passed": None, "defects": []})
    assert null_res.passed is False
    assert any("non-boolean" in d.lower() for d in null_res.defects)

    # Missing "passed" key must fail with diagnostic
    missing_res = _run_verdict({"summary": "No verdict field", "defects": []})
    assert missing_res.passed is False
    assert any("missing" in d.lower() for d in missing_res.defects)
    assert "missing" in missing_res.summary.lower()


def test_apply_unified_diff_zero_length_insertions_and_context_checks():
    """Zero-length old ranges insert at old_start (start, middle, end) while keeping context checks."""
    original = "a\nb\n"

    # Insert before line 1 (start)
    assert apply_unified_diff(original, "@@ -0,0 +1 @@\n+x\n") == "x\na\nb\n"
    # Insert after line 1 (middle)
    assert apply_unified_diff(original, "@@ -1,0 +2 @@\n+x\n") == "a\nx\nb\n"
    # Insert after line 2 (end)
    assert apply_unified_diff(original, "@@ -2,0 +3 @@\n+x\n") == "a\nb\nx\n"
    # Multi-line insertion in middle
    assert apply_unified_diff(original, "@@ -1,0 +2,2 @@\n+x\n+y\n") == "a\nx\ny\nb\n"
    # Multiple zero-length insertion hunks in one patch
    multi_patch = "@@ -0,0 +1 @@\n+start\n@@ -1,0 +3 @@\n+mid\n@@ -2,0 +5 @@\n+end\n"
    assert apply_unified_diff(original, multi_patch) == "start\na\nmid\nb\nend\n"
    # Insertion into an empty string
    assert apply_unified_diff("", "@@ -0,0 +1 @@\n+x\n") == "x\n"

    # Out-of-range zero-length insertion is rejected
    with pytest.raises(ValueError, match="out of range"):
        apply_unified_diff(original, "@@ -3,0 +4 @@\n+x\n")

    # Existing context and removal checks still apply
    assert (
        apply_unified_diff(original, "@@ -1,2 +1,3 @@\n a\n+x\n b\n")
        == "a\nx\nb\n"
    )
    with pytest.raises(ValueError, match="context mismatch"):
        apply_unified_diff(original, "@@ -1,2 +1,3 @@\n wrong\n+x\n b\n")
    with pytest.raises(ValueError, match="removal mismatch"):
        apply_unified_diff(original, "@@ -1,2 +1,2 @@\n-wrong\n+x\n b\n")
