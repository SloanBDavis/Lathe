"""Tests for the autonomous CAD edit-verify-fix loop and LLM/VLM clients."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx
from PIL import Image

from cad.agent.llm import (
    HeuristicVisualCritic,
    LLMClient,
    LLMMessage,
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
)
from cad.agent.tools import CadToolset, SelectionStore
from cad.runtime.models import SelectionContext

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
