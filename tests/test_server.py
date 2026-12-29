"""Tests for the local FastAPI + WebSocket CAD viewer server."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from cad.agent.llm import OpenAICompatibleClient
from cad.agent.loop import AgentLoop
from cad.agent.tools import CadToolset
from cad.runtime.models import BuildReport, PickMap, SelectionContext
from cad.server import commit_params_to_source, create_app

BOX_MODEL = """\
# Parametric test block — keep comments intact
from cad.dsl import Param, Params, Part


class PARAMS(Params):
    width = Param(10.0, min=5.0, max=40.0, unit="mm")  # X dimension (mm³ check)
    depth = Param(default=20.0, min=5.0, max=40.0, unit="mm")
    height = Param(5, min=2, max=20, unit="mm")


def build(p):
    return Part.box(p.width, p.depth, p.height)
"""


@pytest.fixture
def model_file(tmp_path: Path) -> Path:
    path = tmp_path / "model.py"
    path.write_text(BOX_MODEL, encoding="utf-8")
    return path


def test_commit_params_to_source_preserves_comments_and_formatting() -> None:
    source = """\
# Header comment (Ø10 mm³)
from cad.dsl import Param, Params


class PARAMS(Params):
    width = Param(10.0, min=5.0, max=40.0)  # inline comment
    depth: float = Param(
        default=20.0,
        min=5.0,
        max=40.0,
    )
    count = Param(4, min=1, max=10)
    offset = Param(-5.0, min=-20.0, max=20.0)
    enabled = Param(True)
    label = Param("old")


def helper():
    width = 999  # unrelated local variable
    return width
"""
    updated = commit_params_to_source(
        source,
        {
            "width": 25,
            "depth": 32.5,
            "count": 8.0,
            "offset": 3.5,
            "enabled": False,
            "label": "new",
        },
    )
    assert "# Header comment (Ø10 mm³)" in updated
    assert "width = Param(25.0, min=5.0, max=40.0)  # inline comment" in updated
    assert "default=32.5," in updated
    assert "count = Param(8, min=1, max=10)" in updated
    assert "offset = Param(3.5, min=-20.0, max=20.0)" in updated
    assert "enabled = Param(False)" in updated
    assert "label = Param('new')" in updated
    assert "width = 999  # unrelated local variable" in updated


def test_state_and_artifact_endpoints(model_file: Path) -> None:
    app = create_app(model_file, kernel="occt", enable_watcher=False)
    with TestClient(app) as client:
        state_resp = client.get("/api/state")
        assert state_resp.status_code == 200
        state = state_resp.json()
        assert state["model_path"] == str(model_file.resolve())
        assert state["dirty_params"] is False
        assert state["selection"] is None

        report = BuildReport.model_validate(state["report"])
        assert report.ok
        assert report.kernel == "occt"
        assert len(report.bodies) == 1
        assert report.bodies[0].volume == pytest.approx(1000.0, rel=1e-4)

        glb_resp = client.get(f"/api/model.glb?hash={report.content_hash}")
        assert glb_resp.status_code == 200
        assert glb_resp.headers["content-type"].startswith("model/gltf-binary")
        assert glb_resp.content.startswith(b"glTF")
        assert len(glb_resp.content) > 100

        glb_latest = client.get("/api/model.glb")
        assert glb_latest.status_code == 200
        assert glb_latest.content == glb_resp.content

        pick_resp = client.get(f"/api/pick-map?hash={report.content_hash}")
        assert pick_resp.status_code == 200
        pick_map = PickMap.model_validate(pick_resp.json())
        assert pick_map.content_hash == report.content_hash
        assert len(pick_map.bodies) == 1
        assert len(pick_map.bodies[0].faces) == 6

        sheet_resp = client.get("/api/contact-sheet")
        assert sheet_resp.status_code == 200
        assert sheet_resp.headers["content-type"].startswith("image/png")
        assert sheet_resp.content.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(sheet_resp.content) > 1000

        assert client.get("/api/model.glb?hash=nonexistent").status_code == 404
        assert client.get("/api/pick-map?hash=..").status_code == 404


def test_selection_persists_to_toolset_and_broadcasts_ws(model_file: Path) -> None:
    app = create_app(model_file, kernel="occt", enable_watcher=False)
    toolset = CadToolset(
        workspace=model_file.parent,
        default_model=model_file.name,
        default_kernel="occt",
    )

    with TestClient(app) as client:
        pick_map = PickMap.model_validate(client.get("/api/pick-map").json())
        body = pick_map.bodies[0]
        face = body.faces[0]
        assert face.provenance and "model.py:" in face.provenance

        selection = SelectionContext(
            body=body.name,
            kind="face",
            entity_id=face.id,
            face_signature=face.signature,
            geom_type=face.geom_type,
            radius=face.radius,
            area_or_length=face.area_or_length,
            centroid=face.centroid,
            normal_or_axis=face.normal_or_axis,
            hit_point=face.centroid,
            provenance=face.provenance,
            timestamp="2026-12-29T00:00:00Z",
        )

        with client.websocket_connect("/ws") as ws:
            initial = ws.receive_json()
            assert initial["type"] == "build_complete"
            assert initial["report"]["ok"] is True

            post_resp = client.post("/api/selection", json=selection.model_dump())
            assert post_resp.status_code == 200
            payload = post_resp.json()
            assert payload["ok"] is True
            assert SelectionContext.model_validate(payload["selection"]) == selection

            ws_event = ws.receive_json()
            assert ws_event["type"] == "selection_updated"
            assert SelectionContext.model_validate(ws_event["selection"]) == selection

        human_sel = toolset.get_human_selection()
        assert human_sel["has_selection"] is True
        assert SelectionContext.model_validate(human_sel["selection"]) == selection


def test_params_override_revert_and_commit(model_file: Path) -> None:
    app = create_app(model_file, kernel="occt", enable_watcher=False)
    with TestClient(app) as client:
        initial_report = client.get("/api/state").json()["report"]
        initial_volume = initial_report["bodies"][0]["volume"]
        assert initial_volume == pytest.approx(1000.0, rel=1e-4)

        with client.websocket_connect("/ws") as ws:
            assert ws.receive_json()["type"] == "build_complete"

            # Override width from 10.0 -> 20.0 (doubles volume to 2000.0)
            override_resp = client.post("/api/params", json={"params": {"width": 20.0}})
            assert override_resp.status_code == 200
            override_report = override_resp.json()
            assert override_report["ok"] is True
            assert override_report["bodies"][0]["volume"] == pytest.approx(
                2000.0, rel=1e-4
            )
            assert client.get("/api/state").json()["dirty_params"] is True

            assert ws.receive_json()["type"] == "build_started"
            ws_done = ws.receive_json()
            assert ws_done["type"] == "build_complete"
            assert ws_done["report"]["bodies"][0]["volume"] == pytest.approx(
                2000.0, rel=1e-4
            )

            # Revert restores original volume and clears dirty flag
            revert_resp = client.post("/api/params/revert", json={})
            assert revert_resp.status_code == 200
            revert_payload = revert_resp.json()
            assert revert_payload["ok"] is True
            assert revert_payload["report"]["params_values"] == initial_report["params_values"]
            assert revert_payload["report"]["bodies"][0]["volume"] == pytest.approx(
                initial_volume, rel=1e-4
            )
            assert client.get("/api/state").json()["dirty_params"] is False

            assert ws.receive_json()["type"] == "build_started"
            assert ws.receive_json()["type"] == "build_complete"

            # Override width -> 25.0 and commit to model.py
            assert (
                client.post(
                    "/api/params", json={"params": {"width": 25.0, "height": 10}}
                ).status_code
                == 200
            )
            assert ws.receive_json()["type"] == "build_started"
            assert ws.receive_json()["type"] == "build_complete"

            commit_resp = client.post("/api/params/commit", json={})
            assert commit_resp.status_code == 200
            commit_payload = commit_resp.json()
            assert commit_payload["ok"] is True
            assert commit_payload["report"]["bodies"][0]["volume"] == pytest.approx(
                5000.0, rel=1e-4
            )
            assert client.get("/api/state").json()["dirty_params"] is False

            assert ws.receive_json()["type"] == "build_started"
            assert ws.receive_json()["type"] == "build_complete"

    # Verify model.py on disk was cleanly updated and subsequent builds preserve it
    disk_source = model_file.read_text(encoding="utf-8")
    assert "# Parametric test block — keep comments intact" in disk_source
    assert "width = Param(25.0," in disk_source
    assert "height = Param(10," in disk_source

    fresh_tools = CadToolset(
        workspace=model_file.parent,
        default_model=model_file.name,
        default_kernel="occt",
    )
    fresh_report = BuildReport.model_validate(fresh_tools.build_and_verify())
    assert fresh_report.ok
    assert fresh_report.bodies[0].volume == pytest.approx(5000.0, rel=1e-4)


def test_prompt_runner_updates_model_and_rebuilds(model_file: Path) -> None:
    recorded: list[dict[str, Any]] = []

    class FakePromptRunner:
        def run_edit(
            self,
            model_path: Path,
            prompt: str,
            selection: SelectionContext | None = None,
            kernel: str = "occt",
        ) -> dict[str, Any]:
            recorded.append(
                {
                    "model_path": model_path,
                    "prompt": prompt,
                    "selection": selection,
                    "kernel": kernel,
                }
            )
            source = model_path.read_text(encoding="utf-8")
            updated = commit_params_to_source(source, {"width": 30.0})
            model_path.write_text(updated, encoding="utf-8")
            return {"ok": True, "summary": "Increased width to 30 mm"}

    app = create_app(
        model_file,
        kernel="occt",
        prompt_runner=FakePromptRunner(),
        enable_watcher=False,
    )
    with TestClient(app) as client:
        selection = SelectionContext(
            body="part",
            kind="face",
            entity_id=1,
            face_signature="sig-1",
            geom_type="plane",
            provenance="model.py:12",
        )
        with client.websocket_connect("/ws") as ws:
            assert ws.receive_json()["type"] == "build_complete"

            resp = client.post(
                "/api/prompt",
                json={
                    "prompt": "Widen the block to 30 mm",
                    "selection": selection.model_dump(),
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["ok"] is True
            assert data["summary"] == "Increased width to 30 mm"
            assert data["report"]["ok"] is True
            assert data["report"]["bodies"][0]["volume"] == pytest.approx(
                3000.0, rel=1e-4
            )

            events = [ws.receive_json() for _ in range(5)]
            event_types = [e["type"] for e in events]
            assert "agent_progress" in event_types
            assert "build_complete" in event_types

    assert len(recorded) == 1
    assert recorded[0]["model_path"] == model_file.resolve()
    assert recorded[0]["prompt"] == "Widen the block to 30 mm"
    assert recorded[0]["selection"] == selection
    assert recorded[0]["kernel"] == "occt"
    assert "width = Param(30.0," in model_file.read_text(encoding="utf-8")


def test_export_step_writes_and_verifies_real_step_file(model_file: Path) -> None:
    app = create_app(model_file, kernel="occt", enable_watcher=False)
    with TestClient(app) as client:
        resp = client.post("/api/export-step", json={"output_path": "exported.step"})
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["ok"] is True
        assert payload["roundtrip_valid"] is True
        exported = Path(payload["path"])
        assert exported == (model_file.parent / "exported.step").resolve()
        assert exported.is_file()
        assert exported.read_bytes().startswith(b"ISO-10303-21")

        default_resp = client.post("/api/export-step", json={})
        assert default_resp.status_code == 200
        default_payload = default_resp.json()
        assert default_payload["ok"] is True
        assert default_payload["roundtrip_valid"] is True
        assert Path(default_payload["path"]).name == "model.step"


def test_static_dir_mount_and_watcher_rebuild(
    model_file: Path, tmp_path: Path
) -> None:
    static_dir = tmp_path / "dist"
    static_dir.mkdir()
    (static_dir / "index.html").write_text("<html><body>Astra</body></html>")

    app = create_app(
        model_file,
        kernel="occt",
        static_dir=static_dir,
        enable_watcher=True,
    )
    with TestClient(app) as client:
        index_resp = client.get("/")
        assert index_resp.status_code == 200
        assert "Astra" in index_resp.text

        with client.websocket_connect("/ws") as ws:
            initial = ws.receive_json()
            assert initial["type"] == "build_complete"
            assert initial["report"]["bodies"][0]["volume"] == pytest.approx(
                1000.0, rel=1e-4
            )

            # Edit model.py on disk and verify watcher triggers live rebuild over WS
            updated = commit_params_to_source(
                model_file.read_text(encoding="utf-8"), {"width": 15.0}
            )
            model_file.write_text(updated, encoding="utf-8")

            first = ws.receive_json()
            second = ws.receive_json()
            assert first["type"] == "build_started"
            assert second["type"] == "build_complete"
            assert second["report"]["ok"] is True
            assert second["report"]["bodies"][0]["volume"] == pytest.approx(
                1500.0, rel=1e-4
            )


def test_prompt_endpoint_unconfigured_without_llm_env(
    model_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in ("OPENAI_API_KEY", "CAD_LLM_API_KEY", "CAD_LLM_BASE_URL"):
        monkeypatch.delenv(var, raising=False)

    app = create_app(model_file, kernel="occt", enable_watcher=False)
    with TestClient(app) as client:
        resp = client.post("/api/prompt", json={"prompt": "Widen the block"})
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["ok"] is False
        assert payload["summary"] == "No prompt runner is configured"
        assert payload["report"]["ok"] is True
        assert payload["report"]["bodies"][0]["volume"] == pytest.approx(
            1000.0, rel=1e-4
        )
        assert app.state.server.prompt_runner is None


def test_prompt_endpoint_lazily_wires_and_reuses_default_agent_loop(
    model_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CAD_LLM_API_KEY", raising=False)
    monkeypatch.delenv("CAD_LLM_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy-test-key")

    seen_runners: list[AgentLoop] = []
    seen_calls: list[dict[str, Any]] = []
    target_widths = [20.0, 25.0]

    def fake_run_edit(
        self: AgentLoop,
        model_path: Path,
        prompt: str,
        selection: SelectionContext | None = None,
        kernel: str = "occt",
    ) -> dict[str, Any]:
        seen_runners.append(self)
        seen_calls.append(
            {
                "model_path": model_path,
                "prompt": prompt,
                "selection": selection,
                "kernel": kernel,
            }
        )
        new_width = target_widths[len(seen_calls) - 1]
        source = model_path.read_text(encoding="utf-8")
        model_path.write_text(
            commit_params_to_source(source, {"width": new_width}),
            encoding="utf-8",
        )
        return {"ok": True, "summary": f"Updated width to {new_width} mm"}

    monkeypatch.setattr(AgentLoop, "run_edit", fake_run_edit)

    app = create_app(model_file, kernel="occt", enable_watcher=False)
    assert app.state.server.prompt_runner is None

    with TestClient(app) as client:
        first_resp = client.post(
            "/api/prompt", json={"prompt": "Set width to 20 mm"}
        )
        assert first_resp.status_code == 200
        first_data = first_resp.json()
        assert first_data["ok"] is True
        assert first_data["summary"] == "Updated width to 20.0 mm"
        assert first_data["report"]["ok"] is True
        assert first_data["report"]["bodies"][0]["volume"] == pytest.approx(
            2000.0, rel=1e-4
        )

        runner = app.state.server.prompt_runner
        assert isinstance(runner, AgentLoop)
        assert runner.toolset is app.state.server.toolset
        assert isinstance(runner.llm, OpenAICompatibleClient)
        assert runner.llm.api_key == "sk-dummy-test-key"

        second_resp = client.post(
            "/api/prompt", json={"prompt": "Set width to 25 mm"}
        )
        assert second_resp.status_code == 200
        second_data = second_resp.json()
        assert second_data["ok"] is True
        assert second_data["summary"] == "Updated width to 25.0 mm"
        assert second_data["report"]["ok"] is True
        assert second_data["report"]["bodies"][0]["volume"] == pytest.approx(
            2500.0, rel=1e-4
        )

    assert len(seen_runners) == 2
    assert seen_runners[0] is seen_runners[1]
    assert seen_runners[0] is app.state.server.prompt_runner
    assert seen_calls[0]["model_path"] == model_file.resolve()
    assert seen_calls[0]["kernel"] == "occt"
    assert "width = Param(25.0," in model_file.read_text(encoding="utf-8")


def test_commit_params_targets_only_active_params_and_rejects_ambiguous(
    tmp_path: Path,
) -> None:
    multi_class_source = """\
# Keep top-level comment
from cad.dsl import Param, Params, Part

width = Param(7.0)  # unrelated module-level declaration


class Other(Params):
    width = Param(9.0)  # must stay 9.0


class PARAMS(Params):
    width = Param(10.0, min=5.0, max=40.0)  # active width
    depth = Param(20.0, min=5.0, max=40.0)
    height = Param(5.0, min=2.0, max=20.0)


def build(p):
    return Part.box(p.width, p.depth, p.height)
"""
    model_path = tmp_path / "model.py"
    model_path.write_text(multi_class_source, encoding="utf-8")

    app = create_app(model_path, kernel="occt", enable_watcher=False)
    with TestClient(app) as client:
        assert client.post("/api/params", json={"params": {"width": 15.0}}).status_code == 200
        commit_resp = client.post("/api/params/commit", json={})
        assert commit_resp.status_code == 200
        payload = commit_resp.json()
        assert payload["ok"] is True
        assert payload["report"]["bodies"][0]["volume"] == pytest.approx(
            1500.0, rel=1e-4
        )
        assert client.get("/api/state").json()["dirty_params"] is False

    disk_source = model_path.read_text(encoding="utf-8")
    assert "# Keep top-level comment" in disk_source
    assert "width = Param(7.0)  # unrelated module-level declaration" in disk_source
    assert "class Other(Params):\n    width = Param(9.0)  # must stay 9.0" in disk_source
    assert (
        "class PARAMS(Params):\n    width = Param(15.0, min=5.0, max=40.0)  # active width"
        in disk_source
    )

    # Alias PARAMS = ActiveParams should only rewrite ActiveParams
    aliased_source = """\
from cad.dsl import Param, Params


class Other(Params):
    width = Param(9.0)


class ActiveParams(Params):
    width = Param(10.0)


PARAMS = ActiveParams
"""
    aliased_updated = commit_params_to_source(aliased_source, {"width": 18.0})
    assert "class Other(Params):\n    width = Param(9.0)" in aliased_updated
    assert "class ActiveParams(Params):\n    width = Param(18.0)" in aliased_updated

    # Ambiguous or unresolved declarations must raise ValueError
    with pytest.raises(ValueError, match="Ambiguous"):
        commit_params_to_source(
            "class PARAMS(Params):\n    width = Param(10)\n    width = Param(12)\n",
            {"width": 15},
        )
    with pytest.raises(ValueError, match="Ambiguous"):
        commit_params_to_source(
            "class PARAMS(Params):\n    width = depth = Param(10)\n",
            {"width": 15},
        )
    with pytest.raises(ValueError, match="Unresolved"):
        commit_params_to_source(
            "class PARAMS(Params):\n    width = Param(10)\n",
            {"width": 15, "missing": 3},
        )
    with pytest.raises(ValueError, match="PARAMS"):
        commit_params_to_source(
            "class Other(Params):\n    width = Param(10)\n",
            {"width": 15},
        )


def test_unresolved_param_commit_returns_400_with_unchanged_source_and_dirty_state(
    tmp_path: Path,
) -> None:
    helper_param_model = """\
from cad.dsl import Param, Params, Part


def _width_param():
    return Param(10.0, min=5.0, max=40.0, unit="mm")


class PARAMS(Params):
    width = _width_param()
    depth = Param(20.0, min=5.0, max=40.0, unit="mm")
    height = Param(5.0, min=2.0, max=20.0, unit="mm")


def build(p):
    return Part.box(p.width, p.depth, p.height)
"""
    model_path = tmp_path / "model.py"
    model_path.write_text(helper_param_model, encoding="utf-8")

    app = create_app(model_path, kernel="occt", enable_watcher=False)
    with TestClient(app) as client:
        override_resp = client.post(
            "/api/params", json={"params": {"width": 20.0, "depth": 25.0}}
        )
        assert override_resp.status_code == 200
        override_report = override_resp.json()
        assert override_report["ok"] is True
        assert override_report["bodies"][0]["volume"] == pytest.approx(
            2500.0, rel=1e-4
        )
        assert client.get("/api/state").json()["dirty_params"] is True

        commit_resp = client.post("/api/params/commit", json={})
        assert commit_resp.status_code == 400
        assert model_path.read_text(encoding="utf-8") == helper_param_model
        assert client.get("/api/state").json()["dirty_params"] is True
        assert app.state.server.params_override == {"width": 20.0, "depth": 25.0}


def test_export_step_rejects_unsafe_destinations_and_roundtrips_nested_export(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()

    model_file = workspace / "model.py"
    model_file.write_text(BOX_MODEL, encoding="utf-8")

    outside_sentinel = tmp_path / "outside_sentinel.step"
    outside_sentinel.write_text("OUTSIDE_SENTINEL", encoding="utf-8")

    outside_dir_sentinel = outside / "escape.step"
    outside_dir_sentinel.write_text("OUTSIDE_DIR_SENTINEL", encoding="utf-8")

    inside_txt_sentinel = workspace / "notes.txt"
    inside_txt_sentinel.write_text("INSIDE_TXT_SENTINEL", encoding="utf-8")

    (workspace / "link_outside.step").symlink_to(outside_sentinel)
    (workspace / "link_dir").symlink_to(outside)
    (workspace / "link_model.step").symlink_to(model_file)
    (workspace / "link_txt.step").symlink_to(inside_txt_sentinel)

    app = create_app(model_file, kernel="occt", enable_watcher=False)
    with TestClient(app) as client:
        bad_destinations = [
            "model.py",
            "./model.py",
            str(model_file),
            "../outside_sentinel.step",
            str(outside_sentinel),
            "notes.txt",
            "link_outside.step",
            "link_dir/escape.step",
            "link_dir/nested/new.step",
            "link_model.step",
            "link_txt.step",
            "",
        ]
        for destination in bad_destinations:
            resp = client.post(
                "/api/export-step", json={"output_path": destination}
            )
            assert resp.status_code == 400, f"Expected 400 for {destination!r}"

        assert model_file.read_text(encoding="utf-8") == BOX_MODEL
        assert outside_sentinel.read_text(encoding="utf-8") == "OUTSIDE_SENTINEL"
        assert (
            outside_dir_sentinel.read_text(encoding="utf-8") == "OUTSIDE_DIR_SENTINEL"
        )
        assert inside_txt_sentinel.read_text(encoding="utf-8") == "INSIDE_TXT_SENTINEL"
        assert not (outside / "nested").exists()

        nested_step = client.post(
            "/api/export-step", json={"output_path": "exports/v1/nested_box.step"}
        )
        assert nested_step.status_code == 200
        nested_payload = nested_step.json()
        assert nested_payload["ok"] is True
        assert nested_payload["roundtrip_valid"] is True
        nested_path = Path(nested_payload["path"])
        assert nested_path == (workspace / "exports/v1/nested_box.step").resolve()
        assert nested_path.is_file()
        assert nested_path.read_bytes().startswith(b"ISO-10303-21")

        nested_stp = client.post(
            "/api/export-step", json={"output_path": "exports/v2/nested_box.stp"}
        )
        assert nested_stp.status_code == 200
        stp_payload = nested_stp.json()
        assert stp_payload["ok"] is True
        assert stp_payload["roundtrip_valid"] is True
        stp_path = Path(stp_payload["path"])
        assert stp_path == (workspace / "exports/v2/nested_box.stp").resolve()
        assert stp_path.is_file()
        assert stp_path.read_bytes().startswith(b"ISO-10303-21")


def test_export_step_rejects_hard_links_non_regular_and_inspection_errors(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()

    model_file = workspace / "model.py"
    model_file.write_text(BOX_MODEL, encoding="utf-8")
    model_bytes = model_file.read_bytes()

    outside_sentinel = outside / "outside_sentinel.step"
    outside_sentinel.write_bytes(b"OUTSIDE_HARDLINK_SENTINEL")
    outside_bytes = outside_sentinel.read_bytes()

    default_alias = workspace / "model.step"
    default_alias.hardlink_to(model_file)
    assert default_alias.samefile(model_file)

    explicit_alias = workspace / "explicit_model.step"
    explicit_alias.hardlink_to(model_file)
    assert explicit_alias.samefile(model_file)

    outside_alias = workspace / "outside_alias.step"
    outside_alias.hardlink_to(outside_sentinel)
    assert outside_alias.samefile(outside_sentinel)

    dir_target = workspace / "dir_target.step"
    dir_target.mkdir()

    fifo_target = workspace / "pipe_target.step"
    has_fifo = hasattr(os, "mkfifo")
    if has_fifo:
        os.mkfifo(fifo_target)

    blocker_file = workspace / "blocker.step"
    blocker_file.write_bytes(b"INDEPENDENT_STEP_PLACEHOLDER")

    app = create_app(model_file, kernel="occt", enable_watcher=False)
    with TestClient(app) as client:
        # Default model.step hard-linked to model.py must be rejected
        assert client.post("/api/export-step", json={}).status_code == 400
        # Explicit STEP output hard-linked to model.py must be rejected
        assert (
            client.post(
                "/api/export-step", json={"output_path": "explicit_model.step"}
            ).status_code
            == 400
        )
        # Explicit STEP output hard-linked to an outside sentinel must be rejected
        assert (
            client.post(
                "/api/export-step", json={"output_path": "outside_alias.step"}
            ).status_code
            == 400
        )
        # Non-regular files and file inspection errors must return HTTP 400
        assert (
            client.post(
                "/api/export-step", json={"output_path": "dir_target.step"}
            ).status_code
            == 400
        )
        if has_fifo:
            assert (
                client.post(
                    "/api/export-step", json={"output_path": "pipe_target.step"}
                ).status_code
                == 400
            )
        assert (
            client.post(
                "/api/export-step", json={"output_path": "blocker.step/nested.step"}
            ).status_code
            == 400
        )

        assert model_file.read_bytes() == model_bytes
        assert outside_sentinel.read_bytes() == outside_bytes
        assert blocker_file.read_bytes() == b"INDEPENDENT_STEP_PLACEHOLDER"

        # Existing independent regular .step file can still be overwritten
        overwrite_resp = client.post(
            "/api/export-step", json={"output_path": "blocker.step"}
        )
        assert overwrite_resp.status_code == 200
        overwrite_payload = overwrite_resp.json()
        assert overwrite_payload["ok"] is True
        assert overwrite_payload["roundtrip_valid"] is True
        assert blocker_file.read_bytes().startswith(b"ISO-10303-21")

        # Unlink the hard-linked aliases and verify independent exports round-trip
        default_alias.unlink()
        explicit_alias.unlink()
        outside_alias.unlink()

        for payload_in, expected_path in (
            ({}, default_alias),
            ({"output_path": "explicit_model.step"}, explicit_alias),
            ({"output_path": "outside_alias.step"}, outside_alias),
        ):
            resp = client.post("/api/export-step", json=payload_in)
            assert resp.status_code == 200
            data = resp.json()
            assert data["ok"] is True
            assert data["roundtrip_valid"] is True
            assert Path(data["path"]) == expected_path.resolve()
            assert expected_path.is_file()
            assert expected_path.read_bytes().startswith(b"ISO-10303-21")
            assert not expected_path.samefile(model_file)
            assert not expected_path.samefile(outside_sentinel)

        assert model_file.read_bytes() == model_bytes
        assert outside_sentinel.read_bytes() == outside_bytes


def test_commit_params_rejects_named_expr_shadowing_and_rebinding(
    tmp_path: Path,
) -> None:
    width_line = (
        '    width = Param(10.0, min=5.0, max=40.0, unit="mm")'
        "  # X dimension (mm³ check)\n"
    )
    assert width_line in BOX_MODEL
    shadowed_source = BOX_MODEL.replace(
        width_line,
        f"{width_line}    (width := Param(12.0))\n",
        1,
    )
    model_path = tmp_path / "model.py"
    model_path.write_text(shadowed_source, encoding="utf-8")

    app = create_app(model_path, kernel="occt", enable_watcher=False)
    with TestClient(app) as client:
        initial_state = client.get("/api/state").json()
        assert initial_state["report"]["ok"] is True
        assert initial_state["report"]["bodies"][0]["volume"] == pytest.approx(
            1200.0, rel=1e-4
        )

        preview_resp = client.post("/api/params", json={"params": {"width": 15.0}})
        assert preview_resp.status_code == 200
        preview_report = preview_resp.json()
        assert preview_report["ok"] is True
        assert preview_report["bodies"][0]["volume"] == pytest.approx(
            1500.0, rel=1e-4
        )
        assert client.get("/api/state").json()["dirty_params"] is True

        commit_resp = client.post("/api/params/commit", json={})
        assert commit_resp.status_code == 400
        assert model_path.read_text(encoding="utf-8") == shadowed_source
        assert app.state.server.params_override == {"width": 15.0}
        state_after = client.get("/api/state").json()
        assert state_after["dirty_params"] is True
        assert state_after["report"]["bodies"][0]["volume"] == pytest.approx(
            1500.0, rel=1e-4
        )

    # Module-level (PARAMS := Other) after a direct declaration must be rejected
    rebound_params_source = """\
from cad.dsl import Param, Params


class Other(Params):
    width = Param(12.0)


class PARAMS(Params):
    width = Param(10.0)


(PARAMS := Other)
"""
    with pytest.raises(ValueError, match="Ambiguous PARAMS"):
        commit_params_to_source(rebound_params_source, {"width": 15.0})

    # Rebinding a PARAMS alias via NamedExpr must also be rejected
    rebound_alias_source = """\
from cad.dsl import Param, Params


class Active(Params):
    width = Param(10.0)


class Other(Params):
    width = Param(12.0)


PARAMS = Active
(Active := Other)
"""
    with pytest.raises(ValueError, match="Ambiguous PARAMS"):
        commit_params_to_source(rebound_alias_source, {"width": 15.0})

    # Nested function / lambda local NamedExpr bindings stay separate from enclosing scopes
    nested_locals_source = """\
from cad.dsl import Param, Params


class PARAMS(Params):
    width = Param(10.0)
    helper_lambda = lambda: (width := 999.0)

    def helper_method(self):
        return (width := 888.0)


def module_helper():
    (PARAMS := object)
    return (width := 777.0)
"""
    updated = commit_params_to_source(nested_locals_source, {"width": 15.0})
    assert "    width = Param(15.0)\n" in updated
    assert "helper_lambda = lambda: (width := 999.0)" in updated
    assert "(PARAMS := object)" in updated


def test_commit_params_rejects_nested_global_rebinding_and_preserves_locals(
    tmp_path: Path,
) -> None:
    repro_block = """\
class Other(Params):
    width = Param(12.0)
    depth = Param(20.0)
    height = Param(5)

def activate():
    global PARAMS
    (PARAMS := Other)

activate()

"""
    assert "def build(p):" in BOX_MODEL
    rebound_source = BOX_MODEL.replace("def build(p):", f"{repro_block}def build(p):", 1)
    model_path = tmp_path / "model.py"
    model_path.write_text(rebound_source, encoding="utf-8")
    original_bytes = model_path.read_bytes()

    app = create_app(model_path, kernel="occt", enable_watcher=False)
    with TestClient(app) as client:
        initial_state = client.get("/api/state").json()
        assert initial_state["report"]["ok"] is True
        assert initial_state["report"]["bodies"][0]["volume"] == pytest.approx(
            1200.0, rel=1e-4
        )

        preview_resp = client.post("/api/params", json={"params": {"width": 15.0}})
        assert preview_resp.status_code == 200
        preview_report = preview_resp.json()
        assert preview_report["ok"] is True
        assert preview_report["bodies"][0]["volume"] == pytest.approx(
            1500.0, rel=1e-4
        )
        assert client.get("/api/state").json()["dirty_params"] is True

        commit_resp = client.post("/api/params/commit", json={})
        assert commit_resp.status_code == 400
        assert model_path.read_bytes() == original_bytes
        assert app.state.server.params_override == {"width": 15.0}
        state_after = client.get("/api/state").json()
        assert state_after["dirty_params"] is True
        assert state_after["report"]["bodies"][0]["volume"] == pytest.approx(
            1500.0, rel=1e-4
        )

    # Explicitly global alias rebound in a nested class body must be rejected
    class_global_alias_source = """\
from cad.dsl import Param, Params


class Active(Params):
    width = Param(10.0)


class Other(Params):
    width = Param(12.0)


PARAMS = Active


class RebindInClass:
    global Active
    (Active := Other)
"""
    with pytest.raises(ValueError, match="Ambiguous PARAMS"):
        commit_params_to_source(class_global_alias_source, {"width": 15.0})

    # Explicitly global PARAMS rebound in an async function body must be rejected
    async_global_params_source = """\
from cad.dsl import Param, Params


class PARAMS(Params):
    width = Param(10.0)


class Other(Params):
    width = Param(12.0)


async def activate():
    if True:
        global PARAMS
    (PARAMS := Other)
"""
    with pytest.raises(ValueError, match="Ambiguous PARAMS"):
        commit_params_to_source(async_global_params_source, {"width": 15.0})

    # Global declaration in outer scope must not flag local-only bindings in nested scopes
    local_only_source = """\
from cad.dsl import Param, Params


class Other(Params):
    width = Param(12.0)


class PARAMS(Params):
    width = Param(10.0)
    helper_lambda = lambda: (PARAMS := Other)


def outer():
    global PARAMS
    fn = lambda: (PARAMS := Other)

    def inner():
        (PARAMS := Other)
        return PARAMS

    async def async_inner():
        (PARAMS := Other)
        return PARAMS

    class InnerClass:
        (PARAMS := Other)

    return fn, inner, async_inner, InnerClass
"""
    updated = commit_params_to_source(local_only_source, {"width": 15.0})
    assert "class PARAMS(Params):\n    width = Param(15.0)\n" in updated
    assert "class Other(Params):\n    width = Param(12.0)\n" in updated
    assert "fn = lambda: (PARAMS := Other)" in updated
    assert "    def inner():\n        (PARAMS := Other)" in updated
    assert "    class InnerClass:\n        (PARAMS := Other)" in updated
