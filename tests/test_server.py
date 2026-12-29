"""Tests for the local FastAPI + WebSocket CAD viewer server."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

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
