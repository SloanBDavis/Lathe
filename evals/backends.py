"""Isolated, interchangeable model producers for agent evals."""

from __future__ import annotations

import base64
import mimetypes
import os
import runpy
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from cad.agent.llm import (
    HeuristicVisualCritic,
    LLMClient,
    OpenAICompatibleClient,
    ScriptedLLMClient,
)
from cad.agent.loop import AgentLoop, AgentLoopConfig
from cad.agent.tools import CadToolset
from cad.runtime import BuildOptions, build_model
from cad.runtime.models import BuildReport, SelectionContext
from evals.schema import EvalCaseSpec

AgentBackendName = Literal["lathe", "astra", "neon", "oracle"]
_REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class BackendRunOutput:
    ok: bool
    model_path: Path
    iterations: int = 1
    tokens: int = 0
    elapsed_ms: float = 0.0
    report: BuildReport | None = None
    error: str | None = None
    stdout_tail: str = ""


class AgentBackend(Protocol):
    name: str

    def run_case(
        self,
        *,
        case: EvalCaseSpec,
        work_dir: Path,
        brief: str,
        kernel_name: str,
        max_iterations: int,
        timeout_s: float = 600.0,
        selection: SelectionContext | None = None,
        rubric: list[dict[str, Any]] | None = None,
    ) -> BackendRunOutput: ...


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def restore_canonical_fixture(case: EvalCaseSpec, work_dir: Path) -> Path | None:
    """Write the canonical fixture.step into work_dir, replacing any prior copy."""
    fixture = work_dir / "fixture.step"
    if case.fixture_module:
        _remove_path(fixture)
        runpy.run_path(str(case.path / case.fixture_module))["ensure_fixture_step"](
            fixture
        )
        return fixture
    source = getattr(case, "input_step", case.path / "fixture.step")
    if source and Path(source).is_file():
        if Path(source).resolve() != fixture.resolve():
            _remove_path(fixture)
            shutil.copyfile(source, fixture)
        return fixture
    return None


def _external_env() -> dict[str, str]:
    env = dict(os.environ)
    bin_dir = str(Path(sys.executable).parent)
    path_parts = [p for p in env.get("PATH", "").split(os.pathsep) if p]
    if bin_dir not in path_parts:
        path_parts.insert(0, bin_dir)
    env["PATH"] = os.pathsep.join(path_parts)
    root_str = str(_REPO_ROOT)
    py_parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    if root_str not in py_parts:
        py_parts.insert(0, root_str)
    env["PYTHONPATH"] = os.pathsep.join(py_parts)
    return env


def _stage(case, work_dir, brief):
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "prompt.md").write_text(brief)
    for name in [
        *case.reference_images,
        case.reference_svg,
        case.starter_model,
        case.selection_file,
    ]:
        if name:
            target = work_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(case.path / name, target)
    if case.starter_model and case.starter_model != "model.py":
        shutil.copyfile(work_dir / case.starter_model, work_dir / "model.py")
    fixture = work_dir / "fixture.step"
    if not fixture.exists():
        restore_canonical_fixture(case, work_dir)


@contextmanager
def _loop_timeout(seconds):
    """Bound the whole synchronous loop on POSIX without replacing caller timers."""
    if seconds <= 0:
        raise TimeoutError("Agent timed out during staging")
    if (
        not hasattr(signal, "setitimer")
        or threading.current_thread() is not threading.main_thread()
        or signal.getitimer(signal.ITIMER_REAL)[0]
    ):
        yield
        return

    def expired(*_args):
        raise TimeoutError(f"Agent timed out after {seconds:g}s")

    previous = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class _ImageClient:
    """Attach local images to AgentLoop's initial user message on every revision."""

    def __init__(self, client, paths):
        self.client = client
        self.images = []
        for path in paths:
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            mime = mimetypes.guess_type(path.name)[0] or "image/png"
            self.images.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{data}"},
                }
            )

    def generate_model_edit(self, *, system_prompt, messages):
        first = messages[0]
        first = {
            **first,
            "content": [{"type": "text", "text": first["content"]}, *self.images],
        }
        return self.client.generate_model_edit(
            system_prompt=system_prompt, messages=[first, *messages[1:]]
        )

    def critique_contact_sheet(self, **kwargs):
        return self.client.critique_contact_sheet(**kwargs)


class LatheAgentBackend:
    name = "lathe"

    def __init__(self, llm_client=None):
        self.llm_client = llm_client

    def _client(self, case, work_dir, timeout_s):
        client = self.llm_client or OpenAICompatibleClient(timeout_s=timeout_s)
        if case.reference_images:
            return _ImageClient(client, [work_dir / p for p in case.reference_images])
        return client

    def run_case(
        self,
        *,
        case,
        work_dir,
        brief,
        kernel_name,
        max_iterations,
        timeout_s=600.0,
        selection=None,
        rubric=None,
    ):
        start = time.monotonic()
        _stage(case, work_dir, brief)
        path = work_dir / "model.py"
        tools = CadToolset(
            workspace=work_dir, default_model="model.py", default_kernel=kernel_name
        )
        if selection:
            tools.selection_store.set_selection(selection)
        client = self._client(case, work_dir, timeout_s)
        loop = AgentLoop(
            toolset=tools,
            llm=client,
            config=AgentLoopConfig(
                max_iterations=max_iterations, kernel=kernel_name, rubric=rubric
            ),
        )
        try:
            with _loop_timeout(timeout_s - (time.monotonic() - start)):
                result = loop.run(
                    model_path=path,
                    brief=brief,
                    selection=selection,
                    kernel=kernel_name,
                )
        except TimeoutError as exc:
            return BackendRunOutput(
                False,
                path,
                error=str(exc),
                elapsed_ms=(time.monotonic() - start) * 1000,
            )
        elapsed = time.monotonic() - start
        error = None if result.ok else result.summary
        if elapsed > timeout_s:
            error = f"Timed out after {timeout_s:g}s"
        return BackendRunOutput(
            error is None,
            path,
            max(1, len(result.iterations)),
            result.total_tokens,
            elapsed * 1000,
            result.final_report,
            error,
        )


class OracleBackend(LatheAgentBackend):
    name = "oracle"

    def _client(self, case, work_dir, timeout_s):
        if hasattr(case, "reference_step"):
            # The oracle alone may read the answer. Never run downloaded Python.
            shutil.copyfile(case.reference_step, work_dir / "oracle.step")
            source = """from cad.dsl import Assembly, Params, Part

class PARAMS(Params):
    pass

def build(params: PARAMS) -> Assembly:
    assembly = Assembly()
    for name, part in Part.import_step("oracle.step").items():
        assembly.add_instance(name, part, (0, 0, 0))
    return assembly
"""
        else:
            source = (case.path / "golden_model.py").read_text()
        return ScriptedLLMClient(
            revisions=[f"```python\n{source.rstrip()}\n```\n"],
            fallback_critic=HeuristicVisualCritic(),
            model="golden_oracle",
        )


class _ExternalBackend:
    name: str
    default_command: str

    def __init__(self, extra_args=()):
        self.extra_args = list(extra_args)

    def run_case(
        self,
        *,
        case,
        work_dir,
        brief,
        kernel_name,
        max_iterations,
        timeout_s=600.0,
        selection=None,
        rubric=None,
    ):
        start = time.monotonic()
        path = work_dir / "model.py"

        def finish(error=None, report=None, tail=""):
            return BackendRunOutput(
                error is None,
                path,
                elapsed_ms=(time.monotonic() - start) * 1000,
                report=report,
                error=error,
                stdout_tail=tail,
            )

        _stage(case, work_dir, brief)
        command = shlex.split(
            os.getenv(f"LATHE_{self.name.upper()}_CMD") or self.default_command
        )
        if not shutil.which(command[0]):
            return finish(f"{self.name}: executable '{command[0]}' not found on PATH")
        files = ", ".join(
            sorted(
                str(p.relative_to(work_dir)) for p in work_dir.rglob("*") if p.is_file()
            )
        )
        prompt = (
            f"Read prompt.md and inspect the supplied files ({files}). "
            "Write a Lathe cad.dsl model.py with class PARAMS(Params) and def build(params: PARAMS). "
            "Use Part.import_step('fixture.step') for STEP inputs. Preserve all inputs. "
            f"Verify with cad build model.py --kernel {kernel_name} --sweep and fix errors.\n\n{brief}"
        )
        if rubric:
            rubric_lines = [
                f"- {check.get('id', 'check')}: {check['question']}"
                for check in rubric
                if isinstance(check, dict) and check.get("question")
            ]
            if rubric_lines:
                prompt += "\n\nVisual checks:\n" + "\n".join(rubric_lines)
        env = _external_env()

        def invoke(args):
            remaining = timeout_s - (time.monotonic() - start)
            if remaining <= 0:
                raise subprocess.TimeoutExpired(args, timeout_s)
            return subprocess.run(
                args,
                cwd=work_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                text=True,
                capture_output=True,
                timeout=remaining,
                check=False,
            )

        try:
            args = self._command(command, case, work_dir, prompt)
            proc = invoke(args)
            if proc.returncode:
                retry = self._compat_command(args, proc.stderr or "")
                if retry:
                    proc = invoke(retry)
            tail = (proc.stdout or "")[-2000:]
            if proc.returncode:
                return finish(
                    f"{self.name} exited {proc.returncode}: {(proc.stderr or tail)[-2000:]}",
                    tail=tail,
                )
            if not path.is_file():
                return finish(f"{self.name} did not produce model.py", tail=tail)
            # Always restore the canonical fixture.step before grading build so
            # workspace edits cannot spoof STEP-edit verification.
            restore_canonical_fixture(case, work_dir)
            remaining = timeout_s - (time.monotonic() - start)
            if remaining <= 0:
                return finish(f"{self.name} timed out after {timeout_s:g}s", tail=tail)
            report = build_model(
                path,
                BuildOptions(
                    kernel=kernel_name,
                    use_cache=False,
                    run_sweep=True,
                    timeout_s=remaining,
                    cache_root=work_dir / ".cad-cache",
                ),
            )
            return finish(None if report.ok else "cad build failed", report, tail)
        except subprocess.TimeoutExpired:
            return finish(f"{self.name} timed out after {timeout_s:g}s")
        except OSError as exc:
            return finish(str(exc))

    def _compat_command(self, args, stderr):
        return None


class AstraCodexBackend(_ExternalBackend):
    name = "astra"
    default_command = "codex exec --sandbox workspace-write --skip-git-repo-check"

    def _command(self, command, case, work_dir, prompt):
        images = [
            arg
            for img in case.reference_images
            for arg in ("-i", str(work_dir / img))
        ]
        return [*command, *images, "-C", str(work_dir), *self.extra_args, prompt]

    def _compat_command(self, args, stderr):
        # Support both newer Codex builds (without --full-auto) and older
        # builds that require or reject --skip-git-repo-check.
        if "unexpected argument '--full-auto'" in stderr and "--full-auto" in args:
            idx = args.index("--full-auto")
            return [
                *args[:idx],
                "--sandbox",
                "workspace-write",
                "--skip-git-repo-check",
                *args[idx + 1 :],
            ]
        if (
            "unexpected argument '--skip-git-repo-check'" in stderr
            and "--skip-git-repo-check" in args
        ):
            return [a for a in args if a != "--skip-git-repo-check"]
        if (
            "Not inside a trusted directory" in stderr
            and "--skip-git-repo-check" not in args
        ):
            return [*args[:-1], "--skip-git-repo-check", args[-1]]
        return None


class NeonAgyBackend(_ExternalBackend):
    name = "neon"
    default_command = "agy --dangerously-skip-permissions --print-timeout 0"

    def _command(self, command, case, work_dir, prompt):
        if command[-1] in ("-p", "--print", "--prompt"):
            command = command[:-1]
        return [*command, *self.extra_args, "-p", prompt]


def get_backend(
    name: AgentBackendName, *, llm_client: LLMClient | None = None
) -> AgentBackend:
    if name == "lathe":
        return LatheAgentBackend(llm_client)
    if name == "oracle":
        return OracleBackend()
    if name == "astra":
        return AstraCodexBackend()
    if name == "neon":
        return NeonAgyBackend()
    raise ValueError(f"Unknown agent backend: {name}")
