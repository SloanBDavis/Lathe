"""LLM and visual critic abstractions for the autonomous CAD edit-verify-fix loop."""

from __future__ import annotations

import base64
import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import httpx
import numpy as np
from PIL import Image, UnidentifiedImageError

_FENCED_BLOCK_RE = re.compile(
    r"```(?P<lang>[a-zA-Z0-9_+-]*)\s*\n(?P<body>.*?)```",
    re.DOTALL,
)
_HUNK_HEADER_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)
_PYTHON_START_RE = re.compile(
    r"^\s*(?:from\s+\S+\s+import|import\s+\S+|class\s+\w+|def\s+\w+|#|\"\"\"|''')"
)
_CONTACT_SHEET_BG = np.array([246, 249, 252], dtype=np.int16)
_IMAGE_FORMATS = {
    ".png": ("PNG", "image/png"),
    ".jpg": ("JPEG", "image/jpeg"),
    ".jpeg": ("JPEG", "image/jpeg"),
    ".webp": ("WEBP", "image/webp"),
}


def encode_image_content_part(image_path: Path) -> dict[str, Any]:
    """Validate a raster reference and encode it as a chat image_url part."""
    path = Path(image_path)
    image_format = _IMAGE_FORMATS.get(path.suffix.lower())
    if image_format is None:
        raise ValueError(
            f"Unsupported reference image format for {path}. Expected PNG, JPG, JPEG, or WebP."
        )
    if not path.is_file():
        raise FileNotFoundError(f"Reference image file not found: {path}")
    expected_format, mime = image_format
    data = path.read_bytes()
    try:
        with Image.open(BytesIO(data), formats=[expected_format]) as image:
            image.verify()
        with Image.open(BytesIO(data), formats=[expected_format]) as image:
            image.load()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Invalid {expected_format} reference image: {path}") from exc
    encoded = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}


@dataclass
class LLMMessage:
    """Single chat message sent to or received from an LLM client."""

    role: Literal["system", "user", "assistant"]
    content: str | list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {"role": self.role, "content": self.content}


@dataclass
class LLMResponse:
    """Normalized response from a code-generation LLM call."""

    content: str
    code_update: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""


@dataclass
class VisualCritique:
    """Structured Stage 3 visual review result."""

    passed: bool
    summary: str
    defects: list[str] = field(default_factory=list)
    suggested_custom_view: dict[str, Any] | None = None


@runtime_checkable
class VisualCritic(Protocol):
    """Stage 3 visual verification interface."""

    def critique_contact_sheet(
        self,
        *,
        brief: str,
        image_path: Path,
        report_summary: dict[str, Any],
        rubric: list[dict[str, Any]] | None = None,
    ) -> VisualCritique: ...


@runtime_checkable
class LLMClient(Protocol):
    """Combined code-editing and visual-critique LLM interface."""

    def generate_model_edit(
        self, *, system_prompt: str, messages: list[dict[str, Any]]
    ) -> LLMResponse: ...

    def critique_contact_sheet(
        self,
        *,
        brief: str,
        image_path: Path,
        report_summary: dict[str, Any],
        rubric: list[dict[str, Any]] | None = None,
    ) -> VisualCritique: ...


def is_unified_diff(text: str) -> bool:
    """Return True if *text* contains unified diff hunks."""
    return any(_HUNK_HEADER_RE.match(line) for line in text.splitlines())


def extract_code_update(content: str) -> str | None:
    """Extract Python source code or a unified diff patch from an LLM response."""
    if not content or not content.strip():
        return None

    blocks = [
        (m.group("lang").strip().lower(), m.group("body"))
        for m in _FENCED_BLOCK_RE.finditer(content)
    ]
    if blocks:
        py_blocks = [
            body for lang, body in blocks if lang in ("python", "py", "python3")
        ]
        if py_blocks:
            return py_blocks[-1].strip("\n") + "\n"

        diff_blocks = [body for lang, body in blocks if lang in ("diff", "patch")]
        if diff_blocks:
            return diff_blocks[-1].strip("\n") + "\n"

        generic_blocks = [body for lang, body in blocks if lang == ""]
        if generic_blocks:
            return generic_blocks[-1].strip("\n") + "\n"

    stripped = content.strip()
    if is_unified_diff(stripped):
        return stripped + "\n"
    if _PYTHON_START_RE.match(stripped):
        return stripped + "\n"
    return None


def apply_unified_diff(original: str, patch: str) -> str:
    """Apply a unified diff patch to *original* source text."""
    orig_lines = original.splitlines(keepends=True)
    patch_lines = patch.splitlines()
    result: list[str] = []
    src_idx = 0
    i = 0
    applied_hunk = False

    while i < len(patch_lines):
        line = patch_lines[i]
        match = _HUNK_HEADER_RE.match(line)
        if not match:
            i += 1
            continue

        applied_hunk = True
        old_start = int(match.group("old_start"))
        old_count_group = match.group("old_count")
        old_count = int(old_count_group) if old_count_group is not None else 1
        target_idx = old_start if old_count == 0 else max(old_start - 1, 0)
        if target_idx < src_idx or target_idx > len(orig_lines):
            raise ValueError(
                f"Unified diff hunk out of range at line {old_start} "
                f"(source has {len(orig_lines)} lines)"
            )

        result.extend(orig_lines[src_idx:target_idx])
        src_idx = target_idx
        i += 1

        while i < len(patch_lines):
            pline = patch_lines[i]
            if _HUNK_HEADER_RE.match(pline) or pline.startswith(("--- ", "+++ ")):
                break
            if pline.startswith("\\ No newline at end of file"):
                if result and result[-1].endswith("\n"):
                    result[-1] = result[-1][:-1]
                i += 1
                continue
            if not pline:
                prefix, text = " ", ""
            else:
                prefix, text = pline[0], pline[1:]

            if prefix == " ":
                if src_idx >= len(orig_lines) or orig_lines[src_idx].rstrip("\r\n") != text:
                    actual = (
                        orig_lines[src_idx].rstrip("\r\n")
                        if src_idx < len(orig_lines)
                        else "<EOF>"
                    )
                    raise ValueError(
                        f"Unified diff context mismatch at line {src_idx + 1}: "
                        f"expected {text!r}, got {actual!r}"
                    )
                result.append(orig_lines[src_idx])
                src_idx += 1
            elif prefix == "-":
                if src_idx >= len(orig_lines) or orig_lines[src_idx].rstrip("\r\n") != text:
                    actual = (
                        orig_lines[src_idx].rstrip("\r\n")
                        if src_idx < len(orig_lines)
                        else "<EOF>"
                    )
                    raise ValueError(
                        f"Unified diff removal mismatch at line {src_idx + 1}: "
                        f"expected {text!r}, got {actual!r}"
                    )
                src_idx += 1
            elif prefix == "+":
                result.append(text + "\n")
            else:
                break
            i += 1

    if not applied_hunk:
        raise ValueError("Patch did not contain any valid unified diff hunks")

    result.extend(orig_lines[src_idx:])
    return "".join(result)


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from raw or markdown-fenced LLM output."""
    cleaned = text.strip()
    match = _FENCED_BLOCK_RE.search(cleaned)
    if match:
        cleaned = match.group("body").strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise TypeError("Expected JSON object in visual critique response")
    return data


class HeuristicVisualCritic:
    """Deterministic offline Stage 3 verifier when no VLM API key is configured."""

    def __init__(
        self,
        *,
        min_width: int = 600,
        min_height: int = 400,
        expected_size: tuple[int, int] | None = None,
        min_tile_non_bg_ratio: float = 0.002,
        min_tile_std: float = 1.5,
    ) -> None:
        self.min_width = min_width
        self.min_height = min_height
        self.expected_size = expected_size
        self.min_tile_non_bg_ratio = min_tile_non_bg_ratio
        self.min_tile_std = min_tile_std

    def critique_contact_sheet(
        self,
        *,
        brief: str,
        image_path: Path,
        report_summary: dict[str, Any],
        rubric: list[dict[str, Any]] | None = None,
    ) -> VisualCritique:
        del brief, rubric  # Deterministic checks validate image & build signals.
        defects: list[str] = []
        path = Path(image_path)

        if not path.is_file():
            defects.append(f"Contact sheet PNG does not exist: {path}")
        else:
            try:
                with Image.open(path) as img:
                    if img.format != "PNG":
                        defects.append(
                            f"Expected PNG contact sheet, got {img.format!r}"
                        )
                    width, height = img.size
                    if self.expected_size is not None and (width, height) != self.expected_size:
                        defects.append(
                            f"Unexpected contact sheet dimensions {(width, height)}, "
                            f"expected {self.expected_size}"
                        )
                    elif width < self.min_width or height < self.min_height:
                        defects.append(
                            f"Contact sheet dimensions {(width, height)} smaller than "
                            f"minimum {(self.min_width, self.min_height)}"
                        )

                    rgb = np.asarray(img.convert("RGB"), dtype=np.int16)
            except (OSError, UnidentifiedImageError, ValueError) as exc:
                defects.append(f"Failed to read contact sheet PNG: {exc}")
                rgb = None

            if rgb is not None and rgb.size > 0:
                if float(rgb.std()) < self.min_tile_std:
                    defects.append("Contact sheet image appears blank or uniform")
                else:
                    self._check_six_tiles(rgb, defects)

        self._check_report_completeness(report_summary, defects)

        if defects:
            return VisualCritique(
                passed=False,
                summary=f"Heuristic visual check failed with {len(defects)} defect(s).",
                defects=defects,
                suggested_custom_view=None,
            )
        return VisualCritique(
            passed=True,
            summary="Heuristic visual check passed: 6-view contact sheet and build report verified.",
            defects=[],
            suggested_custom_view=None,
        )

    def _check_six_tiles(self, rgb: np.ndarray, defects: list[str]) -> None:
        height, width, _ = rgb.shape
        header = height // 16
        tile_w = width // 3
        tile_h = (height - header) // 2
        if tile_w < 20 or tile_h < 20:
            defects.append(f"Contact sheet tile size too small: {tile_w}x{tile_h}")
            return

        crops: list[np.ndarray] = []
        for idx in range(6):
            col = idx % 3
            row = idx // 3
            x0 = col * tile_w
            y0 = header + row * tile_h
            # Crop central region of each tile to exclude corner labels/triad/borders.
            ix0 = x0 + int(tile_w * 0.12)
            ix1 = x0 + int(tile_w * 0.88)
            iy0 = y0 + int(tile_h * 0.15)
            iy1 = y0 + int(tile_h * 0.82)
            crop = rgb[iy0:iy1, ix0:ix1]
            crops.append(crop)

            diff_bg = np.abs(crop - _CONTACT_SHEET_BG).max(axis=2)
            non_bg_ratio = float((diff_bg > 15).mean())
            tile_std = float(crop.std())
            if non_bg_ratio < self.min_tile_non_bg_ratio or tile_std < self.min_tile_std:
                defects.append(
                    f"Contact sheet tile {idx} appears blank "
                    f"(non_bg_ratio={non_bg_ratio:.4f}, std={tile_std:.2f})"
                )

        if len(crops) == 6 and not defects:
            first = crops[0]
            max_diff = max(
                float(np.abs(other - first).mean()) for other in crops[1:]
            )
            if max_diff < 0.5:
                defects.append(
                    "All 6 contact sheet tiles are nearly identical (expected multi-view content)"
                )

    @staticmethod
    def _check_report_completeness(
        report_summary: dict[str, Any], defects: list[str]
    ) -> None:
        if not report_summary:
            defects.append("Build report summary is empty")
            return
        if report_summary.get("ok") is False:
            defects.append("Build report is marked ok=False")
        if report_summary.get("errors"):
            defects.append("Build report still contains unresolved errors")
        bodies = report_summary.get("bodies")
        if not bodies:
            defects.append("Build report contains no bodies")
            return
        for body in bodies:
            name = body.get("name", "<unnamed>")
            if body.get("valid") is False:
                defects.append(f"Body {name!r} is not valid")
            if body.get("is_closed_manifold") is False:
                defects.append(f"Body {name!r} is not a closed manifold")
            volume = body.get("volume")
            if volume is not None and volume <= 0:
                defects.append(f"Body {name!r} has non-positive volume ({volume})")


class OpenAICompatibleClient:
    """OpenAI-compatible HTTP LLM/VLM client backed by httpx."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        vlm_model: str | None = None,
        timeout_s: float = 120.0,
        temperature: float = 0.2,
        fallback_critic: VisualCritic | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_key = (
            api_key
            if api_key is not None
            else (
                os.environ.get("CAD_LLM_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
                or ""
            )
        )
        self.base_url = (
            base_url
            or os.environ.get("CAD_LLM_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.model = model or os.environ.get("CAD_LLM_MODEL") or "gpt-4.1"
        self.vlm_model = (
            vlm_model or os.environ.get("CAD_VLM_MODEL") or self.model
        )
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.fallback_critic = fallback_critic or HeuristicVisualCritic()
        self._http_client = http_client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _post_chat_completions(self, payload: dict[str, Any]) -> dict[str, Any]:
        if (
            not self.api_key
            and self._http_client is None
            and "api.openai.com" in self.base_url
        ):
            raise RuntimeError(
                "Missing API key: set CAD_LLM_API_KEY or OPENAI_API_KEY"
            )
        url = f"{self.base_url}/chat/completions"
        if self._http_client is not None:
            response = self._http_client.post(
                url, json=payload, headers=self._headers(), timeout=self.timeout_s
            )
            response.raise_for_status()
            return response.json()

        with httpx.Client(timeout=self.timeout_s) as client:
            response = client.post(url, json=payload, headers=self._headers())
            response.raise_for_status()
            return response.json()

    def generate_model_edit(
        self, *, system_prompt: str, messages: list[dict[str, Any]]
    ) -> LLMResponse:
        full_messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *messages,
        ]
        payload = {
            "model": self.model,
            "messages": full_messages,
            "temperature": self.temperature,
        }
        data = self._post_chat_completions(payload)
        choices = data.get("choices") or []
        content = ""
        if choices:
            msg = choices[0].get("message") or {}
            raw = msg.get("content", "")
            content = raw if isinstance(raw, str) else json.dumps(raw)
        usage = data.get("usage") or {}
        return LLMResponse(
            content=content,
            code_update=extract_code_update(content),
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
            model=str(data.get("model") or self.model),
        )

    def critique_contact_sheet(
        self,
        *,
        brief: str,
        image_path: Path,
        report_summary: dict[str, Any],
        rubric: list[dict[str, Any]] | None = None,
    ) -> VisualCritique:
        if not self.api_key and self._http_client is None:
            return self.fallback_critic.critique_contact_sheet(
                brief=brief,
                image_path=image_path,
                report_summary=report_summary,
                rubric=rubric,
            )

        path = Path(image_path)
        if not path.is_file():
            return VisualCritique(
                passed=False,
                summary=f"Contact sheet missing: {path}",
                defects=[f"Contact sheet PNG does not exist: {path}"],
                suggested_custom_view=None,
            )

        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        rubric_block = (
            f"\nVisual Rubric:\n{json.dumps(rubric, indent=2)}\n" if rubric else ""
        )
        prompt_text = (
            "You are a mechanical CAD visual quality inspector reviewing a 6-view "
            "orthographic/isometric contact sheet (iso front-right, iso back-left, "
            "front, top, right, section/exploded).\n"
            f"Design Brief:\n{brief}\n"
            f"{rubric_block}"
            f"Build Report Summary:\n{json.dumps(report_summary, indent=2)}\n\n"
            "Respond ONLY with a JSON object with keys:\n"
            '  "passed": boolean,\n'
            '  "summary": string,\n'
            '  "defects": list of concise defect strings (empty if passed),\n'
            '  "suggested_custom_view": null or object with camera spec '
            '(e.g. {"preset": "front", "zoom": 1.5} or {"camera": {...}, "section_plane": {...}}).\n'
        )
        payload = {
            "model": self.vlm_model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": "You inspect CAD renders and return strict JSON critiques.",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{encoded}"
                            },
                        },
                    ],
                },
            ],
        }
        data = self._post_chat_completions(payload)
        choices = data.get("choices") or []
        raw_content = ""
        if choices:
            msg = choices[0].get("message") or {}
            raw = msg.get("content", "")
            raw_content = raw if isinstance(raw, str) else json.dumps(raw)

        try:
            parsed = _extract_json_object(raw_content)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            return VisualCritique(
                passed=False,
                summary=f"Failed to parse VLM JSON response: {exc}",
                defects=[f"Unparseable VLM response: {raw_content[:200]}"],
                suggested_custom_view=None,
            )

        raw_defects = parsed.get("defects")
        if raw_defects is None:
            defects: list[str] = []
        elif isinstance(raw_defects, list):
            defects = [str(d) for d in raw_defects]
        else:
            defects = [str(raw_defects)]

        suggested = parsed.get("suggested_custom_view")
        if suggested is not None and not isinstance(suggested, dict):
            suggested = None

        if "passed" not in parsed:
            diagnostic = (
                "VLM critique response is missing required boolean 'passed' verdict."
            )
            defects.append(diagnostic)
            return VisualCritique(
                passed=False,
                summary=diagnostic,
                defects=defects,
                suggested_custom_view=None,
            )

        raw_passed = parsed["passed"]
        if not isinstance(raw_passed, bool):
            diagnostic = (
                "VLM critique response has non-boolean 'passed' verdict "
                f"({type(raw_passed).__name__}: {raw_passed!r}); expected JSON boolean."
            )
            defects.append(diagnostic)
            return VisualCritique(
                passed=False,
                summary=diagnostic,
                defects=defects,
                suggested_custom_view=None,
            )

        passed = raw_passed is True
        summary = str(
            parsed.get("summary")
            or ("Visual check passed." if passed else "Visual check failed.")
        )
        return VisualCritique(
            passed=passed,
            summary=summary,
            defects=defects,
            suggested_custom_view=suggested,
        )


class ScriptedLLMClient:
    """Deterministic scripted LLM/VLM client for offline tests and eval dry-runs."""

    def __init__(
        self,
        revisions: Sequence[str | LLMResponse],
        visual_critiques: Sequence[VisualCritique] | None = None,
        *,
        fallback_critic: VisualCritic | None = None,
        model: str = "scripted",
    ) -> None:
        self._revisions = list(revisions)
        self._visual_critiques = (
            list(visual_critiques) if visual_critiques is not None else None
        )
        self.fallback_critic = fallback_critic or HeuristicVisualCritic()
        self.model = model
        self._rev_index = 0
        self._critique_index = 0
        self.edit_calls: list[dict[str, Any]] = []
        self.critique_calls: list[dict[str, Any]] = []

    def generate_model_edit(
        self, *, system_prompt: str, messages: list[dict[str, Any]]
    ) -> LLMResponse:
        self.edit_calls.append(
            {
                "system_prompt": system_prompt,
                "messages": list(messages),
            }
        )
        if not self._revisions:
            raise RuntimeError("ScriptedLLMClient has no scripted revisions")

        item = self._revisions[min(self._rev_index, len(self._revisions) - 1)]
        self._rev_index += 1

        if isinstance(item, LLMResponse):
            return item

        code_update = extract_code_update(item)
        if code_update is None:
            code_update = item
        prompt_chars = len(system_prompt)
        for message in messages:
            content = message.get("content", "")
            if isinstance(content, list):
                prompt_chars += sum(
                    len(part.get("text", ""))
                    for part in content
                    if part.get("type") == "text"
                )
            else:
                prompt_chars += len(str(content))
        return LLMResponse(
            content=item,
            code_update=code_update,
            prompt_tokens=max(1, prompt_chars // 4),
            completion_tokens=max(1, len(item) // 4),
            model=self.model,
        )

    def critique_contact_sheet(
        self,
        *,
        brief: str,
        image_path: Path,
        report_summary: dict[str, Any],
        rubric: list[dict[str, Any]] | None = None,
    ) -> VisualCritique:
        self.critique_calls.append(
            {
                "brief": brief,
                "image_path": Path(image_path),
                "report_summary": report_summary,
                "rubric": rubric,
            }
        )
        if self._visual_critiques:
            critique = self._visual_critiques[
                min(self._critique_index, len(self._visual_critiques) - 1)
            ]
            self._critique_index += 1
            return critique

        return self.fallback_critic.critique_contact_sheet(
            brief=brief,
            image_path=image_path,
            report_summary=report_summary,
            rubric=rubric,
        )
