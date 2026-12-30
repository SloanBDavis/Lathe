"""Format selection and collision checks for model exports."""

from pathlib import Path
from stat import S_ISREG


def check_output_path(source: Path, output: Path) -> None:
    """Reject output paths that resolve to or alias an input source path."""
    source_resolved = source.resolve()
    output_resolved = output.resolve()
    if output_resolved == source_resolved:
        raise ValueError(f"Output path {output} collides with source path {source}")
    try:
        is_same = output_resolved.samefile(source_resolved)
    except FileNotFoundError:
        is_same = False
    except OSError as exc:
        raise ValueError(
            f"Cannot verify output path {output} against source path {source}: {exc}"
        ) from exc
    if is_same:
        raise ValueError(
            f"Output path {output} collides with source path {source} "
            "(hard link or file alias)"
        )


def check_regular_output_path(output: Path) -> None:
    """Allow a new file or an existing regular file with one directory entry."""
    try:
        info = output.lstat()
    except FileNotFoundError:
        return
    if not S_ISREG(info.st_mode) or info.st_nlink > 1:
        raise ValueError(
            f"Output path must be a regular file without hard links: {output}"
        )


_EXPORT_EXTENSIONS: dict[str, str] = {
    ".step": "step",
    ".stp": "step",
    ".iges": "iges",
    ".igs": "iges",
    ".brep": "brep",
    ".brp": "brep",
    ".stl": "stl",
    ".obj": "obj",
    ".glb": "glb",
    ".gltf": "gltf",
}
_VALID_EXPORT_FORMATS = frozenset(_EXPORT_EXTENSIONS.values())


def resolve_export_format(fmt: str, output_path: Path) -> str:
    normalized = str(fmt or "auto").strip().lower()
    if normalized == "auto":
        suffix = output_path.suffix.lower()
        resolved = _EXPORT_EXTENSIONS.get(suffix)
        if resolved is None:
            raise ValueError(
                f"Cannot infer export format from extension {suffix!r}; pass --format explicitly"
            )
        return resolved
    if normalized not in _VALID_EXPORT_FORMATS:
        raise ValueError(
            f"Unsupported export format {fmt!r}; expected one of {sorted(_VALID_EXPORT_FORMATS)}"
        )
    return normalized


def gltf_sidecar(output: Path) -> Path:
    sidecar = output.with_suffix(".bin")
    check_output_path(output, sidecar)
    return sidecar


def check_export_paths(source: Path, output: Path, fmt: str) -> str:
    check_output_path(source, output)
    resolved = resolve_export_format(fmt, output)
    if resolved == "gltf":
        check_output_path(source, gltf_sidecar(output))
    return resolved
