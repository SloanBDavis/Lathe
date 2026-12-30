from pathlib import Path

from cad.runtime.models import BuildReport
from evals.cases._drawing_fixtures import verify_part


def run_checks(
    model_path: Path,
    report: BuildReport,
    kernel_name: str = "occt",
    starter_model_path: Path | None = None,
) -> dict:
    return verify_part(Path(__file__).parent, model_path, report, kernel_name)
