"""Fail early when the tests would run against another copy of the package."""

from pathlib import Path

import planetcropser

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_DIR = REPO_ROOT / "src" / "planetcropser"
IMPORTED_DIR = Path(planetcropser.__file__).resolve().parent

if IMPORTED_DIR != PACKAGE_DIR:
    raise RuntimeError(
        "tests must import planetcropser from "
        f"{PACKAGE_DIR}, not {IMPORTED_DIR}; "
        "run scripts/dev-env to create a checkout-local environment"
    )
