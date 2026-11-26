import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture
def project(tmp_path):
    """A fresh copy of sample_project for each test."""
    dest = tmp_path / "sample_project"
    shutil.copytree(ROOT / "sample_project", dest,
                    ignore=shutil.ignore_patterns(".testwriter", "__pycache__", "test_gen_*"))
    return dest
