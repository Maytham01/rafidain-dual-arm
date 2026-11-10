"""Embedded runtime parity (compiles firmware/ with gcc natively or in WSL; ~1 min)."""
import shutil
import subprocess

import pytest

from rafidain.export.verify import verify


def _have_gcc():
    if shutil.which("gcc"):
        return True
    try:
        return subprocess.run(["wsl.exe", "-e", "bash", "-lc", "command -v gcc"], capture_output=True).returncode == 0
    except OSError:
        return False


@pytest.mark.skipif(not _have_gcc(), reason="needs gcc (native or WSL)")
def test_firmware_matches_simulator():
    res = verify(None, n=300)
    assert res["all_pass"], res["pass"]
