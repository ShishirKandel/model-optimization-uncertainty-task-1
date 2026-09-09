"""Public checkouts and original Windows lock files must both retain identity checks."""
from pathlib import Path
import hashlib
import shutil
import pytest
from task2.artifacts import ArtifactConflictError
from task2.flc_optimisation import _execution_environment

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('encoding', ['utf-8', 'utf-8-sig', 'utf-16'])
@pytest.mark.parametrize('newline', ['\n', '\r\n'])
def test_environment_accepts_lock_encoding_without_losing_raw_hash(tmp_path, encoding, newline):
    (tmp_path/'src/task2').mkdir(parents=True)
    shutil.copy2(ROOT/'src/task2/cli.py', tmp_path/'src/task2/cli.py')
    shutil.copy2(ROOT/'pyproject.toml', tmp_path/'pyproject.toml')
    lock = tmp_path/'requirements.lock.txt'
    lock.write_text((ROOT/'requirements.lock.txt').read_text(encoding='utf-8-sig'), encoding=encoding, newline=newline)
    result = _execution_environment(tmp_path)
    assert result['requirements_lock_sha256'] == hashlib.sha256(lock.read_bytes()).hexdigest()
    for package, version in result['locked_versions'].items():
        assert result[package] == version


def test_environment_rejects_unreadable_lock(tmp_path):
    (tmp_path/'requirements.lock.txt').write_bytes(b'\xff')
    with pytest.raises(ArtifactConflictError, match='absent or invalid'):
        _execution_environment(tmp_path)
