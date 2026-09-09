"""Download only the official checksum-locked CEC-2005 benchmark inputs."""
from io import BytesIO
from pathlib import Path, PurePosixPath
import hashlib
import os
import sys
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from task2.cec2005 import ARCHIVE_SHA256, FILE_SHA256, SOURCE_URL


def checked(payload, expected, name):
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f'Official checksum mismatch for {name}; nothing substituted')
    return payload


def publish(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f'{path} differs from the official data; move it aside before retrying')
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name, suffix='.part', delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(payload)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    destination = ROOT / 'data/raw/cec2005'
    archive_path = destination / 'ASCII-files.tar.gz'
    if archive_path.exists():
        raw = checked(archive_path.read_bytes(), ARCHIVE_SHA256, archive_path.name)
    else:
        with urllib.request.urlopen(SOURCE_URL, timeout=45) as response:
            raw = checked(response.read(), ARCHIVE_SHA256, archive_path.name)
    files = {}
    with tarfile.open(fileobj=BytesIO(raw), mode='r:gz') as archive:
        for name, checksum in FILE_SHA256.items():
            members = [item for item in archive.getmembers() if item.isfile() and PurePosixPath(item.name).name == name]
            if len(members) != 1:
                raise ValueError(f'Expected exactly one regular support file: {name}')
            files[name] = checked(archive.extractfile(members[0]).read(), checksum, name)
    destination.mkdir(parents=True, exist_ok=True)
    # Validate every existing destination before writing any of the checked files.
    for name, payload in {archive_path.name: raw, **files}.items():
        target = destination / name
        if target.exists() and target.read_bytes() != payload:
            raise FileExistsError(f'Existing benchmark input differs: {target}')
    publish(archive_path, raw)
    for name, payload in files.items():
        publish(destination / name, payload)
    print('Official CEC-2005 archive and both shift vectors verified and ready.')


if __name__ == '__main__':
    main()
