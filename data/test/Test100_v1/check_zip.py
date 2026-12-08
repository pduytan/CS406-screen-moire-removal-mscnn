"""Verify ZIP CRC and extract only regular files into a fresh directory."""
import argparse
import hashlib
from pathlib import Path
import re
import shutil
import stat
import zipfile

RESERVED = {'CON', 'PRN', 'AUX', 'NUL', *(f'{prefix}{n}' for prefix in ('COM', 'LPT') for n in range(1, 10))}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def parts(name):
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*', name):
        raise ValueError(f'Invalid relative path: {name}')
    names = name.split('/')
    if any(part.endswith('.') or part.split('.')[0].upper() in RESERVED for part in names):
        raise ValueError(f'Unsafe path component: {name}')
    return names


def checked_path(root, name):
    root = Path(root).resolve()
    result = root.joinpath(*parts(name)).resolve()
    if not result.is_relative_to(root):
        raise ValueError(f'Path escapes the data root: {name}')
    return result


def extract(source, destination):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    with zipfile.ZipFile(source) as archive:
        entries = archive.infolist()
        all_names = set()
        for entry in entries:
            parts(entry.filename)
            key = entry.filename.casefold()
            if key in all_names or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG):
                raise ValueError(f'Unexpected ZIP entry: {entry.filename}')
            all_names.add(key)
        if any('/'.join(n.split('/')[:i]) in all_names for n in all_names for i in range(1, len(n.split('/')))):
            raise ValueError('ZIP contains a file in place of a parent folder')
        if (bad := archive.testzip()) is not None:
            raise ValueError(f'Bad ZIP CRC: {bad}')
        destination.mkdir(parents=True, exist_ok=False)
        for entry in entries:
            target = checked_path(destination, entry.filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source_stream, target.open('xb') as target_stream:
                shutil.copyfileobj(source_stream, target_stream)
    print(f'PASS ZIP CRC and extraction: {len(entries)} files -> {destination}', flush=True)
    print(f'SHA-256 {sha(source)}', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path)
    cli.add_argument('destination', type=Path)
    args = cli.parse_args()
    extract(args.source, args.destination)
