"""Fetch or verify the versioned PredHLM model bundles with the standard library."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / 'model/manifest.json').read_text(encoding='utf-8'))


def verify(path, entry):
    """Check the length and hash before a file can be used for inference."""
    if not path.is_file() or path.stat().st_size != entry['bytes']:
        return False
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest() == entry['sha256']


def install(name, args):
    entry = MANIFEST['models'][name]
    root = args.model_dir.resolve()
    target = root / name
    files = entry['files']
    if target.is_symlink():
        raise ValueError(f'Refusing to install into a symlink: {target}')
    bad = []
    for rel, spec in files.items():
        path = root / rel
        if not path.resolve().is_relative_to(target) or path.is_symlink():
            raise ValueError(f'Unsafe model path: {path}')
        if not verify(path, spec):
            bad.append(rel)
    if not bad:
        print(f'{name}: verified {len(files)} files')
        return
    if args.verify:
        raise ValueError(f'Missing or changed file: {bad[0]} ({len(bad)} total in {name})')
    if not args.force and any((root / rel).exists() for rel in bad):
        raise ValueError(f'Changed files in {target}. Use --force to replace them '
                         'or choose another --model_dir.')
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        if args.from_dir:
            archive = args.from_dir / entry['asset']
        else:
            archive = stage / entry['asset']
            url = f"https://github.com/{MANIFEST['repository']}/releases/download/{MANIFEST['tag']}/{archive.name}"
            print(f"Fetching {url} ({entry['bytes'] / 1e6:.1f} MB)", flush=True)
            with urlopen(url, timeout=120) as response, archive.open('wb') as out:
                shutil.copyfileobj(response, out, length=4 << 20)
        if not verify(archive, entry):
            raise ValueError(f'Missing archive or SHA-256 mismatch: {archive}')
        with ZipFile(archive) as bundle:
            if sorted(bundle.namelist()) != sorted(files):
                raise ValueError(f'Unexpected file list in {archive}')
            for rel in bad:
                item = bundle.getinfo(rel)
                if item.file_size != files[rel]['bytes']:
                    raise ValueError(f'Incorrect size for {rel}')
                path = stage / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(item) as src, path.open('wb') as out:
                    shutil.copyfileobj(src, out, length=4 << 20)
                if not verify(path, files[rel]):
                    raise ValueError(f'SHA-256 mismatch for {rel}')
        for rel in bad:
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            (stage / rel).replace(path)
        print(f'{name}: installed and verified {len(bad)} files')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', choices=['all', *MANIFEST['groups'], *MANIFEST['models']], default='all')
    ap.add_argument('--model_dir', type=Path, default=ROOT / 'model')
    ap.add_argument('--from_dir', type=Path, help='Use previously downloaded ZIP archives offline')
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument('--verify', action='store_true', help='Verify installed files without downloading')
    modes.add_argument('--force', action='store_true', help='Replace changed files listed in the manifest')
    args = ap.parse_args()
    names = list(MANIFEST['models']) if args.model == 'all' else MANIFEST['groups'].get(args.model, [args.model])
    try:
        for name in names:
            install(name, args)
    except (OSError, ValueError, BadZipFile) as exc:
        ap.exit(1, f'Model installation failed: {exc}\n')


if __name__ == '__main__':
    main()
