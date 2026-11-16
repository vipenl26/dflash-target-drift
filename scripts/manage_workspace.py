"""Inspect, package, and launch the project without machine-specific paths."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import common
from workspace_paths import load_workspace


def source_files(root):
    """Explicit source allowlist: no weights, datasets, local config, or run logs."""
    names = ['AGENTS.md', 'README.md', '.gitignore', 'requirements.txt',
             'environment.yml', 'workspace.example.json', 'targetdrift.pdf']
    paths = [root/name for name in names if (root/name).is_file()]
    for name in ['scripts', 'tests', 'configs', 'docs', 'research', 'third_party']:
        paths.extend((root/name).rglob('*'))
    return sorted(p for p in set(paths) if p.is_file() and not p.is_symlink()
                  and not any(x in {'.git', '__pycache__', '.pytest_cache'}
                              for x in p.relative_to(root).parts)
                  and p.suffix not in {'.pyc', '.log', '.zip', '.tar', '.gz'})


def directory_bytes(path):
    """Logical bytes, deduplicated by inode; do not follow symbolic links."""
    seen = set()
    total = 0
    if not path.is_dir():
        return 0
    for parent, dirs, files in os.walk(path, followlinks=False):
        dirs[:] = [d for d in dirs if not (Path(parent)/d).is_symlink()]
        for name in files:
            item = Path(parent)/name
            if item.is_symlink():
                continue
            stat = item.stat()
            key = (stat.st_dev, stat.st_ino)
            if key not in seen:
                total += stat.st_size
                seen.add(key)
    return total


def storage_report():
    entries = {'target': common.BASE, 'drafter': common.DRAFT,
               'adapters': common.MODELS/'target-drift', 'data': common.DATA,
               'results': common.ROOT/'results', 'artifacts': common.ROOT/'artifacts',
               'local_checkpoints': common.ROOT/'checkpoints'}
    report = {key: dict(path=str(path), exists=path.is_dir(), bytes=directory_bytes(path))
              for key, path in entries.items()}
    report['source'] = dict(path=str(common.ROOT), exists=True,
                            bytes=sum(p.stat().st_size for p in source_files(common.ROOT)))
    for item in report.values():
        item['gib'] = round(item['bytes']/2**30, 3)
    return dict(items=report, total_gib=round(sum(v['bytes'] for v in report.values())/2**30, 3),
                note='Logical bytes; no symlink traversal. Excludes the Conda environment and unrelated projects. Keep roots disjoint to avoid double counting.')


def bundle(root, output):
    output = output.expanduser().resolve()
    paths = source_files(root)
    if output in paths:
        raise ValueError('Bundle output cannot replace a source file')
    manifest = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects prior bundles and files.
    with output.open('xb') as stream:
        with tarfile.open(fileobj=stream, mode='w:gz', dereference=False) as archive:
            for p in paths:
                archive.add(p, arcname='target-drift/'+str(p.relative_to(root)), recursive=False)
            payload = (json.dumps({'sha256': manifest}, indent=2)+'\n').encode()
            info = tarfile.TarInfo('target-drift/BUNDLE_MANIFEST.json')
            info.size = len(payload)
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(payload))
    return dict(bundle=str(output), bytes=output.stat().st_size, files=len(paths))


def verify_bundle(root):
    manifest = json.loads((root/'BUNDLE_MANIFEST.json').read_text())
    errors = []
    for name, expected in manifest['sha256'].items():
        path = root/name
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError('Invalid bundle path')
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            errors.append(name)
    return dict(ok=not errors, changed_or_missing=errors)


def relink(apply=False):
    records = []
    parent = common.MODELS/'target-drift'
    for target in sorted(parent.iterdir()) if parent.is_dir() else []:
        if not target.is_dir() or target.is_symlink():
            continue
        link = common.ROOT/'checkpoints'/target.name
        if link.exists() and not link.is_symlink():
            records.append(dict(name=target.name, status='kept-real-directory'))
            continue
        relative = os.path.relpath(target.resolve(), link.parent)
        if link.is_symlink() and os.readlink(link) == relative:
            status = 'already-relative'
        elif apply:
            common.checkpoint_link(target.name, target, replace=True)
            status = 'linked'
        else:
            status = 'would-link'
        records.append(dict(name=target.name, target=relative, status=status))
    return records


def check():
    errors, warnings = [], []
    for name, path in [('target', common.BASE), ('drafter', common.DRAFT)]:
        if not (path/'config.json').is_file() or not list(path.glob('*.safetensors')):
            errors.append(f'Missing {name} snapshot: {path}')
    if not (common.DATA/'dataset-manifest.json').is_file():
        errors.append(f'Missing dataset manifest: {common.DATA}')
    try:
        revision = common.vendor_revision()
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        errors.append(str(exc))
        revision = None
    for path in (common.ROOT/'checkpoints').glob('*'):
        if path.is_symlink() and not path.exists():
            warnings.append(f'Broken historical checkpoint link: {path.name}')
    return dict(ok=not errors, paths=load_workspace().as_dict(), errors=errors,
                warnings=warnings, dflash_revision=revision,
                note='Filesystem check only; CUDA, package compatibility, complete weight hashes, and code sandbox need GPU preflight.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ['show', 'storage', 'check', 'verify-bundle']:
        commands.add_parser(name)
    pack = commands.add_parser('bundle')
    pack.add_argument('--output', type=Path, required=True)
    links = commands.add_parser('relink-checkpoints')
    links.add_argument('--apply', action='store_true', help='Repair only links with an existing model directory')
    run = commands.add_parser('run', help='Launch a repository script with stable CWD and storage settings')
    run.add_argument('script', help='Filename under scripts/, for example evaluate_quality.py')
    run.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command == 'show':
        result = load_workspace().as_dict()
    elif args.command == 'storage':
        result = storage_report()
    elif args.command == 'check':
        result = check()
    elif args.command == 'bundle':
        result = bundle(common.ROOT, args.output)
    elif args.command == 'verify-bundle':
        result = verify_bundle(common.ROOT)
    elif args.command == 'relink-checkpoints':
        result = relink(args.apply)
    else:
        script = (common.ROOT/'scripts'/args.script).resolve()
        if not script.is_relative_to(common.ROOT/'scripts') or not script.is_file() or script.suffix != '.py':
            parser.error('Choose an existing Python script under scripts/')
        for name in ['artifacts', 'results', 'checkpoints']:
            (common.ROOT/name).mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, TD_MODELS=str(common.MODELS), TD_DATA=str(common.DATA))
        return subprocess.call([sys.executable, str(script), *args.arguments], cwd=common.ROOT, env=env)
    print(json.dumps(result, indent=2))
    return 1 if isinstance(result, dict) and result.get('ok') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
