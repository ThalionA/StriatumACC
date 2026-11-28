"""Copy only explicitly referenced, shareable sources into a deployment snapshot.

No raw data, credentials or recursive directory export. Runtime snapshots are ignored.
References come from seed.json and, with --board, from the cards in a GET /api/export file.
Also resolves active sibling StriatumACC worktrees (StriatumACC-tcca, StriatumACC-coherence)
when a referenced file lives on an unmerged worktree.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil

MAX_BYTES = 5_000_000


def normalise(line):
    """'documents/audit.md (§2)' -> 'documents/audit.md': strip whitespace and one trailing note."""
    return re.sub(r'\s*\([^()]*\)$', '', line.strip()).strip()


def resolve_candidate(roots, reference):
    """Find the first valid root containing reference, or return (roots[0], (roots[0] / reference).resolve())."""
    for root in roots:
        candidate = (root / reference).resolve()
        if candidate.is_relative_to(root) and candidate.exists():
            return root, candidate
    primary = roots[0]
    return primary, (primary / reference).resolve()


def package(repo, app, output, board=None):
    """Copy referenced .md/.png files from repo (or sibling StriatumACC worktrees) into output/evidence."""
    repo, output = Path(repo).resolve(), Path(output)
    roots = [repo]
    for sibling_name in ('StriatumACC-tcca', 'StriatumACC-coherence'):
        sibling = (repo.parent / sibling_name).resolve()
        if sibling.is_dir():
            roots.append(sibling)
    items = json.loads((Path(app) / 'seed.json').read_text())
    if board:
        items += json.loads(Path(board).read_text())['items']
    destination = output / 'evidence'
    destination.mkdir(parents=True, exist_ok=True)
    index = {}
    captured = datetime.datetime.now(datetime.timezone.utc).isoformat()
    references = {normalise(line) for item in items for line in (item.get('source') or '').splitlines()}
    for reference in sorted(references - {''}):
        if reference.lower().startswith(('http://', 'https://')):
            continue
        root, source = resolve_candidate(roots, reference)
        if not source.is_relative_to(root):
            reason = 'outside the repository'
        elif source.is_dir():
            reason = 'directory'
        elif not source.is_file():
            reason = 'missing'
        elif source.suffix not in {'.md', '.png'}:
            reason = 'only .md and .png are published'
        elif source.stat().st_size > MAX_BYTES:
            reason = 'larger than 5 MB'
        else:
            name = reference.replace('/', '__').replace(' ', '_')
            shutil.copyfile(source, destination / name)
            index[reference] = {'url': '/static/evidence/' + name,
                                'label': source.name, 'captured_at': captured,
                                'sha256': hashlib.sha256((destination / name).read_bytes()).hexdigest()}
            continue
        print(f'Skipped ({reason}): {reference}')
    (output / 'source_index.js').write_text('window.BOARD_SOURCES = ' + json.dumps(index) + ';\n')
    (output / 'evidence_manifest.json').write_text(json.dumps(
        {'captured_at': captured, 'scope': 'Published files, not underlying scientific inputs',
         'files': index}, indent=2) + '\n')
    print(f'Packaged {len(index)} evidence snapshots; generated files remain untracked.')
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--board', type=Path, help='JSON saved from GET /api/export')
    args = parser.parse_args()
    app = Path(__file__).resolve().parent
    package(app.parent, app, app / 'static', args.board)


if __name__ == '__main__':
    main()
