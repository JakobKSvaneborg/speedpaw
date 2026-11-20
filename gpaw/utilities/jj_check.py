import sys
from pathlib import Path

PARENTHESIS = tuple(')]}')


def check(path: Path) -> int:
    """Check for trailing commas and hanging end-parenthesis."""
    lines = path.read_text().splitlines()
    bad = []
    for n, line in enumerate(lines, start=1):
        if line.endswith(',') and lines[n].strip().startswith(PARENTHESIS):
            bad.append(n)
        elif line and line.strip() in PARENTHESIS:
            bad.append(n)
    if bad:
        print(f'{path}:{",".join(f"{b}" for b in bad)}')
    return len(bad)


if __name__ == '__main__':
    if len(sys.argv) == 1:
        paths = Path().glob('**/*.py')
    else:
        paths = (Path(arg) for arg in sys.argv[1:])
    nbad = sum(check(path) for path in paths)
    raise SystemExit(nbad)
