# creates: benchmark.csv, systems.csv, score.png
# creates: H2-0.xyz
# creates: pw-perf-index.svg, lcao-perf-index.svg, fd-perf-index.svg
import json
from datetime import date
from pathlib import Path

from ase.geometry.cell import cell_to_cellpar
from gpaw.benchmark.performance_index import PARAMS, REFERENCES, NAMES
from gpaw.benchmark.systems import systems
from gpaw.calcinfo import get_calculation_info
from gpaw.doctools.makebadge import makebadge, getcolor


def tables(data) -> None:
    day, score, results = data
    lines = ['name, dt1 [sec], iter1, dt2 [sec], iter2, memory [Gbytes]']
    for name in NAMES:
        if name not in results:
            continue
        e1, t1, i1, m1, e2, t2, i2, m2 = results[name]
        lines.append(
            f'{name:12}, '
            f'{t1:6.1f}, {i1:3}, '
            f'{t2:6.1f}, {i2:3}, '
            f'{m2 * 1e-9:.2f}')
    Path('benchmark.csv').write_text('\n'.join(lines) + '\n')

    lines = [
        'name, cores, IBZ, bands, '
        'a [Å], b [Å], c [Å], '
        'A [°], B [°], C [°]']
    for name in NAMES:
        e, de, t1, t2, cores = REFERENCES[name]
        atoms = systems[name]()
        atoms.info.clear()  # remove adsorbate-info (which xyz does not like)
        atoms.write(f'{name}.xyz')
        info = get_calculation_info(atoms, **PARAMS)
        a, b, c, A, B, C = cell_to_cellpar(atoms.cell)
        lines.append(
            f':download:`{name} <{name}.xyz>`, {cores}, '
            f'{len(info.ibz)}, {info.nbands}, '
            f'{a:.1f}, {b:.1f}, {c:.1f}, '
            f'{A:.1f}, {B:.1f}, {C:.1f}')
    Path('systems.csv').write_text('\n'.join(lines) + '\n')


def plot_score(data) -> None:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5))
    for mode, scores in data.items():
        if mode == 'PW':
            scores = scores[1:]
        X = []
        Y = []
        for day, score in scores:
            X.append(date(*day))
            Y.append(score)
        ax.plot(X, Y, 'o-', label=mode)
    ax.axhline(100.0, ls=':', color='black', label='PW (gpaw-25.7.0)')
    ax.legend()
    ax.set_xlabel('date')
    ax.set_ylabel('score')
    plt.tight_layout()
    plt.savefig('score.png')


def badges(data):
    for mode, scores in data.items():
        s1, s2 = (score for day, score in scores[-2:])
        change = (s2 - s1) / s1 * 100
        score = f'{s2:.1f} ({change:+.1f}%)'
        print(change, getcolor(80 + change * 10), 80 + change * 10)
        svg = makebadge(
            f'{mode}-perf-index',
            score,
            getcolor(80 + change * 10))
        Path(f'{mode.lower()}-perf-index.svg').write_text(svg)


def main(data):
    plot_score(data['scores'])
    tables(data['latest']['PW'])
    badges(data['scores'])


if 1:  # __name__ == '__main__':
    data = json.loads(Path('benchmarks.json').read_text())
    main(data)
