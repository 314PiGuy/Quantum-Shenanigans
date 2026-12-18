
from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterable, Sequence
from pathlib import Path

import basis_set_exchange as bse
import numpy as np
from pyscf import gto
from pyscf.data import elements
from scipy.interpolate import CubicSpline

LOGGER = logging.getLogger(__name__)

# (L, exponents, contraction coefficients)
ContractedShell = tuple[int, list[float], list[float]]
ElementBasis = dict[int, list[ContractedShell]]


def parse_bse(element: dict) -> list[ContractedShell]:
    '''bse to pyscf format'''
    parsed: list[ContractedShell] = []

    for shell in element['electron_shells']:
        AM = [int(value) for value in shell['angular_momentum']] #[L]
        exponents = [float(value) for value in shell['exponents']]
        contractions = shell['coefficients']

        if len(AM) == 1:
            for coefficients in contractions:
                parsed.append(
                    (
                        AM[0],
                        exponents,
                        [float(value) for value in coefficients],
                    )
                )
        elif len(AM) == len(contractions):
            # sometimes uses shared gaussian exponents 
            for angular_momentum, coefficients in zip(
                AM, contractions, strict=True
            ):
                parsed.append(
                    (
                        angular_momentum,
                        exponents,
                        [float(value) for value in coefficients],
                    )
                )
        else:
            raise ValueError(
                'Smth broke:'
                f'AM={AM},'
                f'contractions={contractions}'
            )

    return parsed


def valence(
    atomic_numbers: Iterable[int],
    *,
    basis: str = '6-31g', # Core orbitals have 6 Gaussians and valence is split into an inner and outer part (to expand or contract) with inner having 3 Gaussians and outer having 1 Gaussian. 
    n_shells: int = 4,
) -> ElementBasis:
    '''get n contractions around the valence of an electron (extract just the last n in list)
    keeps contractions and not shells and pads with coeff 0 contractions'''
    
    if n_shells < 1:
        raise ValueError('n_shells must be positive')

    requested = sorted({int(z) for z in atomic_numbers})
    if not requested or requested[0] < 1:
        raise ValueError('atomic_numbers must contain positive atomic numbers')

    element_basis: ElementBasis = {}
    for atomic_number in requested:
        try:
            basis_json = bse.get_basis(
                basis,
                elements=[atomic_number],
                fmt='json',
            )
            element = json.loads(basis_json)['elements'][str(atomic_number)]
        except Exception as exc:
            raise ValueError(
                f'Could not load {basis!r} for Z={atomic_number}'
            ) from exc

        shells = parse_bse(element)[-n_shells:]
        # pad
        shells.extend([(0, [1.0], [0.0])] * (n_shells - len(shells)))
        shells.sort(key=lambda shell: shell[0])

        unsupported = sorted(
            {
                angular_momentum
                for angular_momentum, _, _ in shells
                if angular_momentum > 2
            }
        )
        if unsupported:
            raise ValueError(
                'f in the chat (shell)'
                f'mapping; Z={atomic_number} contains l={unsupported}'
            )

        element_basis[atomic_number] = shells

    return element_basis


def format_pyscf_basis(shells: Sequence[ContractedShell]) -> list[list]:
    '''formatting whatever'''
    return [
        [angular_momentum]
        + [
            [exponent, coefficient]
            for exponent, coefficient in zip(
                exponents, coefficients, strict=True
            )
        ]
        for angular_momentum, exponents, coefficients in shells
    ]


def pyscf_mol(
    id_a: int,
    id_b: int,
    dist: float,
    shells_a: Sequence[ContractedShell],
    shells_b: Sequence[ContractedShell],
) -> gto.Mole:
    '''PySCF molecule for 2 center integrals'''
    
    if dist <= 0.0:
        raise ValueError('neg dist')

    symbol_a = elements.ELEMENTS[id_a]
    symbol_b = elements.ELEMENTS[id_b]
    label_a = f'{symbol_a}1'
    label_b = f'{symbol_b}2'

    molecule = gto.Mole()
    molecule.atom = [[label_a, (0.0, 0.0, 0.0)], [label_b, (0.0, 0.0, dist)]]
    molecule.unit = 'Angstrom'
    molecule.basis = {
        label_a: format_pyscf_basis(shells_a),
        label_b: format_pyscf_basis(shells_b),
    }
    molecule.charge = 0
    molecule.spin = (id_a + id_b) % 2
    molecule.cart = False #sh not cartesian
    molecule.build(verbose=0)
    return molecule


def component_map(angular_momentum: int, channel: int) -> int | None:
    '''PySCF mapping of the m orientation for sigma pi delta bond for each l'''
    
    # z axis passes through both atoms
    offsets = {
        0: (0,), # l=0, there is just one m and its sigma
        1: (2, 0), # l=1, 2 corresponds to pz which is sigma and 0 or 1 are both pi, just choose 0
        2: (2, 3, 4), # l=3, just like above choose one of the m for each type
    }
    components = offsets.get(angular_momentum, ())
    return components[channel] if channel < len(components) else None


def integrate(
    id_a: int,
    id_b: int,
    dist: float,
    shells_a: Sequence[ContractedShell],
    shells_b: Sequence[ContractedShell],
    *,
    include_overlap: bool = False,
) -> dict[str, np.ndarray]:
    '''Compute integrals for the pair (z aligned) and a given dist'''
    
    # PySCF normalizes contractions. Keep zero padding out of its basis.
    active_a = [index for index, (_, _, coeffs) in enumerate(shells_a) if any(coeffs)]
    active_b = [index for index, (_, _, coeffs) in enumerate(shells_b) if any(coeffs)]
    molecule = pyscf_mol(
        id_a,
        id_b,
        dist,
        [shells_a[index] for index in active_a],
        [shells_b[index] for index in active_b],
    )

    core = molecule.intor('int1e_kin') + molecule.intor('int1e_nuc') # kinetic energy of electrons + interactions between nuclei and electron clouds
    repulsion = molecule.intor('int2e') # electron electron repulsion
    overlap = molecule.intor('int1e_ovlp') if include_overlap else None # exchange forces

    n_shells_a = len(shells_a)
    n_shells_b = len(shells_b)
    values = {
        'H': np.zeros((n_shells_a, n_shells_b, 3), dtype=np.float64),
        'J': np.zeros((n_shells_a, n_shells_b, 3), dtype=np.float64),
    }
    if include_overlap:
        values['S'] = np.zeros(
            (n_shells_a, n_shells_b, 3), dtype=np.float64
        )

    ao_loc = molecule.ao_loc_nr()
    molecule_shells_a = [
        shell for shell in range(molecule.nbas) if molecule.bas_atom(shell) == 0
    ]
    molecule_shells_b = [
        shell for shell in range(molecule.nbas) if molecule.bas_atom(shell) == 1
    ]
    if len(molecule_shells_a) != len(active_a) or len(molecule_shells_b) != len(active_b):
        raise RuntimeError('PySCF shell counts differ from the active basis')

    for index_a, molecule_shell_a in zip(active_a, molecule_shells_a, strict=True):
        AM_a = molecule.bas_angular(molecule_shell_a)
        ao_start_a = ao_loc[molecule_shell_a]

        # the returned intor matrices have values for each pairing of AOs from a and b. This uses the mapping to pick out the right AOs to use.
        for index_b, molecule_shell_b in zip(active_b, molecule_shells_b, strict=True):
            AM_b = molecule.bas_angular(molecule_shell_b)
            ao_start_b = ao_loc[molecule_shell_b]

            for channel in range(min(AM_a, AM_b, 2) + 1):
                offset_a = component_map(
                    AM_a, channel
                )
                offset_b = component_map(
                    AM_b, channel
                )
                if offset_a is None or offset_b is None:
                    continue

                # indexes are for shells/suborbitals (n & l) and channels for sigma pi delta 
                ao_a = ao_start_a + offset_a
                ao_b = ao_start_b + offset_b
                values['H'][index_a, index_b, channel] = core[ao_a, ao_b]
                values['J'][index_a, index_b, channel] = repulsion[
                    ao_a, ao_a, ao_b, ao_b
                ]
                if overlap is not None:
                    values['S'][index_a, index_b, channel] = overlap[ao_a, ao_b]

    return values


def fit_splines(
    dist_grid: np.ndarray,
    samples: np.ndarray,
) -> np.ndarray:
    '''SciPy cubic splines and move transpose some columns'''
    spline = CubicSpline(dist_grid, samples, axis=0)
    # SciPy: [degree, interval, shell_a, shell_b, channel]
    # Table: [shell_a, shell_b, channel, interval, degree]
    return spline.c.transpose(2, 3, 4, 1, 0).astype(np.float32)


def build_table(
    atomic_numbers: Iterable[int] = (1, 6, 7, 8),
    *,
    basis: str = '6-31g',
    n_shells: int = 4,
    r_min: float = 0.5,
    r_max: float = 5.0,
    n_points: int = 120,
    max_atomic: int | None = None,
    include_overlap: bool = False,
    output_path: str | Path = 'splines.npy',
) -> Path:
    '''(╯°□°)╯︵ ┻━┻
    
    Table of spline coeffs to get integral values almost on the fly for any elements and distance
    '''
    
    atomic_numbers = tuple(sorted({int(z) for z in atomic_numbers}))
    if r_min <= 0.0 or r_max <= r_min:
        raise ValueError('Require 0 < r_min < r_max')
    if n_points < 4:
        raise ValueError('need more points')

    largest_element = max(atomic_numbers)
    if max_atomic is None:
        max_atomic = largest_element
    if max_atomic < largest_element:
        raise ValueError('max_atomic cannot be smaller than an included element')

    element_basis = valence(
        atomic_numbers,
        basis=basis,
        n_shells=n_shells,
    )

    # set of dist points to sample
    dist_grid = np.linspace(r_min, r_max, n_points, dtype=np.float64)
    interval_count = n_points - 1
    table_shape = (
        max_atomic + 1,
        max_atomic + 1,
        n_shells,
        n_shells,
        3,
        interval_count,
        4,
    )
    field_names = ['H', 'J'] + (['S'] if include_overlap else [])
    coefficient_tables = {
        field: np.zeros(table_shape, dtype=np.float32) for field in field_names
    }

    total_pairs = len(atomic_numbers) ** 2
    pair_number = 0
    for id_a in atomic_numbers:
        for id_b in atomic_numbers:
            pair_number += 1
            LOGGER.info(
                'Sampling pair %d/%d: Z=%d -> Z=%d',
                pair_number,
                total_pairs,
                id_a,
                id_b,
            )
            samples = {
                field: np.empty(
                    (n_points, n_shells, n_shells, 3), dtype=np.float64
                )
                for field in field_names
            }

            for dist_index, dist in enumerate(dist_grid):
                pair_values = integrate(
                    id_a,
                    id_b,
                    float(dist),
                    element_basis[id_a],
                    element_basis[id_b],
                    include_overlap=include_overlap,
                )
                for field in field_names:
                    samples[field][dist_index] = pair_values[field]

            for field in field_names:
                coefficient_tables[field][id_a, id_b] = (
                    fit_splines(dist_grid, samples[field])
                )

    output_path = Path(output_path)
    if output_path.suffix != '.npy':
        output_path = Path(f'{output_path}.npy')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        'format_version': 2,
        'basis': basis,
        'elements': np.asarray(atomic_numbers, dtype=np.int64),
        'n_shells': n_shells,
        'k_choose': n_shells,
        'r_min': float(r_min),
        'r_max': float(r_max),
        'dr': float(dist_grid[1] - dist_grid[0]),
        'channel_labels': np.asarray(['sigma', 'pi', 'delta']),
    }
    payload.update({f'{field}_coeffs': table for field, table in coefficient_tables.items()})
    np.save(output_path, payload, allow_pickle=True)

    size_mib = output_path.stat().st_size / (1024**2)
    LOGGER.info('Wrote %s (%.1f MiB)', output_path, size_mib)
    return output_path


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--elements', nargs='+', type=int, default=[1, 6, 7, 8])
    parser.add_argument('--basis', default='6-31g')
    parser.add_argument('--shell-count', type=int, default=4)
    parser.add_argument('--r-min', type=float, default=0.5)
    parser.add_argument('--r-max', type=float, default=5.0)
    parser.add_argument('--num-points', type=int, default=120)
    parser.add_argument(
        '--max-atomic-number',
        type=int,
        default=None,
        help='Dense table axis size; defaults to the largest requested element.',
    )
    parser.add_argument('--include-overlap', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    return parser


def main() -> None:
    args = _build_argument_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    build_table(
        args.elements,
        basis=args.basis,
        n_shells=args.shell_count,
        r_min=args.r_min,
        r_max=args.r_max,
        n_points=args.num_points,
        max_atomic=args.max_atomic_number,
        include_overlap=args.include_overlap,
        output_path=args.output,
    )


if __name__ == '__main__':
    main()
