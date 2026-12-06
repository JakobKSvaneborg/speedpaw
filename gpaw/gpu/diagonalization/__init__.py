from __future__ import annotations

# Tight coupling with matrix.py... so need to be careful with circular imports
from typing import TYPE_CHECKING

from gpaw.cgpaw.gpu import magma
from gpaw.gpu import cupy_is_fake, device_count, is_hip
from gpaw.gpu.diagonalization.diagonalizer import (CPUPYDiagonalizer,
                                                   CuPyDiagonalizer,
                                                   DiagonalizerOptions,
                                                   GPUDiagonalizer)
from gpaw.gpu.diagonalization.magma_diagonalizer import MagmaDiagonalizer

if TYPE_CHECKING:
    from gpaw.core.matrix import Matrix


_NVIDIA_GPU_EIGH_MIN_M = 128
_CPUPY_DIAGONALIZER = CPUPYDiagonalizer()
_CUPY_DIAGONALIZER: CuPyDiagonalizer | None = None
_MAGMA_DIAGONALIZER: MagmaDiagonalizer | None = None


def suggest_diagonalizer(matrix: Matrix) -> tuple[GPUDiagonalizer,
                                                  DiagonalizerOptions]:
    """Attempts to choose a good GPU diagonalizer backend and options for the
    given matrix.
    """
    global _CUPY_DIAGONALIZER, _MAGMA_DIAGONALIZER

    matrix_size = matrix.shape[0]
    options = DiagonalizerOptions()

    if cupy_is_fake:
        return _CPUPY_DIAGONALIZER, options

    if not is_hip:
        # NVIDIA GPU. CuPy calls cuSolver which avoids D2H/H2D round-trips
        if matrix_size < _NVIDIA_GPU_EIGH_MIN_M:
            return _CPUPY_DIAGONALIZER, options
        if _CUPY_DIAGONALIZER is None:
            _CUPY_DIAGONALIZER = CuPyDiagonalizer()
        return _CUPY_DIAGONALIZER, options

    # AMD GPU. Prefer CPU for small matrices, MAGMA for larger ones
    if matrix_size < 400:
        return _CPUPY_DIAGONALIZER, options

    if magma.is_available():
        if device_count > 1:
            # Multi-gpu can be faster for large matrices.
            # The following does some rudimentary GPU count selection.
            # TODO: improve this when we have more benchmarks

            # Tested for N <= 24k
            if matrix_size > 16000:
                options.gpus_per_process = min(device_count, 4)
            elif matrix_size > 10000:
                options.gpus_per_process = min(device_count, 3)
            elif matrix_size > 5000:
                options.gpus_per_process = min(device_count, 2)
            else:
                options.gpus_per_process = 1

        if _MAGMA_DIAGONALIZER is None:
            _MAGMA_DIAGONALIZER = MagmaDiagonalizer()
        return _MAGMA_DIAGONALIZER, options

    else:
        # No MAGMA on AMD, just use the CPU
        return _CPUPY_DIAGONALIZER, options
