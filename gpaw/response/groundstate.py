from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
import numbers
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Union

import numpy as np
from ase.units import Bohr, Ha

import gpaw.mpi as mpi
from gpaw.ibz2bz import IBZ2BZMaps
from gpaw.new.ase_interface import ASECalculator as NewGPAW
from gpaw.old.calculator import GPAW as OldGPAW
from gpaw.old.projections import Projections
from gpaw.response.paw import LeanPAWDataset
from gpaw.utilities.gpts import pw_ecut_from_lcao_grid
from gpaw.utilities.partition import AtomPartition

if TYPE_CHECKING:
    from gpaw.setup import LeanSetup, Setups


class PAWDatasetCollection:
    def __init__(self, setups: Setups):
        by_species = {}
        by_atom = []
        id_by_atom = []

        for atom_id, setup in enumerate(setups):
            species_id = setups.id_a[atom_id]
            if species_id not in by_species:
                by_species[species_id] = ResponsePAWDataset(setup)
            by_atom.append(by_species[species_id])
            id_by_atom.append(species_id)

        self.by_species = by_species
        self.by_atom = by_atom
        self.id_by_atom = id_by_atom

    @property
    def includes_hubbard_corrections(self):
        for setup in self.by_atom:
            if setup.hubbard_u is not None:
                return True
        return False


GPAWCalculator = Union[OldGPAW, NewGPAW]
GPWFilename = Union[Path, str]
ResponseGroundStateAdaptable = Union['ResponseGroundStateAdapter',
                                     GPAWCalculator,
                                     GPWFilename]


class _LazyMatrixMeta:
    """Lightweight metadata stand-in for Projections.matrix."""

    def __init__(self, shape: tuple[int, int], dtype, lazy_array=None):
        self.shape = shape
        self.dtype = np.dtype(dtype)
        self._lazy_array = lazy_array

    @property
    def array(self):
        return np.asarray(self._lazy_array).reshape(self.shape)


class _LazyProjectionsStore:
    """Bounded-LRU lazy reader for PAW projections stored in a .gpw file."""

    def __init__(self, gpw, max_entries: int = 8,
                 max_bytes: int = 64 * 1024 * 1024):
        self._gpw = str(gpw)
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._reader = None
        self._cache: OrderedDict[tuple[int, ...], np.ndarray] = OrderedDict()
        self._cached_bytes = 0

    def _ensure_reader(self):
        if self._reader is None:
            from ase.io.ulm import Reader
            self._reader = Reader(self._gpw)
        return self._reader

    def get_array(self, index: tuple[int, ...],
                  myshape: tuple[int, ...], dtype) -> np.ndarray:
        arr = self._cache.get(index)
        if arr is not None:
            self._cache.move_to_end(index)
            return arr

        reader = self._ensure_reader()
        proxy = reader.wave_functions.proxy('projections', *index)
        arr = np.asarray(proxy[:], dtype=dtype).reshape(myshape)

        nbytes = arr.nbytes
        while self._cache and (
                len(self._cache) >= self._max_entries
                or self._cached_bytes + nbytes > self._max_bytes):
            _, evicted = self._cache.popitem(last=False)
            self._cached_bytes -= evicted.nbytes
        if nbytes <= self._max_bytes:
            self._cache[index] = arr
            self._cached_bytes += nbytes
        return arr

    @staticmethod
    def _read_axis0(proxy, item0, myshape: tuple[int, ...], dtype):
        nbands = myshape[0]
        if isinstance(item0, numbers.Integral):
            idx = int(item0)
            if idx < 0:
                idx += nbands
            if idx < 0 or idx >= nbands:
                raise IndexError(
                    f'index {item0} is out of bounds for axis 0 '
                    f'with size {nbands}')
            return np.asarray(proxy[idx], dtype=dtype).reshape(
                myshape[1:]).copy()
        if isinstance(item0, slice):
            start, stop, step = item0.indices(nbands)
            if step == 1:
                if stop <= start:
                    return np.empty((0, *myshape[1:]), dtype=dtype)
                return np.asarray(proxy[start:stop], dtype=dtype).reshape(
                    (stop - start, *myshape[1:])).copy()
            return None
        if (isinstance(item0, np.ndarray) and item0.ndim == 1
                and np.issubdtype(item0.dtype, np.integer)):
            if len(item0) == 0:
                return np.empty((0, *myshape[1:]), dtype=dtype)
            idx0 = np.where(item0 < 0, item0 + nbands, item0)
            if np.any((idx0 < 0) | (idx0 >= nbands)):
                raise IndexError(
                    f'index out of bounds for axis 0 with size {nbands}')
            if len(idx0) == 1 or np.all(np.diff(idx0) == 1):
                start = int(idx0[0])
                stop = int(idx0[-1]) + 1
                return np.asarray(proxy[start:stop], dtype=dtype).reshape(
                    (stop - start, *myshape[1:])).copy()
        return None

    def read_slice(self, index: tuple[int, ...], item,
                   myshape: tuple[int, ...], dtype) -> np.ndarray:
        arr = self._cache.get(index)
        if arr is not None:
            self._cache.move_to_end(index)
            return arr[item]

        k_bytes = int(np.prod(myshape)) * np.dtype(dtype).itemsize
        if k_bytes > self._max_bytes // 2:
            if isinstance(item, tuple):
                if len(item) >= 1 and not isinstance(item[0], type(Ellipsis)):
                    reader = self._ensure_reader()
                    proxy = reader.wave_functions.proxy('projections', *index)
                    sub = self._read_axis0(proxy, item[0], myshape, dtype)
                    if sub is not None:
                        rest = item[1:]
                        if not rest:
                            return sub
                        if isinstance(item[0], numbers.Integral):
                            val = sub[rest]
                            return (val.copy() if isinstance(val, np.ndarray)
                                    else val)
                        basic_types = (slice, type(Ellipsis), type(None),
                                       numbers.Integral)
                        if isinstance(item[0], slice) or all(
                                isinstance(r, basic_types) for r in rest):
                            return np.ascontiguousarray(
                                sub[(slice(None), *rest)]).copy()
            else:
                reader = self._ensure_reader()
                proxy = reader.wave_functions.proxy('projections', *index)
                sub = self._read_axis0(proxy, item, myshape, dtype)
                if sub is not None:
                    return sub

        arr = self.get_array(index, myshape, dtype)
        res = arr[item]
        if (index not in self._cache and isinstance(res, np.ndarray)
                and res.base is not None):
            return res.copy()
        return res

    def close(self):
        self._cache.clear()
        self._cached_bytes = 0
        if self._reader is not None:
            self._reader.close()
            self._reader = None

    def __del__(self):
        self.close()


class _LazyProjectionsArray:
    """Array-like view over lazy PAW projections for one (s, k)."""

    def __init__(self, store: _LazyProjectionsStore, index: tuple[int, ...],
                 shape: tuple[int, ...], dtype):
        self._store = store
        self._index = index
        self.shape = shape
        self.dtype = np.dtype(dtype)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, item):
        return self._store.read_slice(
            self._index, item, self.shape, self.dtype)

    def __array__(self, dtype=None, copy=None):
        arr = self._store.get_array(self._index, self.shape, self.dtype)
        return arr if dtype is None else arr.astype(dtype)


class _LazyProjections(Mapping):
    """Lazy drop-in replacement for gpaw.old.projections.Projections."""

    def __init__(self, nbands: int, nproj_a, atom_partition: AtomPartition,
                 *, collinear: bool, spin: int, dtype,
                 store: _LazyProjectionsStore, index: tuple[int, ...]):
        self.bcomm = mpi.serial_comm
        self.bdist = (mpi.serial_comm, 1, 1)
        self.nproj_a = np.asarray(nproj_a)
        self.atom_partition = atom_partition
        self.collinear = collinear
        self.spin = spin
        self.nbands = nbands

        self.indices = []
        self.map = {}
        I1 = 0
        for a in self.atom_partition.my_indices:
            ni = self.nproj_a[a]
            I2 = I1 + ni
            self.indices.append((a, I1, I2))
            self.map[a] = (I1, I2)
            I1 = I2
        if not collinear:
            I1 *= 2

        if collinear:
            self.myshape = (nbands, I1)
        else:
            self.myshape = (nbands, 2, I1 // 2)
        self._store = store
        self._index = index
        self.array = _LazyProjectionsArray(store, index, self.myshape, dtype)
        self.matrix = _LazyMatrixMeta((nbands, I1), dtype, self.array)

    def new(self, bcomm='inherit', nbands=None, atom_partition=None):
        if bcomm == 'inherit':
            bdist = self.bdist
            return Projections(
                nbands if nbands is not None else self.nbands,
                self.nproj_a,
                self.atom_partition if atom_partition is None
                else atom_partition,
                collinear=self.collinear,
                spin=self.spin,
                dtype=self.matrix.dtype,
                bdist=bdist)
        elif bcomm is None:
            bcomm = mpi.serial_comm
        return Projections(
            nbands if nbands is not None else self.nbands,
            self.nproj_a,
            self.atom_partition if atom_partition is None else atom_partition,
            bcomm, self.collinear, self.spin, self.matrix.dtype)

    def _materialize_projections(self) -> Projections:
        data = np.asarray(self.array).copy()
        return Projections(
            self.nbands, self.nproj_a, self.atom_partition,
            self.bcomm, self.collinear, self.spin,
            self.matrix.dtype, data)

    def broadcast(self) -> Projections:
        return self._materialize_projections().broadcast()

    def collect(self):
        if self.bcomm.size == 1 and self.atom_partition.comm.size == 1:
            return self.matrix.array
        return self._materialize_projections().collect()

    def toarraydict(self):
        return self._materialize_projections().toarraydict()

    def redist(self, atom_partition) -> Projections:
        return self._materialize_projections().redist(atom_partition)

    def as_dict_on_master(self, n1: int, n2: int):
        if self.bcomm.size == 1 and self.atom_partition.comm.size == 1:
            start, stop, _ = slice(n1, n2).indices(self.nbands)
            n_slice = max(0, stop - start)
            P_nI = np.asarray(self.array[start:stop]).reshape(
                (n_slice, self.matrix.shape[1]))
            I1 = 0
            P_ani = {}
            for a, ni in enumerate(self.nproj_a):
                I2 = I1 + ni
                P_ani[a] = P_nI[:, I1:I2]
                I1 = I2
            return P_ani
        return self._materialize_projections().as_dict_on_master(n1, n2)

    def view(self, n1: int, n2: int) -> Projections:
        data = self.array[n1:n2]
        return Projections(
            n2 - n1, self.nproj_a, self.atom_partition,
            self.bcomm, self.collinear, self.spin,
            self.matrix.dtype, data)

    def __getitem__(self, a):
        I1, I2 = self.map[a]
        return self.array[..., I1:I2]

    def __iter__(self):
        return iter(self.map)

    def __len__(self):
        return len(self.map)


class _LazyKPT:
    """Lightweight KPT proxy exposing lazy projections and P_ani."""

    def __init__(self, kpt, projections: _LazyProjections):
        self._kpt = kpt
        self.projections = projections

    @property
    def P_ani(self):
        arr = np.asarray(self.projections.array)
        return {a: arr[..., I1:I2] for a, I1, I2 in self.projections.indices}

    def __getattr__(self, name):
        return getattr(self._kpt, name)


def _should_defer_projections(gpw, lazy: bool) -> bool:
    from ase.io.ulm import Reader
    try:
        reader = Reader(str(gpw))
    except Exception:
        return False
    try:
        if 'wave_functions' not in reader:
            return False
        wfs = reader.wave_functions
        if 'projections' not in wfs:
            return False
        mode = 'fd'
        if 'parameters' in reader:
            params = reader.parameters.asdict()
            m = params.get('mode', 'fd')
            mode = m.get('name', 'fd') if isinstance(m, dict) else (m or 'fd')
        if mode == 'lcao':
            return False
        if lazy:
            return True
        proxy = wfs.proxy('projections')
        proj_bytes = int(np.prod(proxy.shape)) * np.dtype(proxy.dtype).itemsize
        return proj_bytes > 16 * 1024 * 1024
    finally:
        reader.close()


class _DeferredAtomArrays:
    """Placeholder preventing eager integration during lazy .gpw reads."""

    @property
    def layout(self):
        raise RuntimeError('Projections are deferred for lazy loading')


class _LazyWaveFunctionsReader:
    """Proxy for reader.wave_functions that streams `indices` per k-point."""

    def __init__(self, wf_reader):
        self._wf = wf_reader

    @property
    def indices(self):
        return self._wf.proxy('indices')

    def __contains__(self, key):
        return key in self._wf

    def __getattr__(self, name):
        return getattr(self._wf, name)


class _LazyGPWReaderProxy:
    """Proxy for ASE ULM Reader exposing _LazyWaveFunctionsReader."""

    def __init__(self, reader):
        self._reader = reader

    @property
    def wave_functions(self):
        return _LazyWaveFunctionsReader(self._reader.wave_functions)

    def __contains__(self, key):
        return key in self._reader

    def __getattr__(self, name):
        return getattr(self._reader, name)


@contextmanager
def _lazy_gpw_indices():
    """Stream reader.wave_functions.indices per k-point during .gpw read."""
    from gpaw.new.pw.builder import PWDFTComponentsBuilder
    from gpaw.old.wavefunctions.pw import PWWaveFunctions

    orig_new_pw = PWDFTComponentsBuilder.read_ibz_wave_functions
    orig_old_pw = PWWaveFunctions.read

    def _new_pw_read_lazy(self, reader):
        return orig_new_pw(self, _LazyGPWReaderProxy(reader))

    def _old_pw_read_lazy(self, reader):
        return orig_old_pw(self, _LazyGPWReaderProxy(reader))

    PWDFTComponentsBuilder.read_ibz_wave_functions = _new_pw_read_lazy
    PWWaveFunctions.read = _old_pw_read_lazy
    try:
        yield
    finally:
        PWDFTComponentsBuilder.read_ibz_wave_functions = orig_new_pw
        PWWaveFunctions.read = orig_old_pw


@contextmanager
def _defer_gpw_projections():
    from gpaw.new.builder import DFTComponentsBuilder
    from gpaw.old.wavefunctions.base import WaveFunctions

    orig_new = DFTComponentsBuilder.read_wavefunction_values
    orig_old = WaveFunctions.read_projections

    def _new_read_values_lazy(self, reader, ibzwfs):
        ha = reader.ha
        eig_proxy = reader.wave_functions.proxy('eigenvalues')
        occ_proxy = reader.wave_functions.proxy('occupations')
        for wfs in ibzwfs:
            index = (wfs.spin, wfs.k) if self.ncomponents < 4 else (wfs.k,)
            wfs.eig_n = np.asarray(eig_proxy.proxy(*index)[:]) / ha
            wfs._occ_n = np.asarray(occ_proxy.proxy(*index)[:])
            wfs._P_ani = _DeferredAtomArrays()
        try:
            ibzwfs.fermi_levels = reader.wave_functions.fermi_levels / ha
        except AttributeError:
            ibzwfs.fermi_levels = np.array(
                [reader.occupations.fermilevel / ha])

    def _old_read_proj_noop(self, reader):
        return None

    DFTComponentsBuilder.read_wavefunction_values = _new_read_values_lazy
    WaveFunctions.read_projections = _old_read_proj_noop
    try:
        yield
    finally:
        DFTComponentsBuilder.read_wavefunction_values = orig_new
        WaveFunctions.read_projections = orig_old


class ResponseGroundStateAdapter:
    def __init__(self, calc: GPAWCalculator, lazy=False):
        self.gs_info = ''

        if calc.old and calc.wfs.mode == 'lcao':
            calc.initialize_positions()
            for kpt in calc.wfs.kpt_u:
                assert kpt.C_nM is not None
            ecut = pw_ecut_from_lcao_grid(calc.wfs.gd)
            calc.wfs.planewavefy(ecut=ecut / Ha, lazy=lazy)
            assert calc.wfs.pd is not None
            self.gs_info = f'Converting from LCAO to PW: ecut={ecut:.3f} eV'

        wfs = calc.wfs  # wavefunction object from gpaw.old.wavefunctions
        self._wfs = wfs

        self.atoms = calc.atoms
        self.kd = wfs.kd  # KPointDescriptor object
        self.world = calc.world  # _Communicator object from gpaw.mpi

        # GridDescriptor from gpaw.old.grid_descriptor.
        # Describes a grid in real space
        self.gd = wfs.gd

        # Also a GridDescriptor, with a finer grid...
        self.finegd = calc.density.finegd
        self.bd = wfs.bd  # BandDescriptor from gpaw.old.band_descriptor
        self.nspins = wfs.nspins  # number of spins: int
        self.dtype = wfs.dtype  # data type of wavefunctions, real or complex

        self.spos_ac = calc.spos_ac  # scaled position vector: np.ndarray

        self.kpt_u = wfs.kpt_u  # list of Kpoint from gpaw.old.kpoint

        self.fermi_level = wfs.fermi_level  # float
        self.atoms = calc.atoms  # ASE Atoms object
        self.pawdatasets = PAWDatasetCollection(calc.setups)

        self.pbc = self.atoms.pbc
        self.volume = self.gd.volume

        self.nvalence = int(round(wfs.nvalence))
        assert self.nvalence == wfs.nvalence

        self.nocc1, self.nocc2 = self.count_occupied_bands()

        self.ibz2bz = IBZ2BZMaps.from_calculator(calc)

        self._density = calc.density
        self._hamiltonian = calc.hamiltonian
        self._calc = calc

    @property
    def is_planewave(self):
        return self._wfs.mode == 'pw'

    @property
    def is_lcao(self):
        return self._wfs.mode == 'lcao'

    @staticmethod
    def from_input(
            gs: ResponseGroundStateAdaptable) -> ResponseGroundStateAdapter:
        if isinstance(gs, ResponseGroundStateAdapter):
            return gs
        elif isinstance(gs, (OldGPAW, NewGPAW)):
            return ResponseGroundStateAdapter(calc=gs)
        elif isinstance(gs, (Path, str)):  # GPWFilename
            return ResponseGroundStateAdapter.from_gpw_file(gpw=gs)
        raise ValueError('Expected ResponseGroundStateAdaptable, got', gs)

    @classmethod
    def from_gpw_file(cls, gpw, lazy=False) -> ResponseGroundStateAdapter:
        """Initiate the ground state adapter directly from a .gpw file."""
        from gpaw import GPAW, disable_dry_run
        assert Path(gpw).is_file()
        defer = _should_defer_projections(gpw, lazy)
        with disable_dry_run(), _lazy_gpw_indices():
            if defer:
                with _defer_gpw_projections():
                    calc = GPAW(gpw, communicator=mpi.serial_comm,
                                parallel={'gpu': False})
            else:
                calc = GPAW(gpw, communicator=mpi.serial_comm,
                            parallel={'gpu': False})
        gs = cls(calc, lazy=lazy)
        if defer:
            store = _LazyProjectionsStore(gpw)
            gs._lazy_proj_store = store
            nproj_a = [setup.ni for setup in calc.setups]
            atom_partition = AtomPartition(
                mpi.serial_comm, np.zeros(len(nproj_a), int))
            collinear = calc.wfs.collinear
            nbands = calc.wfs.bd.nbands
            dtype = calc.wfs.dtype
            wrapped = []
            for kpt in gs.kpt_u:
                index = (kpt.s, kpt.k) if collinear else (kpt.k,)
                spin = 0 if kpt.s is None else kpt.s
                lp = _LazyProjections(
                    nbands, nproj_a, atom_partition,
                    collinear=collinear, spin=spin, dtype=dtype,
                    store=store, index=index)
                kpt.projections = lp
                if not calc.old:
                    wrapped.append(_LazyKPT(kpt, lp))
            if not calc.old:
                gs.kpt_u = wrapped
                calc.wfs.__dict__['kpt_u'] = wrapped
        return gs

    @cached_property
    def kpt_ks(self):
        assert self.kd.comm.size == 1
        return [[self.kpt_u[k * self.nspins + s]
                 for s in range(self.nspins)]
                for k in range(self.kd.nibzkpts)]

    @property
    def pd(self):
        # This is an attribute error in FD/LCAO mode.
        # We need to abstract away "calc" in all places used by response
        # code, and that includes places that are also compatible with FD.
        return self._wfs.pd

    def is_parallelized(self):
        """Are we dealing with a parallel calculator?"""
        return self.world.size > 1

    @cached_property
    def global_pd(self):
        """Get a PWDescriptor that includes all k-points.

        In particular, this is necessary to allow all cores to be able to work
        on all k-points in the case where calc is parallelized over k-points,
        see gpaw.response.kspair
        """
        from gpaw.new.backwards_compatibility import LazyPWDescriptor

        assert self.gd.comm.size == 1
        pd = self.pd
        if (self.kd.comm.size == 1
                and getattr(pd, 'kd', None) is not None
                and pd.kd.comm.size == 1):
            return pd
        kd = self.kd.copy()  # global KPointDescriptor without a comm
        return LazyPWDescriptor(pd.ecut, self.gd,
                                dtype=pd.dtype,
                                kd=kd, fftwflags=pd.fftwflags,
                                gammacentered=pd.gammacentered)

    def get_occupations_width(self):
        # Ugly hack only used by pair.intraband_pair_density I think.
        # Actually: was copy-pasted in chi0 also.
        # More duplication can probably be eliminated around those.

        # Only works with Fermi-Dirac distribution
        occs = self._wfs.occupations
        assert occs.name in {'fermi-dirac', 'zero-width'}

        # No carriers when T=0
        width = getattr(occs, '_width', 0.0) / Ha
        return width

    @cached_property
    def cd(self):
        return CellDescriptor(self.gd.cell_cv, self.pbc)

    @property
    def nt_sR(self):
        # Used by localft and fxc_kernels
        return self._density.nt_sG

    @property
    def nt_sr(self):
        # Used by localft
        if self._density.nt_sg is None:
            self._density.interpolate_pseudo_density()
        return self._density.nt_sg

    @cached_property
    def n_sR(self):
        return self._density.get_all_electron_density(
            atoms=self.atoms, gridrefinement=1)[0]

    @cached_property
    def n_sr(self):
        return self._density.get_all_electron_density(
            atoms=self.atoms, gridrefinement=2)[0]

    @property
    def D_asp(self):
        # Used by fxc_kernels
        return self._density.D_asp

    def get_pseudo_density(self, gridrefinement=2):
        # Used by localft
        if gridrefinement == 1:
            return self.nt_sR, self.gd
        elif gridrefinement == 2:
            return self.nt_sr, self.finegd
        else:
            raise ValueError(f'Invalid gridrefinement {gridrefinement}')

    def get_all_electron_density(self, gridrefinement=2):
        # Used by fxc, fxc_kernels and localft
        if gridrefinement == 1:
            return self.n_sR, self.gd
        elif gridrefinement == 2:
            return self.n_sr, self.finegd
        else:
            raise ValueError(f'Invalid gridrefinement {gridrefinement}')

    # Things used by EXX.  This is getting pretty involved.
    #
    # EXX naughtily accesses the density object in order to
    # interpolate_pseudo_density() which is in principle mutable.

    def hacky_all_electron_density(self, **kwargs):
        # fxc likes to get all electron densities.  It calls
        # calc.get_all_electron_density() and so we wrap that here.
        # But it also collects to serial (bad), and it also zeropads
        # nonperiodic directions (probably WRONG!).
        #
        # Also this one returns in user units, whereas the calling
        # code actually wants internal units.  Very silly then.
        #
        # ALso, the calling code often wants the gd, which is not
        # returned, so it is redundantly reconstructed in multiple
        # places by refining the "right" number of times.
        n_g = self._calc.get_all_electron_density(**kwargs)
        n_g *= Bohr**3
        return n_g

    # Used by EXX.
    @property
    def hamiltonian(self):
        return self._hamiltonian

    # Used by EXX.
    @property
    def density(self):
        return self._density

    # Ugh SOC
    def soc_eigenstates(self, **kwargs):
        from gpaw.spinorbit import soc_eigenstates
        if getattr(self, '_lazy_proj_store', None) is not None:
            from gpaw import GPAW, disable_dry_run
            with disable_dry_run():
                calc = GPAW(self._lazy_proj_store._gpw,
                            communicator=self._calc.world,
                            parallel={'gpu': False})
            return soc_eigenstates(calc, **kwargs)
        return soc_eigenstates(self._calc, **kwargs)

    @property
    def xcname(self):
        return self.hamiltonian.xc.name

    def get_xc_difference(self, xc):
        # XXX used by gpaw/xc/tools.py
        return self._calc.get_xc_difference(xc)

    def get_wave_function_array(self, u, n):
        # XXX used by gpaw/xc/tools.py in a hacky way
        return self._wfs._get_wave_function_array(
            u, n, realspace=True)

    def pair_density_paw_corrections(self, qpd):
        from gpaw.response.paw import get_pair_density_paw_corrections
        return get_pair_density_paw_corrections(
            pawdatasets=self.pawdatasets, qpd=qpd, spos_ac=self.spos_ac,
            atomrotations=self.atomrotations)

    @mpi.parallel
    def matrix_element_paw_corrections(self, qpd, rshe_a, comm):
        from gpaw.response.paw import get_matrix_element_paw_corrections
        return get_matrix_element_paw_corrections(
            qpd, self.pawdatasets, rshe_a, self.spos_ac, comm=comm)

    def get_pos_av(self):
        # gd.cell_cv must always be the same as pd.gd.cell_cv, right??
        return np.dot(self.spos_ac, self.gd.cell_cv)

    def count_occupied_bands(self, ftol: float = 1e-6) -> tuple[int, int]:
        """Count the number of filled (nocc1) and nonempty bands (nocc2).

        ftol : float
            Threshold determining whether a band is completely filled
            (f > 1 - ftol) or completely empty (f < ftol).
        """
        # Count the number of occupied bands for this rank
        nocc1, nocc2 = self._count_occupied_bands(ftol=ftol)
        # Minimize/maximize over k-points
        nocc1 = self.kd.comm.min_scalar(nocc1)  # bands filled for all k
        nocc2 = self.kd.comm.max_scalar(nocc2)  # bands filled for any k
        # Sum over band distribution
        nocc1 = self.bd.comm.sum_scalar(nocc1)  # number of filled bands
        nocc2 = self.bd.comm.sum_scalar(nocc2)  # number of nonempty bands
        return int(nocc1), int(nocc2)

    def _count_occupied_bands(self, *, ftol: float) -> tuple[int, int]:
        nocc1 = 9999999  # number of completely filled bands
        nocc2 = 0  # number of nonempty bands
        for kpt in self.kpt_u:
            f_n = kpt.f_n / kpt.weight
            nocc1 = min((f_n > 1 - ftol).sum(), nocc1)
            nocc2 = max((f_n > ftol).sum(), nocc2)
        return int(nocc1), int(nocc2)

    def get_band_transitions(self, nbands: int | slice | None = None):
        """Determine the indices the define the range of occupied bands
        n1, n2 and unoccupied bands m1, m2"""

        if nbands is None:
            n1 = 0
            m2 = self.nbands
        elif isinstance(nbands, int):
            n1 = 0
            m2 = nbands
            assert 1 <= m2 <= self.nbands, (m2, self.nbands)
        elif isinstance(nbands, slice):
            n1 = nbands.start
            m2 = nbands.stop
            assert n1 >= 0 and m2 >= 0
            assert nbands.step in {None, 1}
            assert n1 < m2 <= self.nbands
            assert n1 <= self.nocc1
        else:
            raise ValueError(
                f'Invalid type for nbands: {type(nbands)}. '
                'Expected None, int, or slice.')

        n2 = self.nocc2
        m1 = self.nocc1

        assert n1 < n2

        return n1, n2, m1, m2

    def get_eigenvalue_range(self, nbands: int | slice | None = None):
        """Get smallest and largest Kohn-Sham eigenvalues."""
        n1, n2, m1, m2 = self.get_band_transitions(nbands)
        epsmin = np.inf
        epsmax = -np.inf
        for kpt in self.kpt_u:
            epsmin = min(epsmin, kpt.eps_n[n1])  # the eigenvalues are ordered
            epsmax = max(epsmax, kpt.eps_n[m2 - 1])
        return epsmin, epsmax

    @property
    def nbands(self):
        return self.bd.nbands

    @property
    def metallic(self):
        # Does the number of filled bands equal the number of non-empty bands?
        return self.nocc1 != self.nocc2

    @cached_property
    def ibzq_qc(self):
        # For G0W0Kernel
        kd = self.kd
        bzq_qc = kd.get_bz_q_points(first=True)
        U_scc = kd.symmetry.op_scc
        ibzq_qc = kd.get_ibz_q_points(bzq_qc, U_scc)[0]

        return ibzq_qc

    def get_ibz_vertices(self, context):
        # For the tetrahedron method in Chi0
        from gpaw.bztools import get_bz

        _, ibz_vertices_kc, _ = get_bz(self._calc, comm=context.comm)
        return ibz_vertices_kc

    def get_aug_radii(self):
        return np.array([max(pawdata.rcut_j)
                         for pawdata in self.pawdatasets.by_atom])

    @cached_property
    def micro_setups(self):
        from gpaw.response.localft import extract_micro_setup
        micro_setups = []
        for a, pawdata in enumerate(self.pawdatasets.by_atom):
            micro_setups.append(extract_micro_setup(pawdata, self.D_asp[a]))
        return micro_setups

    @property
    def atomrotations(self):
        return self._wfs.setups.atomrotations

    @cached_property
    def kpoints(self):
        from gpaw.response.kpoints import ResponseKPointGrid
        return ResponseKPointGrid(self.kd)


@dataclass
class CellDescriptor:
    cell_cv: np.ndarray
    pbc_c: np.ndarray

    @property
    def nonperiodic_hypervolume(self):
        """Get the hypervolume of the cell along nonperiodic directions.

        Returns the hypervolume Λ in units of Å, where

        Λ = 1        in 3D
        Λ = L        in 2D, where L is the out-of-plane cell vector length
        Λ = A        in 1D, where A is the transverse cell area
        Λ = V        in 0D, where V is the cell volume
        """
        cell_cv = self.cell_cv
        pbc_c = self.pbc_c
        if sum(pbc_c) > 0:
            # In 1D and 2D, we assume the cartesian representation of the unit
            # cell to be block diagonal, separating the periodic and
            # nonperiodic cell vectors in different blocks.
            assert np.allclose(cell_cv[~pbc_c][:, pbc_c], 0.) and \
                np.allclose(cell_cv[pbc_c][:, ~pbc_c], 0.), \
                'In 1D and 2D, please put the periodic/nonperiodic axis ' \
                'along a cartesian component'
        L = np.abs(np.linalg.det(cell_cv[~pbc_c][:, ~pbc_c]))
        return L * Bohr**sum(~pbc_c)  # Bohr -> Å


# Contains all the relevant information
# from Setups class for response calculators
class ResponsePAWDataset(LeanPAWDataset):
    def __init__(self, setup: LeanSetup, **kwargs):
        super().__init__(
            rgd=setup.rgd, l_j=setup.l_j, rcut_j=setup.rcut_j,
            phit_jg=setup.data.phit_jg, phi_jg=setup.data.phi_jg, **kwargs)
        assert setup.ni == self.ni

        self.n_j = setup.n_j
        self.N0_q = setup.N0_q
        self.nabla_iiv = setup.nabla_iiv
        self.xc_correction: SimpleNamespace | None
        if setup.xc_correction is not None:
            self.xc_correction = SimpleNamespace(
                rgd=setup.xc_correction.rgd, Y_nL=setup.xc_correction.Y_nL,
                n_qg=setup.xc_correction.n_qg, nt_qg=setup.xc_correction.nt_qg,
                nc_g=setup.xc_correction.nc_g, nct_g=setup.xc_correction.nct_g,
                nc_corehole_g=setup.xc_correction.nc_corehole_g,
                B_pqL=setup.xc_correction.B_pqL,
                e_xc0=setup.xc_correction.e_xc0)
        else:
            # If there is no `xc_correction` in the setup, we assume to be
            # using pseudo potentials.
            self.xc_correction = None
            # In this case, we set l_j to an empty list in order to bypass the
            # calculation of PAW corrections to pair densities etc.
            # This is quite an ugly hack...
            # If we want to support pseudo potential calculations for real, we
            # should skip the PAW corrections at the matrix element calculator
            # level, not by an odd hack.
            self.l_j = np.array([], dtype=float)
        self.hubbard_u = setup.hubbard_u
