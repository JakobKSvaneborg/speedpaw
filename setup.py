#!/usr/bin/env python
# Copyright (C) 2003-2020  CAMP
# Please see the accompanying LICENSE file for further information.
from __future__ import annotations

import functools
import os
import runpy
import shlex
import sys
import tempfile
import textwrap
import traceback
import warnings
from pathlib import Path
import subprocess
from sysconfig import get_config_var
from typing import Any, Callable

from distutils.ccompiler import new_compiler, CCompiler
from distutils.errors import CCompilerError
from distutils.sysconfig import customize_compiler
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

config = runpy.run_path(Path(__file__).parent / 'config.py')

write_configuration = config['write_configuration']


def warn_deprecated(msg):
    msg = f'\n\n{msg}\n\n'
    warnings.warn(msg, DeprecationWarning)


def raise_error(msg):
    msg = f'\n\n{msg}\n\n'
    raise ValueError(msg)


def config_args(key):
    return shlex.split(get_config_var(key))


# Deprecation check
for i, arg in enumerate(sys.argv):
    if arg.startswith('--customize='):
        custom = arg.split('=')[1]
        raise DeprecationWarning(
            f'Please set GPAW_CONFIG={custom} or place {custom} in ' +
            '~/.gpaw/siteconfig.py')

# Globals that can be replaced by values in user siteconfig.py

libraries = ['xc']
library_dirs = []
include_dirs = []
extra_link_args = []
extra_compile_args = ['-Wall', '-Wno-unknown-pragmas']
runtime_library_dirs = []
extra_objects = []
define_macros = [('NPY_NO_DEPRECATED_API', '7'),
                 ('GPAW_NO_UNDERSCORE_CBLACS', None),
                 ('GPAW_NO_UNDERSCORE_CSCALAPACK', None),
                 ('GPAW_MPI_INPLACE', None)]
undef_macros = ['NDEBUG']

gpu_target = None
gpu_compiler = None
gpu_compile_args = []
gpu_include_dirs = []

PLACEHOLDER = object()
parallel_python_interpreter = PLACEHOLDER
compiler = None
mpi = None
fftw = False
scalapack = False
libvdwxc = False
elpa = False
gpu = False
magma = False
intelmkl = False

# If these are not defined, we try to resolve default values for them
noblas = None
nolibxc = None

# Advanced:
# If these are defined, they replace
# all the default args from setuptools
compiler_args = None
linker_so_args = None
linker_exe_args = None


makefile_build: bool = False
"""EXPERIMENTAL: Flag that enables generation of GPAW Makefiles and compiling
the C++ through make, instead of going through the usual setuptools build path.
This is intended for developers that actively modify the C++ code and has much
better support for incremental builds over setuptools.

If enabled, the following changes apply:
- A Makefile is produced in GPAW root folder that has the same compiler inputs
as what setuptools would use (see caveat below).
- Build directory for .o files is forcibly changed to _build instead of some
temporary location.
- The _gpaw.*.so extension will be built with make. Setuptools does no
compilation.
- `extra_objects` is not supported.

Intended usage: Set `makefile_build = True` in siteconfig.py, make an editable
install with `pip install -v -e . --no-build-isolation`, then run `make`
whenever you change a source file. This will recompile only the sources that
have changed and rebuild the *.so module by running the link stage again.
Without `--no-build-isolation` the include path to Numpy's headers would point
to a temporary pip directory.

If changing siteconfig.py, you should reconstruct the Makefile by running the
pip step again, and probably run `make clean`.

See also the `configure_only` flag.
"""

configure_only: bool = False
"""EXPERIMENTAL: If True, will not compile anything. Use with `makefile_build`
to quickly re-generate the Makefile after changing siteconfig.py."""

makefile_generate_stubs = False
"""Whether to instruct the generated Makefile to automatically run Mypy's stub
generator after building the extension.
"""


def ensure_cpp_standard(compile_args: list):
    """This adds -std=c++17 to the compile args list if it's missing.
    Does not override user-specified flags.
    """
    if not any(arg.lstrip().startswith('-std=') for arg in compile_args):
        compile_args.append('-std=c++17')


def ensure_optimization_flags(compile_args: list):
    """Add -O3 and -fno-math-errno if no -O flag is present.
    Does not override user-specified optimization flags in compile_args or env.
    """
    env_flags = (os.environ.get('CFLAGS', '').split() +
                 os.environ.get('CXXFLAGS', '').split())
    all_args = list(compile_args) + env_flags
    if not any(arg.lstrip().startswith('-O') for arg in all_args):
        compile_args.append('-O3')
        if ('-fno-math-errno' not in all_args
                and '-fmath-errno' not in all_args):
            compile_args.append('-fno-math-errno')


# Search and store current git hash if possible
try:
    from ase.utils import search_current_git_hash
    githash = search_current_git_hash('gpaw')
    if githash is not None:
        define_macros += [('GPAW_GITHASH', githash)]
    else:
        print('.git directory not found. GPAW git hash not written.')
except ImportError:
    print('ASE not found. GPAW git hash not written.')


# ########### READ USER SITECONFIG ###########
gpaw_config = os.environ.get('GPAW_CONFIG')
if gpaw_config and not Path(gpaw_config).is_file():
    raise FileNotFoundError(gpaw_config)
for siteconfig in [gpaw_config,
                   'siteconfig.py',
                   '~/.gpaw/siteconfig.py']:
    if siteconfig is not None:
        path = Path(siteconfig).expanduser()
        if path.is_file():
            print('Reading configuration from', path)
            exec(path.read_text())
            break
else:  # no break
    if not noblas:
        libraries.append('blas')
# ########### USER SITECONFIG DONE ###########


GPAW_BUILD_JOBS = os.environ.get('GPAW_BUILD_JOBS')
"""
Check whether doing parallel build
Usage:
- `GPAW_BUILD_JOBS=8 pip install -e .` ->
  triggers `makefile_build = True` and executes `make -j 8`
- `GPAW_BUILD_JOBS=1 pip install -e .` ->
  executes normal setuptools build (`makefile_build = False`)
- `GPAW_BUILD_JOBS=0 pip install -e .` ->
  executes normal setuptools build (`makefile_build = False`)
- `pip install -e .`                   ->
  executes normal setuptools build (`makefile_build = False`)
"""
_num_build_jobs = 1

if GPAW_BUILD_JOBS not in (None, '', '0'):
    try:
        _num_build_jobs = int(GPAW_BUILD_JOBS)
    except (TypeError, ValueError):
        _num_build_jobs = -1

    if _num_build_jobs < 1:
        msg = ('\nGPAW_BUILD_JOBS environment variable has '
               f'an invalid value: "{GPAW_BUILD_JOBS}".\n'
               'Please set the variable to a non-negative integer.')
        raise_error(msg)

if _num_build_jobs > 1:
    print(f'Detected envvar GPAW_BUILD_JOBS={_num_build_jobs}. '
          'This feature requires Makefile build, it will be enabled now.')
    makefile_build = True

ensure_cpp_standard(extra_compile_args)
ensure_optimization_flags(extra_compile_args)

# Deprecation check
if 'mpicompiler' in locals():
    mpicompiler = locals()['mpicompiler']
    msg = 'Please remove deprecated declaration of mpicompiler.'
    if mpicompiler is None:
        mpi = False
        msg += (' Define instead in siteconfig one of the following lines:'
                '\n\nmpi = False\nmpi = True')
    else:
        mpi = True
        compiler = mpicompiler
        msg += (' Define instead in siteconfig:'
                f'\n\nmpi = True\ncompiler = {repr(compiler)}')
    warn_deprecated(msg)


# If `mpi` was not set in siteconfig,
# it is enabled by default if `mpic++` is found
default_mpi_compiler = 'mpic++'
if mpi is None:
    if compiler is None:
        if (os.name != 'nt'
                and subprocess.run(['which', default_mpi_compiler],
                                   capture_output=True).returncode == 0):
            mpi = True
            compiler = default_mpi_compiler
        else:
            mpi = False
    elif compiler in ['mpicc', 'mpic++', 'mpiCC', 'mpicxx']:
        warn_deprecated(
            'Define in siteconfig explicitly'
            '\n\nmpi = True')
        mpi = True
    else:
        mpi = False

if mpi:
    if compiler is None:
        raise_error('Define compiler for MPI in siteconfig:'
                    "\ncompiler = ...  # MPI compiler, e.g., 'mpicc'")


# Deprecation check
if 'mpilinker' in locals():
    mpilinker = locals()['mpilinker']
    msg = ('Please remove deprecated declaration of mpilinker:'
           f'\ncompiler={repr(compiler)} will be used for linking.')
    if mpilinker == compiler:
        warn_deprecated(msg)
    else:
        msg += ('\nPlease contact GPAW developers if you need '
                'different commands for linking and compiling.')
        raise_error(msg)

# Deprecation check
for key in ['libraries', 'library_dirs', 'include_dirs',
            'runtime_library_dirs', 'define_macros']:
    mpi_key = 'mpi_' + key
    if mpi_key in locals():
        warn_deprecated(
            f'Please remove deprecated declaration of {mpi_key}'
            f' and use only {key} instead.'
            f'\nAdding {mpi_key} to {key}.')
        locals()[key] += locals()[mpi_key]


if parallel_python_interpreter is not PLACEHOLDER:
    raise RuntimeError(
        'The "parallel_python_interpreter" keyword has been removed '
        'and the "gpaw-python" interpreter is no longer compiled.  '
        'Please modify your siteconfig.py accordingly.')


if mpi:
    print('Building GPAW with MPI support.')


if gpu:
    valid_gpu_targets = ['cuda', 'hip-amd', 'hip-cuda']
    if gpu_target not in valid_gpu_targets:
        raise ValueError('Invalid gpu_target in configuration: '
                         'gpu_target should be one of '
                         f'{str(valid_gpu_targets)}.')
    if gpu_compiler is None:
        if gpu_target.startswith('hip'):
            gpu_compiler = 'hipcc'
        elif gpu_target == 'cuda':
            gpu_compiler = 'nvcc'

    if '-fPIC' not in ' '.join(gpu_compile_args):
        if gpu_target in ['cuda', 'hip-cuda']:
            gpu_compile_args += ['-Xcompiler']
        gpu_compile_args += ['-fPIC']

    ensure_cpp_standard(gpu_compile_args)


def set_compiler_executables(cc: CCompiler) -> None:
    # Override the compiler executables
    # A hack to change the used compiler and linker, inspired by
    # https://shwina.github.io/custom-compiler-linker-extensions/
    for (name, my_args) in [('compiler', compiler_args),
                            ('compiler_so', compiler_args),
                            ('compiler_cxx', compiler_args),
                            ('compiler_so_cxx', compiler_args),
                            ('linker_so', linker_so_args),
                            ('linker_exe', linker_exe_args),
                            ('linker_so_cxx', linker_so_args),
                            ('linker_exe_cxx', linker_exe_args)]:
        new_args = []
        old_args = getattr(cc, name)

        # Set executable
        if compiler is not None:
            new_args += [compiler]
        else:
            new_args += [old_args[0]]
        # Set args
        if my_args is not None:
            new_args += my_args
        else:
            new_args += old_args[1:]
        cc.set_executable(name, new_args)


def get_compiler() -> CCompiler:
    compiler = new_compiler()
    customize_compiler(compiler)
    set_compiler_executables(compiler)
    for name, dirs in [  # Convert Path objects to str
        ('library_dirs', library_dirs),
        ('include_dirs', include_dirs),
        ('runtime_library_dirs', runtime_library_dirs),
    ]:
        dirs = [str(dname) for dname in dirs]
        getattr(compiler, 'set_' + name)(dirs)
    compiler.set_libraries(libraries)
    for macro, value in define_macros:
        if macro in undef_macros:
            continue
        compiler.define_macro(macro, value)
    for macro in undef_macros:
        compiler.undefine_macro(macro)
    return compiler


def try_compiling(
    func: Callable[..., Any],
    catch_exceptions: (
        type[Exception] | tuple[type[Exception], ...]) = CCompilerError,
) -> Callable[[], bool]:
    @functools.wraps(func)
    def wrapper():
        try:
            c_program = textwrap.dedent(func.__doc__)
            compiler = get_compiler()
            with tempfile.TemporaryDirectory() as tmpdir:
                tmpdir = os.path.abspath(tmpdir)
                c_file_path = os.path.join(tmpdir, 'test.cpp')
                c_out_path = os.path.join(tmpdir, 'a.out')
                with open(c_file_path, mode='w') as fobj:
                    print(c_program, file=fobj)
                obj_files = compiler.compile([c_file_path],
                                             output_dir=tmpdir,
                                             extra_preargs=extra_compile_args)
                compiler.link_executable(obj_files,
                                         c_out_path,
                                         extra_preargs=extra_link_args)
        except catch_exceptions as e:
            traceback.print_exception(type(e), e, e.__traceback__,
                                      file=sys.stderr)
            return False
        else:
            return True

    return wrapper


@try_compiling
def test_libxc() -> bool:
    """
    #include "xc.h"

    void no_op(int _) { return; }  // Suppress -Wunused-variable

    int main(int argc, char *argv[]) {
        // Compiler would fail if `XC_MAJOR_VERSION` isn't defined
        no_op(XC_MAJOR_VERSION);
        return 0;
    }
    """


@try_compiling
def test_blas() -> bool:
    """
    // GPAW calls Fortran BLAS functions directly instead of using cblas.h,
    // so must forward declare the function here and prevent name mangling.

    # ifdef GPAW_NO_UNDERSCORE_BLAS
    #  define dnrm2_  dnrm2
    # endif

    #ifdef __cplusplus
    extern "C" {
    #endif

    double dnrm2_(int n, double *vec, int stride);
    #ifdef __cplusplus
    }
    #endif

    void no_op(double _) { return; }  // Suppress -Wunused-variable

    int main(int argc, char *argv[]) {
        // Linker would fail if `dnrm2_()` isn't found
        double vec[2] = { 3., 4. };
        no_op(dnrm2_(2, vec, 1));
    }
    """


@try_compiling
def check_cpp_version() -> bool:
    """
    #ifndef __cplusplus
        #error GPAW requires a C++ compiler
    #else
        static_assert(__cplusplus >= 201703L, "GPAW needs C++17 or newer");
    #endif
    int main() { return 0; }
    """


def get_gpu_version_check_code() -> str:
    """"""
    return """
    static_assert(__cplusplus >= 201703L,
        "GPAW GPU extension requires C++17 or newer");
    #ifdef __NVCC__
        __global__ void _gpaw_arch_check()
        {
            // __CUDA_ARCH__ is only defined during the device compilation pass
        #ifdef __CUDA_ARCH__
            static_assert(__CUDA_ARCH__ >= 700,
                "GPAW GPU extension for CUDA requires -arch=sm_70 or newer");
        #endif
        }

    #else
        #include <hip/hip_version.h>
        static_assert(
            HIP_VERSION_MAJOR > 5 ||
            (HIP_VERSION_MAJOR == 5 && HIP_VERSION_MINOR >= 0),
            "GPAW GPU extension for AMD requires ROCm 5.0 or newer");
    #endif
    """


class MissingLibraryWarning(UserWarning):
    pass


# Automated checks: resolve defaults for `noblas` and `nolibxc` where
# appropriate

if noblas is None:
    noblas = not test_blas()
    if noblas:
        warnings.warn('cannot link against BLAS (see above error), '
                      'setting `noblas = True`',
                      MissingLibraryWarning)
if nolibxc is None:
    nolibxc = not test_libxc()
    if nolibxc:
        warnings.warn('cannot link against LibXC (see above error), '
                      'setting `nolibxc = True`',
                      MissingLibraryWarning)

for flag, name in [(noblas, 'GPAW_WITHOUT_BLAS'),
                   (nolibxc, 'GPAW_WITHOUT_LIBXC'),
                   (mpi, 'PARALLEL'),
                   (fftw, 'GPAW_WITH_FFTW'),
                   (scalapack, 'GPAW_WITH_SL'),
                   (libvdwxc, 'GPAW_WITH_LIBVDWXC'),
                   (elpa, 'GPAW_WITH_ELPA'),
                   (intelmkl, 'GPAW_WITH_INTEL_MKL'),
                   (magma, 'GPAW_WITH_MAGMA'),
                   (gpu, 'GPAW_GPU'),
                   (gpu, 'GPAW_GPU_AWARE_MPI'),
                   (gpu and gpu_target == 'cuda',
                       'GPAW_CUDA'),
                   (gpu and gpu_target.startswith('hip'),
                       'GPAW_HIP'),
                   (gpu and gpu_target == 'hip-amd',
                       '__HIP_PLATFORM_AMD__'),
                   (gpu and gpu_target == 'hip-cuda',
                       '__HIP_PLATFORM_NVIDIA__'),
                   ]:
    if flag and name not in [n for (n, _) in define_macros]:
        define_macros.append((name, None))

# Glob .cpp sources. Messy!
# 1) Exclude everything under c/gpu (handled by the GPU builder)
# 2) Exclude some files under c/bmgs which #include each other
# 3) Exclude libxc-dependent sources, add them later if building with libxc
# Get all .cpp files, excluding those in c/gpu (handled by the GPU builder)
sources = [p for p in Path('c').rglob('*.cpp')
           if (Path('c/gpu') not in p.parents
           and Path('c/bmgs') not in p.parents
           and Path('c/xc/libxc') not in p.parents)]
sources += [Path('c/bmgs/bmgs.cpp')]

if not nolibxc:
    sources += [p for p in Path('c/xc/libxc').rglob('*.cpp')]
else:
    # Cleanup: remove stale references to LibXC
    # Dynamic link
    try:
        libraries.remove('xc')
    except ValueError:
        pass
    # Static link
    for libxc in [
        static_lib for static_lib in extra_link_args
        if os.path.basename(static_lib) == 'libxc.a'
    ]:
        extra_link_args.remove(libxc)
if noblas:  # Cleanup: remove stale refrerences to BLAS
    try:  # Dynamic link
        libraries.remove('blas')
    except ValueError:
        pass

if not check_cpp_version():
    raise RuntimeError('Unsupported C++ standard (see error above). '
                       'Ensure you are using -std=c++17 or newer')

# Make build process deterministic (for "reproducible build")
sources = [str(source) for source in sources]
sources.sort()

# Convert Path objects to str:
runtime_library_dirs = [str(dir) for dir in runtime_library_dirs]
library_dirs = [str(dir) for dir in library_dirs]
include_dirs = [str(dir) for dir in include_dirs]

define_macros = [(macro, value) for macro, value in define_macros
                 if macro not in undef_macros]

extensions = [Extension('_gpaw',
                        sources,
                        libraries=libraries,
                        library_dirs=library_dirs,
                        include_dirs=include_dirs,
                        define_macros=define_macros,
                        undef_macros=undef_macros,
                        extra_link_args=extra_link_args,
                        extra_compile_args=extra_compile_args,
                        runtime_library_dirs=runtime_library_dirs,
                        extra_objects=extra_objects,
                        language='c++')]


write_configuration(define_macros, include_dirs, libraries, library_dirs,
                    extra_link_args, extra_compile_args,
                    runtime_library_dirs, extra_objects, compiler)


def parse_cflags(define_macros: list[tuple[str, str]] | None,
                 undef_macros: list[str] | None,
                 include_dirs: list[str] | None
                 ) -> list[str]:
    """Converts setuptools-style compiler args to a form that corresponds to
    CFLAGS in Makefiles. Example output:
        ['-DSOME_DEFINE', '-USOME_UNDEF', '-I/some/path']

    Note that flags like -O3, -fopenmp etc must be added separately.
    See the BuildGPAW class.
    """
    cflags = []

    if define_macros:
        for name, val in define_macros:
            if val is None:
                cflags.append(f'-D{name}')
            else:
                cflags.append(f'-D{name}={val}')
    if undef_macros:
        cflags += [f'-U{m}' for m in undef_macros]

    if include_dirs:
        cflags += [f'-I{d}' for d in include_dirs]

    return cflags


class BuildGPU:
    """Build helper for the GPU part. Does not use setuptools!"""

    # Keep in sync with get_gpu_version_check_code()
    _REQUIRED_CUDA_ARCH = 'sm_70'

    def __init__(
            self,
            gpu_compiler_: str,
            gpu_compile_args_: list[str],
            gpu_include_dirs_: list[str],
            define_macros_: list[tuple[str, str]],
            undef_macros_: list[str],
            build_dir: str,
            makefile_name: str):
        """"""
        # underscores because we have global vars with same names...
        self.compiler = gpu_compiler_
        self.include_dirs = gpu_include_dirs_
        self.define_macros = define_macros_
        self.undef_macros = undef_macros_
        self.build_dir = build_dir
        self.makefile_name = makefile_name

        self.sources = self.get_sources()

        if '-x' not in gpu_compile_args_:
            lang = 'cu' if gpu_target == 'cuda' else 'hip'
            print(f'Adding GPU compilation flag: -x {lang}')
            self.compile_args = gpu_compile_args_ + ['-x'] + [f'{lang}']
        else:
            self.compile_args = gpu_compile_args_

        if gpu_target == 'cuda' or gpu_target == 'hip-cuda':
            self.add_default_cuda_arch(self.compile_args)

    def add_default_cuda_arch(self, compile_args: list[str]) -> None:
        """Adds our minimum required -arch flag for nvcc if the user didn't
        specify one.
        """
        ARCH_FLAGS = ('-arch', '--gpu-architecture', '-gencode',
                      '--generate-code')
        if not any(arg.lstrip().startswith(flag)
                   for arg in compile_args for flag in ARCH_FLAGS):
            compile_args.append(f'-arch={self._REQUIRED_CUDA_ARCH}')

    def try_compiling_gpu(self, cflags: list[str], code: str) -> None:
        """Attempts to compile the provided code in a temp dir.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = os.path.abspath(tmpdir)
            codefile = os.path.join(tmpdir, 'gputest.cpp')
            outfile = os.path.join(tmpdir, 'a.out')
            with open(codefile, mode='w') as fobj:
                print(code, file=fobj)

            run_args = [self.compiler] + cflags \
                + ['-c', codefile, '-o', outfile]

            result = subprocess.run(run_args, capture_output=True, text=True)
            if result.returncode != 0:
                print(shlex.join(run_args), file=sys.stderr)
                print(result.stderr, file=sys.stderr)
                raise RuntimeError('GPU compiler check failed (see above)\n')

    def get_sources(self) -> list[Path]:
        """Collect source files that are compiled with the GPU compiler.
        TODO: reduce the number of source files that need this special
        compilation path. Currently there is GPU code in common headers
        so many otherwise normal .cpp files end up becoming CUDA/HIP code.
        """
        # Messy: Some .cpp files under kernels/ get #included by other files.
        # So we glob everything except kernels/, then glob kernels/
        # separately and remove those that are #included by others.
        gpu_dpath = Path('c/gpu')
        kernels_dpath = Path('c/gpu/kernels')

        # .cpp files in these dirs will be ignored
        skip_paths = [kernels_dpath]
        if not magma:
            skip_paths += [Path('c/gpu/cpp/magma')]

        cpp_files = [
            p for p in gpu_dpath.rglob('*.cpp')
            if not any(skip in p.parents for skip in skip_paths)
        ]
        cuda_files = [
            p for p in gpu_dpath.rglob("*.cu")
            if not any(skip in p.parents for skip in skip_paths)
        ]

        cpp_files += cuda_files

        # Glob all kernel files, but remove those #included by other kernels
        kernels = sorted(kernels_dpath.glob('*.cpp'))
        for name in ['interpolate-stencil.cpp',
                     'lfc-reduce.cpp',
                     'lfc-reduce-kernel.cpp',
                     'reduce.cpp',
                     'reduce-kernel.cpp',
                     'restrict-stencil.cpp']:
            kernels.remove(kernels_dpath / name)

        cpp_files = sorted(cpp_files + kernels)
        return cpp_files

    def build(self) -> list[str]:
        """Manually builds all CUDA/HIP source files with the GPU compiler.
        Return value is a list of objects that can be added as extra
        link_objects to setuptools when building the main GPAW extension.
        """
        print('Building gpu code')

        cflags = self._make_full_cflags()
        self.try_compiling_gpu(cflags, get_gpu_version_check_code())

        # Create build dirs
        build_dir_root_absolute = Path(self.build_dir).resolve()
        for p in self.sources:
            build_path = (build_dir_root_absolute / p).parent
            if not build_path.exists():
                print(f'creating {build_path}')
                build_path.mkdir(parents=True)

        # Compile with cuda/hip compiler
        objects = []
        for src in self.sources:
            obj = self.build_dir / src.with_suffix('.o')
            objects.append(str(obj))

            run_args = [self.compiler]
            run_args += cflags
            run_args += ['-c', str(src)]
            run_args += ['-o', str(obj)]

            print(shlex.join(run_args), flush=True)
            p = subprocess.run(run_args, check=False, shell=False)

            if p.returncode != 0:
                print(f'error: command {repr(self.compiler)} failed '
                      f'with exit code {p.returncode}',
                      file=sys.stderr, flush=True)
                sys.exit(1)

        return objects

    def write_makefile(self, inout_makefile: list[str]) -> None:
        """Appends GPU compilation commands and boilerplate to the input
        makefile."""
        print('Configuring GPU build', flush=True)

        sources_str = ' '.join([str(src) for src in self.sources])
        cflags = self._make_full_cflags()
        self.try_compiling_gpu(cflags, get_gpu_version_check_code())
        cflags_str = ' '.join(cflags)

        inout_makefile += [
            '# BEGIN GPU SECTION\n',
            f'GPU_SOURCES := {sources_str}\n',
            f'GPU_BUILD_DIR := {self.build_dir}',

            'GPU_OBJECTS := $(addprefix $(GPU_BUILD_DIR)/,' +
            '$(addsuffix .o,$(basename $(GPU_SOURCES))))',

            'GPU_DEPS := $(GPU_OBJECTS:.o=.d)',
            'GPU_PREBUILD_DIRS := $(sort $(dir $(GPU_OBJECTS)))',
            '$(GPU_PREBUILD_DIRS):\n\t mkdir -p $@',
            # Add Makefile as dep for the .o files so that changing Makefile
            # forces full recompilation
            f'\n$(GPU_OBJECTS): {self.makefile_name} | $(GPU_PREBUILD_DIRS)',
            f'\nCC_GPU := {self.compiler}\n',
            f'CFLAGS_GPU := {cflags_str} -MMD -MP\n']

        for src in self.sources:
            obj = self.build_dir / src.with_suffix('.o')
            inout_makefile.append(
                f'{obj}: {src}\n\t$(CC_GPU) $(CFLAGS_GPU) -c $< -o $@\n')

        inout_makefile.append('-include $(GPU_DEPS)')
        inout_makefile.append('# END GPU SECTION\n')

    def _make_full_cflags(self) -> list[str]:
        """"""
        return self.compile_args + parse_cflags(self.define_macros,
                                                self.undef_macros,
                                                self.include_dirs)


class BuildGPAW(build_ext):
    """"""

    def add_base_include_dirs(self) -> None:
        """Adds GPAW base includes to include dirs list.
        Currently just the c/ directory.
        """
        c_path = Path('c').resolve()
        if c_path not in self.include_dirs:
            self.include_dirs.insert(0, str(c_path))

    @property
    def makefile_build_dir(self) -> str:
        """Build dir to use when doing a Makefile based build.
        This is relative to the Makefile (project root).
        """
        return '_build'

    @property
    def makefile_name(self) -> str:
        """Name of the makefile to be generated."""
        return 'Makefile'

    def parse_ldflags(self,
                      libraries: list[str] | None,
                      library_dirs: list[str] | None,
                      runtime_library_dirs: list[str] | None) -> list[str]:
        """Converts setuptools-style linker args to a form that corresponds to
        LDFLAGS in Makefiles. Example output:
            ['-lsomelib', '-L/some/lib/path/', '-Wl,-rpath,/some/rpath/']
        This depends on setuptools compiler configuration for figuring out
        what to do with runtime_library_dirs (ie. RPATH or RUNPATH).
        """
        ldflags = []

        if library_dirs:
            ldflags += [f'-L{d}' for d in library_dirs]

        if runtime_library_dirs:
            # Use same runtime linker flags as setuptools on Unix systems.
            # It defines function `runtime_library_dir_option` which fills in
            # the appropriate flags; however it's not clear what the concrete
            # type of self.compiler is. So here we manually check if this
            # helper function exists on the object; if not, fallback to
            # ld-style RUNPATH flagging.
            # Naturally this step won't work on non-unix systems, but that is
            # true for this entire makefile generator.

            can_use_setuptools = callable(
                getattr(self.compiler, 'runtime_library_dir_option', None))
            if can_use_setuptools:
                for dir in runtime_library_dirs:
                    flag = self.compiler.runtime_library_dir_option(dir)
                    if isinstance(flag, list):
                        flag = ' '.join(flag)
                    ldflags.append(flag)
            else:
                print('Failed to get runtime_library_dir options from '
                      'setuptools (non-Unix system?)')
                print(r"Defaulting to "
                      r"'-Wl,--enable-new-dtags,-Wl,-rpath, \{dir\}'")
                ldflags += [f'-Wl,--enable-new-dtags,-rpath,{rp}'
                            for rp in runtime_library_dirs]

        if libraries:
            ldflags += [f'-l{lib}' for lib in libraries]

        return ldflags

    def generate_makefile(self) -> None:
        """Produces a makefile for incremental developer builds.
        This must be called in self.build_extensions, AFTER overriding
        setuptools compiler."""
        makefile_lines: list[str] = []
        # global extra_objects
        assert len(extra_objects) == 0, ('extra_objects is not supported '
                                         'with GPAW makefile build')

        # _gpaw.cpython-3XX-ARCH-PLATFORM.so
        module_names = [self.get_ext_filename(ext.name)
                        for ext in self.extensions]
        module_names_str = ' '.join(name for name in module_names)

        # Use self.makefile_build_dir for all paths in the makefile, instead
        # of the absolute path that is in self.build_temp. Reason: shorter.
        build_dir_base = self.makefile_build_dir

        makefile_lines.append('# MAKEFILE GENERATED BY GPAW BUILD SYSTEM\n')

        makefile_lines.append('.PHONY: all stubgen\n')
        if makefile_generate_stubs:
            makefile_lines.append('all: stubgen')
        else:
            makefile_lines.append('all: ' + module_names_str)

        makefile_lines.append(f'\nclean:\n\trm -rf {build_dir_base} ' +
                              module_names_str + '\n')

        # Build string for stubgen: -p _gpaw -p possible_other_package -p etc
        stubgen_package_flags = ' '.join(
            [f"-p {name.split('.', 1)[0]}" for name in module_names])
        stub_dir = 'typings'
        makefile_lines.append(
            "# Create updated stubs with MyPy's stub generator")
        makefile_lines.append(
            f'stubgen: {module_names_str}\n\tstubgen --include-docstrings '
            f'-o {stub_dir} {stubgen_package_flags}\n')

        if gpu:
            self.gpu_builder.write_makefile(makefile_lines)

        sources_str = ' '.join([str(src) for src in sources])
        makefile_lines += [
            f'SOURCES := {sources_str}\n',
            f'BUILD_DIR := {build_dir_base}\n',

            'OBJECTS := $(addprefix $(BUILD_DIR)/,' +
            '$(addsuffix .o,$(basename $(SOURCES))))',

            'DEPS := $(OBJECTS:.o=.d)',
            'PREBUILD_DIRS := $(sort $(dir $(OBJECTS)))',
            '$(PREBUILD_DIRS):\n\t mkdir -p $@',
            f'\n$(OBJECTS): {self.makefile_name} | $(PREBUILD_DIRS)',
            f'\nCC := {self.compiler.compiler_so[0]}']

        for ext in self.extensions:
            # Object filenames
            objs = [
                self.compiler.object_filenames([src],
                                               output_dir=build_dir_base)[0]
                for src in ext.sources]

            # Python and Numpy includes are added to self, NOT to the
            # extension. So take them, plus any user-specified includes.
            includes = ext.include_dirs + self.include_dirs

            """
            Compiler flags. We replicate what Setuptools does:
            the compilation command will look like
                $(CC) $(CFLAGS_BASE) -c src.c -o src.o $(CFLAGS_EXTRA)
            where CFLAGS_BASE contains "base" args originating from
            `compiler_args`, `define_macros`, `undef_macros` and
            `include_dirs`.
            CFLAGS_EXTRA contains flags from `extra_compile_args`.
            Unclear why setuptools does this instead of grouping everything
            under one CFLAGS and apply it before the input, but it is what it
            is.
            """

            # "base"
            cflags_base = list(self.compiler.compiler_so[1:])
            # Build -D, -U, -I flags
            cflags_base += parse_cflags(ext.define_macros,
                                        ext.undef_macros,
                                        includes)
            # "extra"
            cflags_extra = []
            if ext.extra_compile_args:
                cflags_extra += ext.extra_compile_args

            # Linker flags
            ldflags = list(self.compiler.linker_so[1:])
            if ext.extra_link_args:
                ldflags += ext.extra_link_args

            ldflags += self.parse_ldflags(ext.libraries + self.libraries,
                                          ext.library_dirs + self.library_dirs,
                                          ext.runtime_library_dirs)

            cflags_base_str = ' '.join(cflags_base)
            cflags_extra_str = ' '.join(cflags_extra)
            ldflags_str = ' '.join(ldflags)

            # Add CFLAGS and LDFLAGS, with extra flags for
            # dependency generation
            makefile_lines.append(f'\nCFLAGS_BASE := {cflags_base_str}\n')
            makefile_lines.append(
                f'CFLAGS_EXTRA := {cflags_extra_str} -MMD -MP\n')
            makefile_lines.append(f'LDFLAGS := {ldflags_str}\n')

            # Define build target. Need to include .o files from GPU part
            target_name = self.get_ext_filename(ext.name)
            target_objects = '$(OBJECTS)'
            if gpu:
                # Put GPU objects first so that they are built first
                target_objects = ' $(GPU_OBJECTS) ' + target_objects

            makefile_lines.append(
                f'{target_name}: {target_objects}\n\t$(CC) {target_objects} '
                f'-o $@ $(LDFLAGS)\n')

            # Compile rules
            for src, obj in zip(ext.sources, objs):
                makefile_lines.append(
                    f'{obj}: {src}\n\t$(CC) $(CFLAGS_BASE) '
                    '-c $< -o $@ $(CFLAGS_EXTRA)\n')

        makefile_lines.append('\n-include $(DEPS)')
        with open(self.makefile_name, 'w') as mf:
            mf.write('\n'.join(makefile_lines))
            print(f'Generated Makefile: {self.makefile_name}')

    def run(self):
        """"""
        self.add_base_include_dirs()

        import numpy as np
        self.include_dirs.append(np.get_include())

        import pybind11
        self.include_dirs.append(pybind11.get_include())

        if makefile_build:
            # Set a persistent build directory. We get a more readable
            # Makefile by using relative build paths instead
            self.build_temp = str(
                Path(__file__).parent / self.makefile_build_dir)

        if self.link_objects is None:
            self.link_objects = []

        if gpu:
            assert gpu_compiler
            # Cache the GPU builder as the Makefile generator will also use it
            self.gpu_builder = BuildGPU(
                gpu_compiler,
                gpu_compile_args,
                gpu_include_dirs + self.include_dirs,
                define_macros,
                undef_macros,
                # For makefiles, prefer relative path (shorter)
                self.build_temp if not makefile_build else
                self.makefile_build_dir,
                self.makefile_name)

            if not makefile_build:
                self.link_objects += self.gpu_builder.build()

        super().run()

    def build_extensions(self):
        """Called from super().run()"""

        set_compiler_executables(self.compiler)
        if not makefile_build:
            # Build normally with setuptools
            print('Build temp:', self.build_temp)
            print('Build lib: ', self.build_lib)
            super().build_extensions()
            return

        print(f'Makefile build: using build dir {self.build_temp}')
        self.generate_makefile()
        if not configure_only:
            # run make
            run_args = ['make']
            run_args += ['-j', str(_num_build_jobs)]
            run_args += ['-f', str(self.makefile_name)]
            print(shlex.join(run_args), flush=True)
            p = subprocess.run(run_args, check=False, shell=False)

            if p.returncode != 0:
                print(f'error: command make failed '
                      f'with exit code {p.returncode}',
                      file=sys.stderr, flush=True)
                sys.exit(1)
        else:
            print(
                '\n'
                '***********************************************************\n'
                'NOTE: your siteconfig is using `configure_only = True`.\n'
                'GPAW C-extension has NOT been built.\n'
                'You can either compile it manually using the generated\n'
                'Makefile, or removing the configure_only flag and\n'
                'rerunning this installation.\n'
                '***********************************************************\n'
                '\n'
            )

    def copy_extensions_to_source(self):
        """Override to prevent copy errors when building using `make`, which
        does not put the .so in a temp dir (self.build_lib). Also needed to
        prevent errors if using `configure_only = True`.
        """
        if not makefile_build:
            super().copy_extensions_to_source()


data = 'git+https://gitlab.com/gpaw/gpaw-web-page-data.git'
setup(ext_modules=extensions, cmdclass={'build_ext': BuildGPAW})
