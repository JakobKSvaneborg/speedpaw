"""GPAW command-line tool."""
import argparse
import os
import sys
import textwrap
from importlib import import_module

# Important: Following any change to command-line parameters, use
# python3 -m ase.cli.completion to update autocompletion.
commands = [
    ('info', 'gpaw.cli.info'),
    ('test', 'gpaw.cli.test'),
    ('dos', 'gpaw.cli.dos'),
    ('gpw', 'gpaw.cli.gpw'),
    ('completion', 'gpaw.cli.completion'),
    ('atom', 'gpaw.atom.aeatom'),
    ('diag', 'gpaw.cli.fulldiag'),
    ('python', 'gpaw.cli.python'),
    ('sbatch', 'gpaw.cli.sbatch'),
    ('dataset', 'gpaw.atom.generator2'),
    ('plot-dataset', 'gpaw.atom.plot_dataset'),
    ('basis', 'gpaw.atom.basisfromfile'),
    ('plot-basis', 'gpaw.basis_data'),
    ('symmetry', 'gpaw.symmetry'),
    ('install-data', 'gpaw.cli.install_data')]


class CLIError(Exception):
    """Error for CLI commands.

    A subcommand may raise this.  The message will be forwarded to
    the error() method of the argument parser."""


def hook(parser, args):
    parser.suggest_on_error = True
    parser.add_argument('-P', '--parallel', type=int, metavar='N',
                        help='Run on N CPUs.')
    args = parser.parse_args(args)

    if args.command == 'python':
        args.traceback = True

    if hasattr(args, 'dry_run'):
        N = int(args.dry_run)
        if N:
            import gpaw
            gpaw.dry_run = N
            import gpaw.mpi as mpi
            mpi.world = mpi.SerialCommunicator()
            mpi.world.size = N

    return args


def gpaw_python_init_magic():
    # We run this very early so as to set required environment variables
    # before anybody else gets to see them.

    if 'ase' in sys.modules:
        raise RuntimeError(
            'Someone imported ASE before we could initialize the '
            'ASE MPI world communicator')

    envvar = 'ASE_PARALLEL_WORLD_HOOK'
    if envvar in os.environ:
        raise RuntimeError(
            'Someone already set the ASE parallel world hook '
            f'${envvar}={os.environ[envvar]}.  '
            'Please make sure it is unset so we do not initialize MPI twice.')

    os.environ[envvar] = 'gpaw.mpi'

    pre_exec = os.environ.get('GPAW_PREEXEC_SCRIPT')
    if pre_exec is not None:
        import runpy

        runpy.run_path(pre_exec)

    from gpaw import __getattr__, all_lazy_imports, broadcast_imports
    with broadcast_imports:
        for attr in all_lazy_imports:
            __getattr__(attr)

        from ase.parallel import world as ase_world
        from gpaw.mpi import world

    assert ase_world.size == world.size


def main(args=None,
         *,
         initialize_globals: bool = True):
    args = args or sys.argv[1:]
    subcommand = ''
    for arg in args:
        if not arg.startswith('-'):
            subcommand = arg
            break
    if subcommand == 'python':
        from gpaw.__main__ import figure_out_mpi_backend
        import gpaw
        if gpaw.GPAW_MPI_BACKEND is None:
            gpaw.GPAW_MPI_BACKEND = figure_out_mpi_backend()
        if initialize_globals and gpaw.GPAW_MPI_BACKEND != 'serial':
            gpaw_python_init_magic()

    from gpaw import __version__
    parser = argparse.ArgumentParser(
        prog='gpaw',
        description='GPAW command-line tool',
        formatter_class=Formatter)
    parser.add_argument(
        '--version', action='version', version=f'%(prog)s-{__version__}')
    parser.add_argument('-T', '--traceback', action='store_true')
    subparsers = parser.add_subparsers(title='Sub-commands', dest='command')

    subparser = subparsers.add_parser(
        'help', description='Help', help='Help for sub-command.'
    )
    subparser.add_argument(
        'helpcommand',
        nargs='?',
        metavar='sub-command',
        help='Provide help for sub-command.',
    )

    functions = {}
    parsers = {}
    for command, module_name in commands:
        cmd = import_module(module_name).CLICommand
        docstring = cmd.__doc__
        if docstring is None:
            # Backwards compatibility with GPAW
            short = cmd.short_description
            long = getattr(cmd, 'description', short)
        else:
            parts = docstring.split('\n', 1)
            if len(parts) == 1:
                short = docstring
                long = docstring
            else:
                short, body = parts
                long = short + '\n' + textwrap.dedent(body)
        subparser = subparsers.add_parser(
            command, formatter_class=Formatter, help=short, description=long
        )
        cmd.add_arguments(subparser)
        functions[command] = cmd.run
        parsers[command] = subparser

    if hook:
        args = hook(parser, args)
    else:
        args = parser.parse_args(args)

    if args.command == 'help':
        if args.helpcommand is None:
            parser.print_help()
        else:
            parsers[args.helpcommand].print_help()
    elif args.command is None:
        parser.print_usage()
    else:
        f = functions[args.command]
        try:
            if f.__code__.co_argcount == 1:
                f(args)
            else:
                f(args, parsers[args.command])
        except KeyboardInterrupt:
            pass
        except CLIError as x:
            parser.error(x)
        except Exception as x:
            if args.traceback:
                raise
            else:
                l1 = f'{x.__class__.__name__}: {x}\n'
                l2 = 'To get a full traceback, use: gpaw -T {} ...'.format(
                    args.command
                )
                parser.error(l1 + l2)


class Formatter(argparse.HelpFormatter):
    """Improved help formatter."""

    def _fill_text(self, text, width, indent):
        assert indent == ''
        out = ''
        blocks = text.split('\n\n')
        for block in blocks:
            if block[0] == '*':
                # List items:
                for item in block[2:].split('\n* '):
                    out += (
                        textwrap.fill(
                            item,
                            width=width - 2,
                            initial_indent='* ',
                            subsequent_indent='  ',
                        )
                        + '\n'
                    )
            elif block[0] == ' ':
                # Indented literal block:
                out += block + '\n'
            else:
                # Block of text:
                out += textwrap.fill(block, width=width) + '\n'
            out += '\n'
        return out[:-1]
