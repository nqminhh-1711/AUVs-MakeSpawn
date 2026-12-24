"""Build the verified elkai 2.0.1 source with MinGW on Windows/Python 3.14.

Upstream sdist SHA256: 1d8204b85fc960d2619c280e6143b14c1b62e09c532b388fff51e40e18404ba4
Source retains its original LICENSE and LKH license. No route algorithm changes.
"""
from pathlib import Path
import shutil
import subprocess
import sysconfig

root = Path(__file__).resolve().parent / 'elkai-2.0.1'
compiler = shutil.which('gcc')
if compiler is None:
    raise RuntimeError('MinGW gcc must be installed to build the native elkai extension.')
sources = [root / 'elkai/_elkai.c', *sorted((root / 'LKH-3.0.8/SRC').glob('*.c'))]
output = root / 'elkai/_elkai.pyd'
command = [compiler, '-O2', '-shared', '-fcommon', '-static-libgcc',
           '-DTWO_LEVEL_TREE', '-DPYTHON_ERR_HANDLE',
           '-I' + str(root / 'LKH-3.0.8/SRC/INCLUDE'),
           '-I' + sysconfig.get_path('include'),
           *map(str, sources), '-L' + sysconfig.get_config_var('LIBDIR'),
           '-lpython314', '-o', str(output)]
subprocess.run(command, check=True)
print('Built native LKH:', output)
