#!/usr/bin/env python3
"""Check a source distribution for required source, examples and test inputs."""

import argparse
from pathlib import Path, PurePosixPath
import tarfile


DEVELOPMENT_DIRS = ('.claude/', '.github/')
DEVELOPMENT_FILES = {'AGENTS.md', 'warp_float32_binop_constants.md'}

REQUIRED_FILES = {
    # Python distribution and native build entry points.
    'PKG-INFO',
    'LICENSE',
    'README.md',
    'pyproject.toml',
    'CMakeLists.txt',
    'src/warpSPHCore/__init__.py',
    'src/warpSPHCore_config.py',
    'src/warpSPHCore/native/_sources.py',
    'src/warpSPHCore/native/csrc/api.h',
    'scripts/packaging/native_config.py',
    'scripts/packaging/build_native_wheel.py',
    # Standalone CMake build, relocated consumer and independent oracle.
    'cmake/Standalone.cmake',
    'cmake/warpSPHCoreConfig.cmake.in',
    'scripts/examples/standalone/CMakeLists.txt',
    'scripts/examples/standalone/main.cpp',
    'tests/native/cpp/standalone_smoke.cpp',
    'tests/native/cpp/standalone_gpu.cu',
    'tests/native/cpp/standalone_bridge.cpp',
    'tests/native/standalone/test_standalone.py',
    'tests/_support/standalone.py',
    # Public examples and retained numerical reference inputs.
    'scripts/examples/run_all.py',
    'scripts/examples/native_core.py',
    'scripts/kernels/kernel_specs.yaml',
    'tests/warp/radiusSearch/test_pair_oracle.py',
    'higherOrderSPH/dehnen2012_convergence-without-pairing-instability/data/da2012_reference.yaml',
    'higherOrderSPH/harness/data/tgv2d_fullshift_nx128.npz',
    'higherOrderSPH/harness/data/tgv2d_noshift_nx128.npz',
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sdist', type=Path)
    args = parser.parse_args()

    actual = set()
    archive_roots = set()
    with tarfile.open(args.sdist, 'r:gz') as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if not path.parts or path.is_absolute() or '..' in path.parts:
                parser.error(f'invalid sdist path: {member.name}')
            archive_roots.add(path.parts[0])
            if member.isdir():
                continue
            relative = str(path.relative_to(path.parts[0]))
            if relative in actual:
                parser.error(f'duplicate sdist path: {relative}')
            actual.add(relative)

    if len(archive_roots) != 1:
        parser.error('the sdist must have one top-level directory')
    missing = REQUIRED_FILES - actual
    unexpected = {
        path for path in actual
        if path.startswith(DEVELOPMENT_DIRS) or path in DEVELOPMENT_FILES
    }
    if missing or unexpected:
        for label, paths in (('Missing', missing), ('Unexpected', unexpected)):
            for path in sorted(paths):
                print(f'{label}: {path}')
        return 1
    print(f'Source distribution verified: {len(actual)} files, including all {len(REQUIRED_FILES)} required paths.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
