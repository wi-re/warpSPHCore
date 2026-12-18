#!/usr/bin/env python3
"""Check the Default Laplacian geometry JVP with CRK correction."""

from _gradcheck_laplacian_corrections import run_crk_gradchecks
from warpSPHCore.coreOperations.wp_laplacianJVP import computeSPHLaplacianDefaultGeometryJVP


def main():
    raise SystemExit(run_crk_gradchecks(computeSPHLaplacianDefaultGeometryJVP))


if __name__ == "__main__":
    main()
