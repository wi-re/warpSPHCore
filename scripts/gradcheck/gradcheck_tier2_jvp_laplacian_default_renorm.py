#!/usr/bin/env python3
"""Check the Default Laplacian geometry JVP with renormalization correction."""

from _gradcheck_laplacian_corrections import run_renorm_gradchecks
from warpSPHCore.coreOperations.wp_laplacianJVP import computeSPHLaplacianDefaultGeometryJVP


def main():
    raise SystemExit(run_renorm_gradchecks(computeSPHLaplacianDefaultGeometryJVP))


if __name__ == "__main__":
    main()
