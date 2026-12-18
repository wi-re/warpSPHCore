#!/usr/bin/env python3
"""Check the Dot Laplacian geometry JVP with renormalization correction."""

from _gradcheck_laplacian_corrections import run_renorm_gradchecks
from warpSPHCore.coreOperations.wp_laplacianJVP import computeSPHLaplacianDotGeometryJVP


def main():
    raise SystemExit(run_renorm_gradchecks(computeSPHLaplacianDotGeometryJVP))


if __name__ == "__main__":
    main()
