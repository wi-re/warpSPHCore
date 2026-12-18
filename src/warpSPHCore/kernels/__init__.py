from .._backend import BACKEND
if BACKEND == "native":
    from .native import evaluateKernel, KernelEvaluation
    from .host_properties import sphKernelScale, sphKernel_xi
    __all__ = ["evaluateKernel", "KernelEvaluation", "sphKernelScale", "sphKernel_xi"]
else:
    __all__ = []

    from .properties import *
    __all__.extend([
        'sphKernelScale',
        'sphKernelC_d',
        'sphKernelN_H',
        'sphKernel_xi',
        'resolveNormalization',
    ])

    from .gradH import sphKernelDkDh, sphGradientDkDh
    from .laplacian import sphKernelLaplacian
    from .hessian import sphKernelHessian
    from .kernel import sphKernel, sphKernel_ij
    from .gradient import sphKernelGradient, sphKernelGradient_ij
    from .kernelJVP import sphKernelJVP, sphKernelJVP_ij

    __all__.extend([
        'sphKernelDkDh',
        'sphGradientDkDh',
        'sphKernelLaplacian',
        'sphKernelHessian',
        'sphKernel',
        'sphKernel_ij',
        'sphKernelGradient',
        'sphKernelGradient_ij',
        'sphKernelJVP',
        'sphKernelJVP_ij',
    ])
