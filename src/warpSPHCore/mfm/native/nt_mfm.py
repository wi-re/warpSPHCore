"""Native meshless pass adapter; the geometry and closure controllers are shared."""
from dataclasses import dataclass
import torch
from ...native._inputs import prepare_adjacency, prepare_geometry
from ...native._checks import check_execution
from ...autograd.operator_spec import SPHContext,OperatorSpec,ExtraSpec,ExtraKind,RowRole,OutputSpec
from ...native._row_dispatch import output
from .._rate_options import checkedGamma, checkedOrder

_FIELDS = ('rho','vel','pres','gRho','gVel','gP','aRho','aVel','aP','vol','Einv','lam','condBad','beta','kappa','p','cellId','gammas','materials','deviceDt')
_FLOATS = dict(gamma=1.4,dt=0.,psi1=.5,psi2=.25,power=1.,massLimit=.1,closureCap=0.,cfl=.2)
_INTS = dict(mode=0,order=2,timeCentred=1,centred=1,areaCap=0,retry=1,faceGuard=0,n0=1,n1=1,n2=1,p0=0,p1=0,p2=0,rowStart=0)


def _ctx(particles,props,domain,adjacency):
    return SPHContext(particles,props,domain,adjacency)


class PreparedLauncher:
    def __init__(self,context):
        from ...radiusSearch.chunked import ChunkedAdjacency
        if context.adjacency is not None:
            from ..._backend import BACKEND
            if BACKEND == 'warp':
                from ...dataTypes import CompactHashMap
                if isinstance(context.adjacency,CompactHashMap):
                    from dataclasses import replace
                    from ...radiusSearch.native import radiusSearch
                    from ...enumTypes import SupportScheme
                    reference=context.query if context.reference is None else context.reference
                    adjacency=radiusSearch(context.query,context.domain,reference,SupportScheme.SuperSymmetric,backend='native')
                    context=replace(context,adjacency=adjacency)
        self.context=context
        self.useAdjacency=True
        self._chunks=None
        if isinstance(context.adjacency,ChunkedAdjacency):
            from ...autograd.row_dispatch import chunkContexts,validateContext
            communication=context.adjacency.communication
            if communication is None:validateContext(context)
            else:communication.localPhase('prepared:validate',lambda:validateContext(context))
            self._adjacency=context.adjacency
            self._chunks=tuple((interval,PreparedLauncher(local)) for interval,local in chunkContexts(context))
            return
        query=context.query
        reference=query if context.reference is None else context.reference
        self.properties,domain=context.properties,context.domain
        check_execution(query.positions,reference.positions,query.supports,reference.supports,domain.min,domain.max,allow_reverse=True,allow_forward=True)
        geometry=prepare_geometry(query,reference,domain,allow_reverse=True,allow_forward=True)
        adjacency=prepare_adjacency(query,reference,domain,self.properties,context.adjacency)
        from ...native._topology import CSRTopology
        self.topology=CSRTopology(adjacency)
        self.inputs=[*geometry[:4],reference.masses,query.kinds,reference.kinds,*geometry[4:],
                     adjacency.edgeOffsets,adjacency.numNeighbors,adjacency.paddedJ,None,None,None,None]

    def launch(self,spec,**extras):
        if self._chunks is not None:
            check_execution(self.context.query.positions,self.context.query.supports,
                            self.context.domain.min,self.context.domain.max,*extras.values())
            if self.context.adjacency is not self._adjacency:
                raise ValueError('Build a new prepared launcher after replacing its chunked adjacency')
            from ...autograd.row_dispatch import launchRowChunks
            return launchRowChunks(spec,self.context,extras,prepared=self._chunks)
        if hasattr(spec.kernel,'task'):
            return self._launch(spec.kernel.task,extras)
        from ...autograd.operator_spec import launchOperator
        return launchOperator(spec,self.context,**extras)

    def _launch(self,task,extras):
        from ...native._build import build
        from .nt_mfm_ad import active, apply, Options, SUPPORTED_TASKS
        differentiated = active((*self.inputs, *extras.values()))
        if differentiated and task not in SUPPORTED_TASKS:
            raise NotImplementedError('This native meshless pass is forward-only')
        sources = tuple(v for v in (*self.inputs, *extras.values()) if isinstance(v,torch.Tensor))
        extras = dict(extras)
        if isinstance(extras.get('gamma'),torch.Tensor):
            extras['gammas']=extras.pop('gamma')
        if isinstance(extras.get('dt'),torch.Tensor):
            extras['deviceDt']=extras.pop('dt').reshape(1)
        if 'deficient' in extras: extras['condBad'] = extras.pop('deficient')
        unknown = extras.keys()-set(_FIELDS)-_FLOATS.keys()-_INTS.keys()
        if unknown: raise TypeError(f'Unknown meshless arguments: {sorted(unknown)}')
        tensors = [None if extras.get(name) is None else extras[name].contiguous() for name in _FIELDS]
        floats = [float(extras.get(name,default)) for name,default in _FLOATS.items()]
        integers = [int(extras.get(name,default)) for name,default in _INTS.items()]
        if differentiated:
            options=Options(tuple(floats),tuple(integers),int(task),self.properties.kernel.value,self.topology,sources)
            result=apply(options,self.inputs,tensors)
        else:
            result = build().meshless(self.inputs,tensors,floats,integers,int(task),self.properties.kernel.value)
        return result[0] if len(result)==1 else tuple(result)


@dataclass(frozen=True)
class _Kernel:
    task:int
    key:str

    def launch_native(self,context,extras):
        return PreparedLauncher(context)._launch(self.task,extras)


def _declaration(task,name,outputs,fields=(),scalars=(),pair=False):
    extras=[]
    for field in fields:
        role=RowRole.CHUNK if field=='kappa' else RowRole.REFERENCE
        extras.append(ExtraSpec(field,ExtraKind.CHUNK_TENSOR if field=='kappa' else ExtraKind.TENSOR,role))
    extras.extend(ExtraSpec(name,ExtraKind.SCALAR) for name in scalars)
    extras.append(ExtraSpec('rowStart',ExtraKind.SCALAR,RowRole.ROW_START))
    return OperatorSpec(_Kernel(task,'native.mfm.'+name),tuple(outputs),tuple(extras),
                        rowChunked=not pair,queryOnlyCRK=True,blockDim=128)


def _vector(context,extras):return (context.domain.dim,)

def _matrix(context,extras):return (context.domain.dim,context.domain.dim)

_MOMENTS_SPEC=_declaration(0,'moments',[output(),output(_matrix),output(dtype=torch.int32)])
_GRADIENTS_SPEC=_declaration(1,'gradients',[output(_vector),output(_matrix),output(_vector)],('rho','vel','pres','Einv','deficient'))
_LIMITER_SPEC=_declaration(2,'limiter',[output(),output(_vector),output()],('rho','vel','pres','gRho','gVel','gP','beta'))
_CLOSURE_RES_SPEC=_declaration(3,'closure_residual',[output(_vector),output()],('vol','Einv','condBad'),('centred','areaCap'))
_CLOSURE_W_SPEC=_declaration(4,'closure_weights',
    [OutputSpec(dtype=lambda ctx,e:(ctx.query.positions.dtype,()),shape=lambda ctx,e:ctx.adjacency.paddedJ.numel())],
    ('vol','Einv','condBad'),('centred','areaCap','power'),pair=True)
_CLOSURE_MV_SPEC=_declaration(5,'closure_matvec',[output(_vector),output()],('kappa','p'))
_MATVEC_SPEC=_CLOSURE_MV_SPEC
_COARSE_STENCIL_SPEC=_declaration(6,'coarse_stencil',[output(lambda ctx,e:(3**ctx.domain.dim,))],
    ('kappa','cellId'),('n0','n1','n2','p0','p1','p2'))
_FLUX_SPEC=_declaration(7,'flux',[output(),output(_vector),output()],
    ('rho','vel','pres','gRho','gVel','gP','aRho','aVel','aP','vol','Einv','lam','condBad'),
    ('gamma','dt','mode','order','psi1','psi2','power','timeCentred','centred','areaCap','retry','massLimit','faceGuard','closureCap'))
# Material-aware flux uses reference-indexed caloric indices and a replicated
# device timestep. Owned-row dispatch must never slice the latter by particle.
from dataclasses import replace
_MATERIAL_FLUX_SPEC=replace(_FLUX_SPEC,extras=tuple(
    ExtraSpec(e.name,ExtraKind.TENSOR,RowRole.REFERENCE if e.name=='gamma' else RowRole.REPLICATED)
    if e.name in ('gamma','dt') else e for e in _FLUX_SPEC.extras)+
    (ExtraSpec('materials',ExtraKind.TENSOR,RowRole.REFERENCE),))
_TIMESTEP_SPEC=_declaration(8,'timestep',[output()],('rho','vel','pres'),('gamma','cfl'))


def _call(spec,particles,props,domain,adjacency,**extras):
    extras.setdefault('rowStart',0)
    return PreparedLauncher(_ctx(particles,props,domain,adjacency)).launch(spec,**extras)


def mfmMomentsNative(particles,props,domain,adjacency=None):
    return _call(_MOMENTS_SPEC,particles,props,domain,adjacency)


def mfmGradientsNative(particles,props,domain,adjacency,rho,vel,pres,Einv,deficient):
    return _call(_GRADIENTS_SPEC,particles,props,domain,adjacency,rho=rho,vel=vel,pres=pres,Einv=Einv,deficient=deficient.int())


def mfmLimiterNative(particles,props,domain,adjacency,rho,vel,pres,gRho,gVel,gP,beta):
    return _call(_LIMITER_SPEC,particles,props,domain,adjacency,rho=rho,vel=vel,pres=pres,gRho=gRho,gVel=gVel,gP=gP,beta=beta)


def mfmClosureMatvecNative(particles,props,domain,adjacency,kappa,p):
    return _call(_MATVEC_SPEC,particles,props,domain,adjacency,kappa=kappa,p=p)


# Internal shared-controller compatibility; numerical execution is native.
mfmClosureMatvecWarp = mfmClosureMatvecNative


def mfmClosureResidualNative(particles, props, domain, adjacency, vol, Einv, condBad, centred=1, areaCap=0):
    return _call(_CLOSURE_RES_SPEC,particles,props,domain,adjacency,
        vol=vol, Einv=Einv, condBad=condBad, centred=int(centred), areaCap=int(areaCap), rowStart=0)


def mfmClosureWeightsNative(particles, props, domain, adjacency, vol, Einv, condBad, power, centred=1, areaCap=0):
    return _call(_CLOSURE_W_SPEC,particles,props,domain,adjacency,
        vol=vol, Einv=Einv, condBad=condBad, centred=int(centred), areaCap=int(areaCap), power=power, rowStart=0)


def mfmFluxNative(
        particles, props, domain, adjacency, rho, vel, pres, gRho, gVel, gP, aRho, aVel, aP, vol, Einv, lam,
                condBad, gamma, dt, mode, order, psi1, psi2, power, timeCentred, centred=1, areaCap=0, retry=1,
                massLimit=0.1, faceGuard=0, closureCap=0.0, materials=None):
    if not isinstance(gamma, torch.Tensor):
        gamma = checkedGamma(gamma, particles.positions.dtype)
    order = checkedOrder(order)
    material = materials is not None or isinstance(gamma,torch.Tensor) or isinstance(dt,torch.Tensor)
    if material:
        if materials is None:materials=torch.zeros_like(rho,dtype=torch.int32)
        if not isinstance(gamma,torch.Tensor):gamma=torch.full_like(rho,gamma)
        if not isinstance(dt,torch.Tensor):dt=rho.new_tensor([dt])
    return _call(_MATERIAL_FLUX_SPEC if material else _FLUX_SPEC,particles,props,domain,adjacency,
                rho=rho, vel=vel, pres=pres, gRho=gRho, gVel=gVel, gP=gP, aRho=aRho, aVel=aVel, aP=aP,
        vol=vol, Einv=Einv, lam=lam, condBad=condBad, gamma=gamma, dt=dt, mode=int(mode), order=order,
        psi1=psi1, psi2=psi2, power=power, timeCentred=int(timeCentred), centred=int(centred),
        areaCap=int(areaCap), retry=int(retry), massLimit=massLimit, faceGuard=int(faceGuard),
        closureCap=closureCap, rowStart=0, **({'materials':materials} if material else {}))


def mfmTimestepNative(particles, props, domain, adjacency, rho, vel, pres, gamma, cfl):
    return _call(_TIMESTEP_SPEC,particles,props,domain,adjacency,
        rho=rho, vel=vel, pres=pres, gamma=gamma, cfl=cfl, rowStart=0)


def mfmCoarseStencilNative(particles, props, domain, adjacency, kappa, cellId, n, periodic):
    return _call(_COARSE_STENCIL_SPEC,particles,props,domain,adjacency,
                kappa=kappa, cellId=cellId, n0=int(n[0]), n1=int(n[1]), n2=int(n[2]), p0=int(periodic[0]),
        p1=int(periodic[1]), p2=int(periodic[2]), rowStart=0)
