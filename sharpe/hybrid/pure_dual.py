"""Pure pairwise / projected-gradient dual ascent for tau>0, no fallback.

Only simplex projections, gradients, scalar line searches and the shared
primal-dual gap test are used. No vertex/face KKT candidate, conic solver,
ADMM or Newton system is called by either inner algorithm.
"""
import time
import math
import numpy as np
from numba import njit


@njit(cache=True)
def project(v):
    q=v-np.max(v);order=np.sort(q)[::-1];s=0.;threshold=0.
    for k in range(len(v)):
        s+=order[k];t=(s-1.)/(k+1)
        if order[k]>t:threshold=t
    y=np.maximum(q-threshold,0.)
    total=0.;correction=0.;largest=0
    for k in range(len(y)):
        if y[k]>y[largest]:largest=k
        z=y[k]-correction;t=total+z;correction=(t-total)-z;total=t
    y[largest]+=1.-total
    return y


@njit(cache=True)
def state(A,B,r,u,ell,p,tau):
    m,n=A.shape;w=np.empty(n)
    for k in range(n):
        ap=0.
        for i in range(m):ap+=B[i,k]*p[i]
        w[k]=u[k]+(ap-ell[k])/tau
    y=project(w);grad=np.empty(m)
    for i in range(m):
        value=r[i]
        for k in range(n):value-=A[i,k]*y[k]
        grad[i]=value
    d=np.dot(p,grad)
    for k in range(n):d+=ell[k]*y[k]+tau*.5*(y[k]-u[k])**2
    gap=np.max(grad)-np.dot(p,grad)
    return y,grad,d,w,gap


@njit(cache=True)
def transfer(p,plus,minus,alpha):
    """A simplex edge update, preserving exact zero coordinates."""
    newp=p.copy();newp[plus]+=alpha;newp[minus]-=alpha
    if alpha==p[minus]:newp[minus]=0.
    total=0.;correction=0.
    for k in range(len(p)):
        value=newp[k]-correction;t=total+value;correction=(t-total)-value;total=t
    newp[int(np.argmax(newp))]+=1.-total
    return newp


@njit(cache=True)
def pairwise_chunk(A,B,r,u,ell,p0,tau,target,budget):
    p=p0.copy();trials=0
    y,grad,d,w,gap=state(A,B,r,u,ell,p,tau)
    for iteration in range(budget):
        if gap<=target*.5:return y,p,iteration,trials,gap,0
        plus=int(np.argmax(grad));minus=-1;minimum=np.inf
        for q in range(len(p)):
            if p[q]>0. and grad[q]<minimum:minimum=grad[q];minus=q
        slope0=grad[plus]-grad[minus]
        if plus==minus or slope0<=0.:return y,p,iteration,trials,gap,1
        maximum=p[minus]
        direction=(B[plus]-B[minus])/tau;adiff=A[plus]-A[minus]
        yend=project(w+maximum*direction)
        slope_end=r[plus]-r[minus]-np.dot(adiff,yend);trials+=1
        alpha=maximum
        if slope_end<0.:
            lo=0.;hi=maximum;alpha=maximum*slope0/(slope0-slope_end)
            for line in range(64):
                yy=project(w+alpha*direction)
                slope=r[plus]-r[minus]-np.dot(adiff,yy);trials+=1
                if abs(slope)<=1e-13 or hi-lo<=4*np.finfo(np.float64).eps*(1+maximum):break
                if slope>0.:lo=alpha
                else:hi=alpha
                count=0;sumv=0.;sumv2=0.
                for k in range(len(y)):
                    if yy[k]>0.:count+=1;sumv+=adiff[k];sumv2+=adiff[k]**2
                curvature=max(0.,sumv2-sumv*sumv/count)/tau
                guess=alpha+slope/curvature if curvature>1e-20 else (lo+hi)/2
                alpha=guess if lo+1e-6*(hi-lo)<guess<hi-1e-6*(hi-lo) else (lo+hi)/2
        newp=transfer(p,plus,minus,alpha)
        newy,newgrad,nd,neww,newgap=state(A,B,r,u,ell,newp,tau)
        for line in range(30):
            if nd>=d-32*np.finfo(np.float64).eps*(1+abs(d)):break
            alpha*=.5;newp=transfer(p,plus,minus,alpha)
            newy,newgrad,nd,neww,newgap=state(A,B,r,u,ell,newp,tau);trials+=1
        if np.max(np.abs(newp-p))==0.:return y,p,iteration,trials,gap,1
        p=newp
        y,grad,d,w,gap=newy,newgrad,nd,neww,newgap
    return y,p,budget,trials,gap,0


@njit(cache=True)
def pg_chunk(A,B,r,u,ell,p0,tau,target,budget,L0,global_L,adaptive):
    p=p0.copy();L=L0;trials=0
    for iteration in range(budget):
        y,grad,d,w,gap=state(A,B,r,u,ell,p,tau)
        if gap<=target*.5:return y,p,iteration,trials,gap,0,L
        trial_L=max(global_L*1e-12,L*.5) if adaptive else global_L
        newp=p.copy()
        for line in range(60 if adaptive else 1):
            newp=project(p+(grad-np.mean(grad))/trial_L)
            newy,_,nd,_,_=state(A,B,r,u,ell,newp,tau);trials+=1
            step=newp-p
            # Evaluate d(p+s)-d(p)-grad(d(p))@s without subtracting
            # two almost equal dual objective values. The expression below
            # is the same quadratic lower-model test, including normal terms
            # when the recovered primal simplex face changes.
            dy=newy-y;normal=tau*(y-w);normal-=np.min(normal)
            remainder=0.;magnitude=0.
            for k in range(len(y)):
                astep=0.
                for i in range(len(p)):astep+=B[i,k]*step[i]
                first=normal[k]*dy[k];second=-astep*dy[k];third=.5*tau*dy[k]**2
                remainder+=first+second+third;magnitude+=abs(first)+abs(second)+abs(third)
            model=.5*trial_L*np.dot(step,step)
            tolerance=64*np.finfo(np.float64).eps*(magnitude+model)
            if not adaptive or remainder+model>=-tolerance:break
            trial_L*=2.
        if np.max(np.abs(newp-p))==0.:return y,p,iteration,trials,gap,1,trial_L
        p=newp;L=trial_L
    y,grad,d,w,gap=state(A,B,r,u,ell,p,tau)
    return y,p,budget,trials,gap,0,L


def project_np(v):
    q=np.asarray(v,dtype=float)-np.max(v);ordered=np.sort(q)[::-1]
    cs=np.cumsum(ordered,dtype=np.longdouble)-1
    count=np.flatnonzero(ordered-cs/np.arange(1,len(q)+1)>0)[-1]
    y=np.maximum(q-float(cs[count]/(count+1)),0.)
    y[int(np.argmax(y))]+=1.-math.fsum(y)
    return y


class GapData:
    """Immutable per-method/input matrices, preserving extended precision."""
    def __init__(self,A,r):
        self.A=np.array(A,dtype=float,order='C',copy=True)
        self.r=np.array(r,dtype=float,order='C',copy=True)
        self.A.setflags(write=False);self.r.setflags(write=False)
        self.aa=np.asarray(self.A,dtype=np.longdouble)
        self.rr=np.asarray(self.r,dtype=np.longdouble)
        self.aa.setflags(write=False);self.rr.setflags(write=False)
        self.scale_base=1+np.max(np.abs(self.rr))+np.max(np.abs(self.aa))


def gap_bound(A,r,y,u,ell,tau,p,*,prepared=None):
    p=project_np(p);ld=np.longdouble
    if prepared is None:
        aa,rr,yy,uu,ll,pp=(np.asarray(v,dtype=ld) for v in [A,r,y,u,ell,p])
    else:
        aa,rr=prepared.aa,prepared.rr
        yy,uu,ll,pp=(np.asarray(v,dtype=ld) for v in [y,u,ell,p])
    ps=np.flatnonzero(pp)
    ap=aa[int(ps[0])] if len(ps)==1 and pp[ps[0]]==1 else aa.T@pp
    b=ll-ap
    z=project_np(np.asarray(uu-(b-b.min())/ld(tau),dtype=float)).astype(ld)
    qz=b@z+ld(tau)/2*np.sum((z-uu)**2);gz=b+ld(tau)*(z-uu)
    lower=pp@rr+qz+gz.min()-gz@z
    ys=np.flatnonzero(yy)
    ay=aa[:,int(ys[0])] if len(ys)==1 and yy[ys[0]]==1 else aa@yy
    upper=np.max(rr-ay)+ll@yy+ld(tau)/2*np.sum((yy-uu)**2)
    base=1+np.max(np.abs(rr))+np.max(np.abs(aa)) if prepared is None else prepared.scale_base
    scale=base+np.max(np.abs(ll))+abs(upper)+abs(lower)+ld(tau)*np.sum((yy-uu)**2)
    guard=64*np.finfo(float).eps*scale+32*np.finfo(ld).eps*(len(y)+len(p)+1)*scale
    lo,hi=float(lower-guard),float(upper+guard)
    return dict(p=p,lower=lo,upper=hi,gap_upper=max(0.,hi-lo),roundoff_guard=float(guard),
                bound_kind='roundoff_guarded_lagrangian_no_solver_fallback')


class PureDualOracle:
    def __init__(self,A,r,*,method='pairwise',max_iter=100000,max_seconds=2.,warm_start=True,prepared_gap=None):
        start=time.perf_counter()
        if prepared_gap is not None and (A is not prepared_gap.A or r is not prepared_gap.r):
            raise ValueError('Prepared matrices must belong to this immutable oracle snapshot')
        self.gap_data=GapData(A,r) if prepared_gap is None else prepared_gap
        self.A,self.r=self.gap_data.A,self.gap_data.r
        self.m,self.n=self.A.shape
        self.B=np.ascontiguousarray(self.A-self.A.mean(axis=1,keepdims=True))
        self.lipschitz_numerator=None if method=='pairwise' else max(float(np.linalg.eigvalsh(self.B@self.B.T)[-1]),np.finfo(float).eps)
        self.method=method;self.max_iter=int(max_iter);self.max_seconds=float(max_seconds)
        if method not in ['pairwise','pg_fixed','pg_backtracking']:raise ValueError('unknown pure method')
        self.warm_start=warm_start;self.previous_p=None;self.last_query=None;self.events=[]
        self.setup_seconds=time.perf_counter()-start

    def solve(self,center,linear,tau,target=1e-8,deadline=None,p0=None):
        start=time.perf_counter()
        if tau<=0:raise ValueError('Smooth dual requires tau>0; tau=0 LP is unsupported, never dispatched to another solver')
        u=np.ascontiguousarray(center,dtype=float);ell=np.ascontiguousarray(linear,dtype=float)
        if u.shape!=(self.n,) or ell.shape!=(self.n,) or target<=0:raise ValueError('invalid subproblem')
        p=project_np(p0) if p0 is not None else self.previous_p.copy() if self.warm_start and self.previous_p is not None else np.full(self.m,1/self.m)
        self.last_query=dict(center=u.copy(),linear=ell.copy(),tau=float(tau),target=float(target),p0=p.copy())
        limit=min(start+self.max_seconds,deadline if deadline is not None else math.inf)
        iterations=trials=checks=0;status='iteration_limit';raw_target=target
        L=0. if self.method=='pairwise' else self.lipschitz_numerator/tau
        y=project_np(u);bound=None
        while iterations<self.max_iter:
            if time.perf_counter()>=limit:status='deadline';break
            budget=min(64,self.max_iter-iterations)
            if self.method=='pairwise':
                y,p,count,line,estimate,stuck=pairwise_chunk(self.A,self.B,self.r,u,ell,p,float(tau),raw_target,budget)
            else:
                y,p,count,line,estimate,stuck,L=pg_chunk(self.A,self.B,self.r,u,ell,p,float(tau),raw_target,budget,L,self.lipschitz_numerator/tau,self.method=='pg_backtracking')
            iterations+=count;trials+=line
            y=project_np(y);bound=gap_bound(self.A,self.r,y,u,ell,tau,p,prepared=self.gap_data);checks+=1
            if bound['gap_upper']<=target:
                status='target_met' if time.perf_counter()<=limit else 'deadline';break
            if stuck or count==0:
                status='numerical_stagnation';break
            if estimate<=raw_target*.5:raw_target*=.1
        if bound is None:
            # Required for zero budgets or a deadline before the first chunk.
            bound=gap_bound(self.A,self.r,y,u,ell,tau,p,prepared=self.gap_data)
        self.previous_p=bound['p'].copy()
        info=dict(bound,target=float(target),target_met=status=='target_met',status=status,iterations=iterations,
                  backend='pure_'+self.method,line_search_trials=trials,gap_checks=checks,seconds=time.perf_counter()-start,
                  fallback_calls=0,vertex_candidate_checks=0,active_face_solves=0,feasible=bool(np.min(y)>=0 and abs(math.fsum(y)-1)<1e-13))
        self.events.append({k:v for k,v in info.items() if k!='p'})
        return y,info

    def close(self):pass


def prepare():
    start=time.perf_counter();A=np.array([[.1,.8],[.9,.2]]);B=A-A.mean(axis=1,keepdims=True)
    args=(A,B,np.array([1.,1.]),np.array([.5,.5]),np.zeros(2),np.array([.5,.5]),.3,1e-8,2)
    pairwise_chunk(*args);pg_chunk(*args,2.,2.,False);pg_chunk(*args,2.,2.,True)
    # Actual oracle arrays are immutable: precompile those signatures too.
    prepared=GapData(A,args[2])
    immutable=(prepared.A,B,prepared.r,*args[3:])
    pairwise_chunk(*immutable);pg_chunk(*immutable,2.,2.,False);pg_chunk(*immutable,2.,2.,True)
    return dict(common_jit_preparation_seconds=time.perf_counter()-start,excluded_from_solver_times=True)
