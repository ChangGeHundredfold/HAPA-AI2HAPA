"""DPA's explicitly authorized primary LP solver: one MOSEK optimize call."""
import math,time
import numpy as np
import mosek
from .pure_dual import project_np


def lp_gap(A,r,y,ell,p):
    p=project_np(p);ld=np.longdouble
    aa,rr,yy,ll,pp=(np.asarray(v,dtype=ld) for v in [A,r,y,ell,p])
    b=ll-aa.T@pp
    lower=pp@rr+b.min();upper=np.max(rr-aa@yy)+ll@yy
    scale=1+np.max(np.abs(aa))+np.max(np.abs(rr))+np.max(np.abs(ll))+abs(lower)+abs(upper)
    guard=(64*np.finfo(float).eps+32*np.finfo(ld).eps*(len(y)+len(p)+1))*scale
    lo,hi=float(lower-guard),float(upper+guard)
    return dict(p=p,lower=lo,upper=hi,gap_upper=max(0.,hi-lo),roundoff_guard=float(guard),
                bound_kind='feasible_LP_primal_dual_bound_no_solver_fallback')


class PrimaryLP:
    def __init__(self,A,r,*,max_iter=100000,inner_seconds=120.):
        self.A=np.asarray(A,dtype=float);self.r=np.asarray(r,dtype=float)
        self.m,self.n=self.A.shape;self.inner_seconds=float(inner_seconds);self.closed=False
        self.env=mosek.Env();self.task=self.env.Task(0,0);task=self.task
        task.putintparam(mosek.iparam.num_threads,1)
        task.putintparam(mosek.iparam.optimizer,mosek.optimizertype.intpnt)
        # Do not run a simplex basis-identification solve after the interior solve.
        task.putintparam(mosek.iparam.intpnt_basis,mosek.basindtype.never)
        task.putintparam(mosek.iparam.intpnt_max_iterations,int(max_iter))
        task.appendvars(self.n+1);task.appendcons(self.m+1)
        task.putvarboundslice(0,self.n,[mosek.boundkey.lo]*self.n,[0.]*self.n,[0.]*self.n)
        task.putvarbound(self.n,mosek.boundkey.fr,0.,0.)
        for i in range(self.m):
            task.putarow(i,list(range(self.n+1)),[*self.A[i],1.])
            task.putconbound(i,mosek.boundkey.lo,float(self.r[i]),0.)
        task.putarow(self.m,list(range(self.n)),[1.]*self.n)
        task.putconbound(self.m,mosek.boundkey.fx,1.,1.)
        task.putobjsense(mosek.objsense.minimize)

    def solve(self,center,linear,tau,target=1e-8,deadline=None):
        started=time.perf_counter()
        if tau!=0:raise ValueError('PrimaryLP is exclusively the declared tau=0 backend')
        ell=np.asarray(linear,dtype=float);y=project_np(np.asarray(center,dtype=float))
        if ell.shape!=(self.n,) or not np.all(np.isfinite(ell)) or target<=0:raise ValueError('Invalid LP')
        p=np.full(self.m,1/self.m);bound=lp_gap(self.A,self.r,y,ell,p)
        limit=min(started+self.inner_seconds,deadline if deadline is not None else math.inf)
        remaining=limit-time.perf_counter();iterations=calls=0;status='accuracy_not_met';details={}
        if remaining<=0:status='deadline'
        else:
            scale=1+float(np.max(abs(self.r)))+float(np.max(abs(ell)))
            rel=max(1e-14,min(1e-10,float(target)/(100*scale)))
            task=self.task
            task.putcslice(0,self.n+1,[*ell,1.])
            task.putdouparam(mosek.dparam.intpnt_tol_rel_gap,rel)
            task.putdouparam(mosek.dparam.intpnt_tol_pfeas,1e-12)
            task.putdouparam(mosek.dparam.intpnt_tol_dfeas,1e-12)
            task.putdouparam(mosek.dparam.optimizer_max_time,remaining)
            try:
                calls=1;code=task.optimize()
                iterations=int(task.getintinf(mosek.iinfitem.intpnt_iter))
                details.update(termination_code=str(code),relative_gap_tolerance=rel)
                if task.solutiondef(mosek.soltype.itr):
                    raw=np.asarray(task.getxx(mosek.soltype.itr))[:self.n]
                    dual=np.asarray(task.gety(mosek.soltype.itr))[:self.m]
                    if np.all(np.isfinite(raw)) and np.all(np.isfinite(dual)):
                        y=project_np(raw);bound=lp_gap(self.A,self.r,y,ell,dual)
                        details.update(native_solution_status=str(task.getsolsta(mosek.soltype.itr)),
                            native_primal_objective=task.getprimalobj(mosek.soltype.itr),
                            native_dual_objective=task.getdualobj(mosek.soltype.itr),
                            primal_feasibility_repair_norm=float(np.linalg.norm(y-raw)))
                        if bound['gap_upper']<=target:status='target_met'
            except mosek.Error as exc:status='solver_error';details['error']=str(exc)
            if time.perf_counter()>limit:status='deadline'
        return y,dict(bound,target=float(target),target_met=status=='target_met',status=status,
            iterations=iterations,backend='mosek_sole_primary_lp',seconds=time.perf_counter()-started,
            optimize_calls=calls,solver_retries=0,fallback_calls=0,vertex_candidate_checks=0,active_face_solves=0,
            feasible=bool(y.min()>=0 and abs(math.fsum(y)-1)<1e-13),**details)

    def close(self):
        if not self.closed:
            self.task.__exit__(None,None,None);self.env.__exit__(None,None,None);self.closed=True
