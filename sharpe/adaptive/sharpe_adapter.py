"""Sharpe decomposition from Section 8.3 for the common Algorithm 8.1 loop."""
import time
import numpy as np
from engine import run,resolve_config
from primitives import make_instance,quads,project_simplex,prox_linf_modified
from component_engine import ComponentEngine


class SharpeModel:
    projection_kind='simplex'
    def __init__(self,A,r,C,x0=None,*,s=.01,reuse_components=True):
        self.A,self.r,self.C=(np.asarray(a,dtype=float) for a in [A,r,C])
        A,r,C=self.A,self.r,self.C
        if A.ndim!=2 or r.shape!=(A.shape[0],) or C.ndim!=3 or C.shape[1:]!=(A.shape[1],A.shape[1]):raise ValueError('Invalid Sharpe dimensions')
        if not all(np.all(np.isfinite(a)) for a in [A,r,C]) or not(np.isfinite(s) and s>0):raise ValueError('Invalid data or splitting parameter')
        self.x0=np.full(A.shape[1],1./A.shape[1]) if x0 is None else np.asarray(x0,dtype=float).copy()
        if self.x0.shape!=(A.shape[1],) or np.any(self.x0<0) or abs(self.x0.sum()-1)>1e-10:raise ValueError('Invalid simplex initial point')
        self.s=float(s);self.sigma_A_squared=float(np.linalg.norm(A,2)**2);self.L_h=s*self.sigma_A_squared
        self.engine=ComponentEngine(A,r,C,enabled=reuse_components)
        self.ax_point=None;self.ax_value=None;self.ax_products=0;self.adjoint_products=0;self.selected_branch=None
    def _ax(self,x):
        if self.ax_point is None or not np.array_equal(x,self.ax_point):
            self.ax_point=np.array(x,copy=True);self.ax_value=self.A@x;self.ax_products+=1
        return self.ax_value
    def objective(self,x):return self.engine.objective(x)
    def denominator(self,x):return self.engine.evaluate(x)[1]
    def denominator_subgrad(self,x):
        value=self.engine.evaluate(x);self.selected_branch=int(np.argmax(value[2]))
        return 2*value[3][self.selected_branch]
    def state(self,x,gamma):
        ax=self._ax(x);prox=prox_linf_modified(ax,self.r,gamma,self.s);z=(ax-prox)/gamma
        psi_base=float(np.max(np.abs(self.r-prox))+.5*self.s*(prox@prox)+.5/gamma*np.sum((prox-ax)**2)-.5*self.s*(ax@ax))
        return z,psi_base
    def smooth_grad(self,x):
        self.adjoint_products+=1
        return -self.s*(self.A.T@self._ax(x))
    def adjoint(self,z):
        self.adjoint_products+=1
        return self.A.T@z
    def projection(self,v):return project_simplex(v)
    def stats(self):return dict(**self.engine.stats(),A_products=self.ax_products,Aadj_products=self.adjoint_products)


def run_adaptive_sharpe(A,r,C,config=None):
    started=time.perf_counter();raw=dict(config or {})
    s=raw.pop('s',.01);reuse=raw.pop('reuse_components',True)
    x0=raw.get('x0',None)
    model=SharpeModel(A,r,C,x0,s=s,reuse_components=reuse)
    result=run(model,raw,start_time=started)
    result['parameters'].update(s=float(s),reuse_components=bool(reuse),
        decomposition='g(v)=||r-v||inf+s/2||v||²;h(x)=-s/2||Ax||²',
        projection_backend='closed_form_simplex_sort')
    # Presentation diagnostics occur only after the shared timer has stopped.
    x=result['x'];numerator=float(np.max(model.r-model.A@x));denominator=float(np.max(quads(x,model.C)))
    result.update(original_objective=numerator/denominator,numerator=numerator,denominator=denominator,
        simplex_violation=float(abs(x.sum()-1)+np.maximum(-x,0).sum()),nonzero_weights=int(np.sum(x>1e-8)))
    return result


run_method=run_adaptive_sharpe
