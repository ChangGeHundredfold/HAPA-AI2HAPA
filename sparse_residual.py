import math
import numpy as np
from sparse_recovery.common import matvec,rmatvec
from sparse_recovery.model import numerator_phi,denominator_g,subgradient_topk_abs
from sparse_recovery.metrics import _prox_l1_box

def stable_residual(instance,x,tau):
    theta=numerator_phi(x,instance.G,instance.y,instance.gamma)/denominator_g(x,instance.gamma,instance.k)
    grad=rmatvec(instance.G,matvec(instance.G,x)-instance.y)
    base=x-grad/tau;shift=theta*instance.gamma/tau
    off=_prox_l1_box(base,instance.gamma/tau,instance.vartheta)
    plus=_prox_l1_box(base+shift,instance.gamma/tau,instance.vartheta)
    minus=_prox_l1_box(base-shift,instance.gamma/tau,instance.vartheta)
    on=np.where(x>0,plus,np.where(x<0,minus,np.where(abs(x-plus)>=abs(x-minus),plus,minus)))
    selected=np.zeros(x.size,dtype=bool)
    k=max(0,min(int(instance.k),x.size))
    if k:
        threshold=np.sort(abs(x))[-k]
        selected=abs(x)>threshold
        ties=np.flatnonzero(abs(x)==threshold);remaining=k-int(selected.sum())
        gain=(tau*(x-on))**2-(tau*(x-off))**2
        order=np.lexsort((ties,-gain[ties]));selected[ties[order[:remaining]]]=True
    vector=tau*(x-np.where(selected,on,off))
    return float(np.linalg.norm(vector))


def sparse_branch_diagnostics(instance, x, tau):
    magnitudes = np.abs(x)
    k = int(instance.k)
    cutoff = float(np.partition(magnitudes, x.size-k)[-k])
    tied = int(np.count_nonzero(magnitudes == cutoff))
    selected_ties = k - int(np.count_nonzero(magnitudes > cutoff))
    count = math.comb(tied, selected_ties) * (2**selected_ties if cutoff == 0 else 1)

    theta = numerator_phi(x, instance.G, instance.y, instance.gamma) / denominator_g(x, instance.gamma, k)
    grad = rmatvec(instance.G, matvec(instance.G, x) - instance.y)
    branch = instance.gamma * subgradient_topk_abs(x, k)
    prox = _prox_l1_box(x - (grad - theta*branch)/tau, instance.gamma/tau, instance.vartheta)
    residual = float(np.linalg.norm(tau*(x-prox)))
    return dict(active_branch_count=count, cutoff_ties=tied, cutoff_abs=cutoff,
                selected_branch_residual=residual)

