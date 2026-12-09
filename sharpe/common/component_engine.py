"""Exact-value reuse, reset per method run, shared by all six implementations."""
import numpy as np


class ComponentEngine:
    def __init__(self,A,r,C,enabled=True,capacity=4):
        self.A,self.r,self.C=A,r,C
        self.enabled=enabled;self.capacity=capacity;self.entries=[]
        self.requests=self.evaluations=self.reuses=self.vertex_evaluations=0

    def evaluate(self,x):
        self.requests+=1
        if self.enabled:
            for i,(point,value) in enumerate(self.entries):
                if np.array_equal(point,x):
                    self.reuses+=1;self.entries.append(self.entries.pop(i));return value
        self.evaluations+=1
        support=np.flatnonzero(x)
        if self.enabled and len(support)==1 and x[support[0]]==1.:
            k=int(support[0]);cx=self.C[:,:,k].copy();values=self.C[:,k,k].copy()
            numerator=float(np.max(self.r-self.A[:,k]));self.vertex_evaluations+=1
        else:
            cx=np.einsum('aij,j->ai',self.C,x,optimize=False)
            values=cx@x;numerator=float(np.max(self.r-self.A@x))
        denominator=float(values.max())
        if not np.isfinite(numerator+denominator) or denominator<=0:
            raise ValueError('Ratio requires finite numerator and positive denominator')
        value=(numerator,denominator,values,cx)
        if self.enabled:
            self.entries.append((np.asarray(x).copy(),value))
            if len(self.entries)>self.capacity:self.entries.pop(0)
        return value

    def objective(self,x):
        n,d,_,_=self.evaluate(x);return n/d

    def stats(self):
        return {'component_requests':self.requests,'component_evaluations':self.evaluations,
                'component_reuses':self.reuses,'exact_vertex_evaluations':self.vertex_evaluations}
