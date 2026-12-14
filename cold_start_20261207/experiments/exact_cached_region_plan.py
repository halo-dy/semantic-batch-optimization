"""Same discrete CertifiedFilter plan, caching side bounds and vectorizing pairs.

No target/bound/sample grid changes. Strict cost tie order matches scalar search.
"""
import numpy as np


class CachedRegionPlan:
    def _plan(self,order,cum_p,k_pos,t):
        cfg=self.cfg
        m=len(order)
        qs=np.unique(np.linspace(0,m,cfg.q_grid+1).astype(int))
        best=(0,m,0,0,.5)
        best_cost=float(m)
        total=cum_p[-1]
        cache={}
        def options(side,position,size,mass,alpha):
            key=(side,int(position),float(alpha))
            if key in cache:
                return cache[key]
            if not size:
                result=(np.array([0]),np.array([0.]))
            else:
                counts=[v for v in cfg.n_grid if v<.7*size]
                table=self._tables(alpha)
                bounds=[]
                for n in counts:
                    x=self._pred_x(mass/size,n,side=='x')
                    rate=float(table[n][0 if side=='x' else 1][x])
                    bounds.append(self._fpc(rate,x,n,size)*size)
                result=(np.asarray(counts,dtype=int),np.asarray(bounds,dtype=float))
            cache[key]=result
            return result
        for i in qs:
            px=cum_p[i]
            for j in qs[qs>=i]:
                sx,sa=i,m-j
                o_cost=j-i
                if o_cost>=best_cost:
                    continue
                pa=total-cum_p[j]
                po=cum_p[j]-cum_p[i]
                for fraction in cfg.delta_splits if (sx and sa) else (.5,):
                    ax,aa=self._alphas(t.delta,sx,sa,fraction)
                    nx,ux=options('x',i,sx,px,ax)
                    na,la=options('a',j,sa,pa,aa)
                    if not len(nx) or not len(na):
                        continue
                    costs=o_cost+nx[:,None]+na[None,:]
                    T=k_pos+po+la[None,:]
                    missed=np.maximum(ux-px*nx/max(sx,1),0.)[:,None]
                    denominator=T+missed
                    recall=np.divide(T,denominator,out=np.ones_like(denominator),where=denominator!=0)
                    returned=k_pos+po+sa
                    precision=np.ones_like(T) if returned==0 else T/returned
                    feasible=(recall>=t.recall)&(precision>=t.precision)&(costs<best_cost)
                    if not feasible.any():
                        continue
                    masked=np.where(feasible,costs,np.inf)
                    a,b=np.unravel_index(np.argmin(masked),masked.shape)
                    best_cost=float(masked[a,b])
                    best=(int(i),int(j),int(nx[a]),int(na[b]),float(fraction))
        return best
