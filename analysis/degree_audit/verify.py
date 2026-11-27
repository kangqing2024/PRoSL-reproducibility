from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
D=Path(__file__).resolve().parent

def query_ap(q, y, score):
    # Accumulate precision at the end of each tied score group within query.
    order = np.lexsort((-score, q))
    q, y, score = q[order], y[order], score[order]
    ids, start, size = np.unique(q, return_index=True, return_counts=True)
    ends = np.r_[np.flatnonzero((q[1:] != q[:-1]) | (score[1:] != score[:-1])), len(q)-1]
    total = np.r_[0, np.cumsum(y)]
    group = np.searchsorted(start, ends, side="right") - 1
    positives = np.add.reduceat(y, start)
    hit = np.diff(np.r_[0, total[ends+1]])
    precision = (total[ends+1]-total[start[group]]) / (ends-start[group]+1)
    eligible = (positives > 0) & (positives < size)
    return pd.Series(np.bincount(group, weights=precision*hit)[eligible]/positives[eligible], index=ids[eligible])



def fit_mix(vq,vy,vs,vd,s,d):
    vx=np.column_stack([vs,np.log1p(vd)])
    tx=np.column_stack([s,np.log1p(d)])
    mean,sd=vx.mean(0),vx.std(0).clip(1e-12)
    vx=(vx-mean)/sd;tx=(tx-mean)/sd
    def mix(x,w):return (1-w)*x[:,0]+w*x[:,1]
    grid=np.linspace(0,1,51)
    w=max(grid,key=lambda w:query_ap(vq,vy,mix(vx,w)).mean())
    return w,mix(tx,w)

def ci(g,col):
    rng=np.random.default_rng(20261124);b=np.zeros(5000)
    for _,h in g.groupby('fold'):
        x=h[col].to_numpy()*100
        for i in range(0,5000,100):b[i:i+100]+=rng.choice(x,(100,len(x))).mean(1)/3
    return np.quantile(b,[.025,.975])

def main():
    tie=pd.read_csv(D/'tie_queries.csv.gz')
    rows=[];metrics=[]
    for proto in ['CV2','repeat','fresh']:
        for f in [1,2,3]:
            with np.load(D/f'archive_{proto}_{f}.npz') as a:
                w,s=fit_mix(*[a[k] for k in ['vq','vy','vs','vd','s','d']])
                q,p,y=[a[k] for k in ['q','p','y']]
                full=query_ap(q,y,s)
                ref=tie.query("protocol==@proto and fold==@f and method=='archived'").set_index('q').sort_index()
                np.testing.assert_array_equal(full.index,ref.index);np.testing.assert_allclose(full,ref.fusion,atol=1e-10)
                top=[]
                for gene in full.index:
                    ix=np.flatnonzero(q==gene)
                    if len(ix)>10:
                        hits=y[ix[np.lexsort((p[ix],-s[ix]))[:10]]].sum()
                        top.append([hits/10,hits/y[ix].sum()])
                metrics.append([proto,f,w,average_precision_score(y,s),roc_auc_score(y,s),full.mean(),*np.mean(top,axis=0)])
                if proto!='fresh':continue
                with np.load(D/f'controls_{f}.npz') as c:
                    n=int(c['nv'])
                    for k,val,test in [('q','vq','q'),('p','vp','p'),('y','vy','y'),('pop','vd','d')]:
                        np.testing.assert_array_equal(c[k],np.r_[a[val],a[test]])
                    for model in ('bilinear','gcn','sl2mf'):
                        wc,sc=fit_mix(c['q'][:n],c['y'][:n],c[model][:n],c['pop'][:n],c[model][n:],c['pop'][n:])
                        h=pd.DataFrame({'full':full,'control':query_ap(q,y,sc),'raw':query_ap(q,y,c[model][n:])})
                        rows.append(h.assign(model=model,fold=f,w=wc))
    metric=pd.DataFrame(metrics,columns=['protocol','fold','lambda','pooled','auroc','macro','p10','r10'])
    metric.to_csv(D/'metrics.csv',index=False)
    r=pd.concat(rows);r['delta']=r.full-r.control
    results=[]
    for m,g in r.groupby('model'):
        v=g.groupby('fold').mean(numeric_only=True).mean()
        results.append([m,v.raw,v.control,v.delta*100,*ci(g,'delta'),*g.groupby('fold').w.first()])
    matched=pd.DataFrame(results,columns=['model','raw','fused','delta','lo','hi','w1','w2','w3'])
    matched.to_csv(D/'matched.csv',index=False)
    tie['vs_lex']=tie.fusion-tie.lex;tie['vs_pop']=tie.fusion-tie['pop']
    result=[]
    for (p,m),g in tie.groupby(['protocol','method']):
        a=g.groupby('fold').mean(numeric_only=True).mean()
        result.append([p,m,a['pop'],a.lex,a.fusion,a.mixed_tie,a.vs_lex*100,*ci(g,'vs_lex'),a.vs_pop*100,*ci(g,'vs_pop')])
    pd.DataFrame(result,columns=['protocol','design','pop','lex','fusion','mixed_tie','vs_lex','lex_lo','lex_hi','vs_pop','pop_lo','pop_hi']).to_csv(D/'candidate_audit.csv',index=False)
    print(matched.round(5).to_string(index=False))
if __name__=='__main__':main()

