CF_NAMES=tuple(f'{kind}_{context}' for kind in ('iuf','weighted7d')
               for context in ('anchor','latest','recent_max','recent_mean','intent'))
@lru_cache(maxsize=2)
def cf_banks(m,day):
    cat,ev=market_data(m)
    cut=day*DAY
    h=to_events(ev.filter(pl.col('t')<cut))
    users,rows=np.unique(h['u'],return_inverse=True)
    shape=(len(users),len(cat))
    binary=csr_matrix((np.ones(len(rows),'f4'),(rows,h['i'])),shape=shape)
    binary.data.fill(1.)
    degree=np.asarray(binary.sum(axis=0)).ravel()
    iuf=1/np.log1p(np.maximum(1,np.diff(binary.indptr))).astype('f4')
    binary.data*=np.repeat(np.sqrt(iuf),np.diff(binary.indptr))
    binary.data/=np.sqrt(np.maximum(1,degree))[binary.indices]
    keep=h['t']>=cut-7*DAY
    recent=h[keep]
    strength=np.choose(recent['e']-1,[1.,3.,5.])*np.exp((recent['t'].astype('f8')-cut)/(3*DAY))
    weighted=csr_matrix((strength.astype('f4'),(rows[keep],recent['i'])),shape=shape)
    scale=np.sqrt(np.asarray(weighted.power(2).sum(axis=0)).ravel())
    weighted.data/=np.maximum(scale[weighted.indices],1e-8)
    return tuple((x.T.tocsr(),x) for x in (binary,weighted))

def cf_features(d):
    banks=cf_banks(int(d['market'][0]),int(d['cf_day']))
    out=np.zeros((*d['ci'].shape,len(CF_NAMES)),'f4')
    ids=d['item_map']
    for j,(a,h,e,ci) in enumerate(zip(d['a'],d['hi'],d['e'],d['ci'])):
        valid=ci>=0
        cand=ids[ci[valid]]
        other=(h>=0)&(h!=a)
        recent=list(dict.fromkeys(h[other].tolist()))[:5]
        intent=h[other&((e[:,1]>0)|(e[:,2]>0))]
        seeds=ids[[int(a),*recent,*intent[:1].tolist()]]
        for k,(bank,by_user) in enumerate(banks):
            sims=(bank[seeds]@by_user).tocsr()[:,cand].toarray()
            sims[seeds[:,None]==cand]=0
            p=5*k
            out[j,valid,p]=sims[0]
            if recent:
                z=sims[1:1+len(recent)]
                out[j,valid,p+1]=z[0]
                out[j,valid,p+2]=z.max(axis=0)
                out[j,valid,p+3]=z.mean(axis=0)
            if len(intent):out[j,valid,p+4]=sims[-1]
    assert np.isfinite(out).all()
    return out
