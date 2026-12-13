import argparse
from pathlib import Path
import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import randomized_svd
from catboost import CatBoostClassifier, CatBoostRanker
from retrieval_bench import DAY, DAYS, EVENT, split, interactions, top, sparse_top, atomic_json


def als_step(x, factors):
    d = factors.shape[1]
    base = factors.T @ factors + .1 * np.eye(d, dtype='f4')
    outer = (factors[:, :, None] * factors[:, None, :]).reshape(len(factors), d*d)
    result = np.empty((x.shape[0], d), dtype='f4')
    for start in range(0, len(result), 4096):
        block = x[start:start+4096]
        gram = (block @ outer).reshape(-1, d, d) + base
        block.data += 1
        rhs = block @ factors
        result[start:start+len(rhs)] = np.linalg.solve(gram, rhs[..., None])[..., 0]
    return result


def factorize(x):
    active = np.unique(x.indices)
    small = x[:, active].tocsr()
    rank = min(32, *small.shape)
    u, s, v = randomized_svd(small, n_components=rank, n_iter=3, random_state=42)
    conf = small * 20
    items = np.random.default_rng(42).normal(0, .05, (len(active), 16)).astype('f4')
    for _ in range(5):
        users = als_step(conf, items)
        items = als_step(conf.T.tocsr(), users)
    return active, (u*s, v.T), (users, items)


def features(hist, queries, pool, ids, day):
    h = np.empty(len(hist), EVENT)
    for key in EVENT.names:
        h[key] = hist[key].to_numpy()
    cut = day * DAY
    n = len(ids)
    users, x = interactions(h, n, cut)
    active, svd, als = factorize(x)
    binary = x.copy()
    binary.data.fill(1)
    degree = np.asarray(binary.sum(0)).ravel()
    head = np.sort(active[np.argsort(-degree[active], kind="stable")[:2000]])
    gram = (binary[:,head].T @ binary[:,head]).toarray().astype(float)
    gram.flat[::len(head)+1] += 100
    precision = np.linalg.inv(gram)
    ease = -precision / np.diag(precision)
    np.fill_diagonal(ease, 0)
    weights = 1 / np.maximum(degree, 1)**.6
    user_norm = normalize(x)
    unit = normalize(x, axis=0).tocsr()
    lengths = np.asarray(x.sum(1)).ravel()
    bm = x.copy()
    bm.data *= 2.2 / (bm.data + np.repeat(1.2*(.25+.75*lengths/lengths.mean()), np.diff(x.indptr)))
    bm = bm.multiply(np.log1p((n+.5)/(1+np.diff(x.indptr)))[:,None]).tocsr()
    walk = normalize(binary.T, norm='l1').tocsr()
    back = normalize(binary, norm='l1')
    contact = csr_matrix(((h['e']==3).astype('f4'), (np.searchsorted(users,h['u']), h['i'])),shape=x.shape)
    contact.eliminate_zeros()
    counts = np.asarray(contact.sum(0)).ravel()
    starts = np.r_[True, (np.diff(h['u'])!=0) | (np.diff(h['t'])>1800)]
    sessions = csr_matrix((np.ones(len(h),dtype='f4'), (starts.cumsum()-1,h['i'])),shape=(int(starts.sum()),n))
    sessions.data.fill(1)
    sessions = normalize(sessions)
    original = {u: np.searchsorted(ids, items) for u,items in pool.select('user_id','candidates').iter_rows()}
    matrices = {k: mat.T.tocsr() for k,mat in dict(unit=unit,bm=bm,user=user_norm,session=sessions).items()}
    for u,a,gold in queries.iter_rows():
        seq = h[slice(*np.searchsorted(h['u'],[u,u+1]))]
        blocked = np.unique(np.r_[a,seq['i'][seq['e']==3]])
        row = np.searchsorted(users,u)
        seeds = list(dict.fromkeys([a,*seq['i'][-64:][::-1]]))[:6]
        seed = csr_matrix((1 / np.arange(1,len(seeds)+1,dtype='f4')**.65,([0]*len(seeds),seeds)),shape=(1,n))
        p3 = (seed @ walk) @ back
        scores = dict(itemknn=(seed @ matrices['unit']) @ unit,
                      bm25=(seed @ matrices['bm']) @ bm,
                      p3=p3, rp3beta=p3.multiply(weights),
                      to_contact=(seed @ walk) @ contact)
        for name,mat in [('user',user_norm),('session',sessions)]:
            near = (user_norm[row] if name=='user' else seed) @ matrices[name]
            if name=='user':
                near.data[near.indices==row] = 0
            neighbors = sparse_top(near, [])[:100]
            scores[name] = near[:,neighbors] @ mat[neighbors]
        ease_score = np.full(n, -np.inf)
        ease_score[head] = ((seed + x[row])[:,head] @ ease).ravel()
        ease_score[ease_score == 0] = -np.inf
        ranks_ease = top(ease_score, blocked)
        ids_pool = original[u]
        assert np.all(ids[ids_pool] == pool.filter(pl.col('user_id')==u)['candidates'][0].to_numpy())
        feat = [np.arange(len(ids_pool)),degree[ids_pool],counts[ids_pool]]
        ranks = {'rrf':ids_pool,'ease_head':ranks_ease}
        for name,score in scores.items():
            score = score.tocsr()
            ranks[name] = sparse_top(score,blocked)
            feat.append(score[:,ids_pool].toarray().ravel())
        for name,(left,right) in [('svd',svd),('als',als)]:
            score = np.full(n,-np.inf,dtype='f4')
            score[active] = right @ left[row]
            ranks[name] = top(score,blocked)
            feat.append(np.maximum(score[ids_pool],-10))
        latest = np.full(n,-1e9)
        np.maximum.at(latest,seq['i'],seq['t'])
        age = (cut-latest)/3600
        views,favs = [np.bincount(seq['i'][seq['e']==e],minlength=n) for e in (1,2)]
        repeat = np.log1p(views)+2*np.log1p(favs)-.7*np.log1p(age)
        repeat[views+favs==0] = -np.inf
        ranks['recency_repeat'] = top(repeat,blocked)
        ranks['repeat'] = sparse_top(x[row],blocked)
        feat.extend([views[ids_pool],favs[ids_pool],age[ids_pool],x[row,ids_pool].toarray().ravel()])
        ranks['repeat_first'] = np.array(sorted(ids_pool,key=lambda i:-float(repeat[i])))
        yield ranks, gold, np.column_stack(feat).astype('f4')


def metrics(ranking,gold):
    disc = 1/np.log2(np.arange(2,12))
    hit = np.isin(ranking,gold)
    ideal = disc[:len(gold)].sum()
    return np.array([hit[:100].sum()/len(gold),hit.sum()/len(gold),
                     disc[:len(hit)]@hit[:10]/ideal,disc[:hit.sum()].sum()/ideal])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('cache',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    items = pl.read_parquet(args.cache/'items.parquet')
    events = pl.read_parquet(args.cache/'events.parquet')
    report = dict(columns=['recall100','recall500','ndcg10','oracle_ndcg10'])
    for day in DAYS:
        totals = {}
        train,labels,groups = [],[],[]
        count = 0
        for (market,),cat in items.group_by('market',maintain_order=True):
            local = events.filter(pl.col('market')==market).with_columns(pl.col('i')-int(cat['idx'][0])).sort('u','t','i','e')
            hist,queries = split(local,day)
            pool = pl.read_parquet(args.cache/f'day{day}_market{market}.parquet')
            for ranks,gold,feat in features(hist,queries,pool,cat['item_id'].to_numpy(),day):
                train.append(feat)
                labels.append(np.isin(ranks['rrf'],gold))
                groups.append(np.full(len(feat),count))
                if day != DAYS[0]:
                    for name,model in models.items():
                        pred = model.predict(feat,prediction_type='RawFormulaVal') if name=='cat' else model.predict(feat)
                        ranks[name] = ranks['rrf'][np.argsort(-pred,kind='stable')]
                for name,rank in ranks.items():
                    totals[name] = totals.get(name,0)+metrics(rank,gold)
                count += 1
        report[str(day)] = dict(queries=count,scores={name:(val/count).tolist() for name,val in totals.items()})
        atomic_json(args.out,report)
        print(day,count,flush=True)
        if day != DAYS[-1]:
            params = dict(iterations=100,depth=6,learning_rate=.1,random_seed=42,verbose=False,allow_writing_files=False,thread_count=4)
            X,y,g = map(np.concatenate,(train,labels,groups))
            models = {'cat':CatBoostClassifier(**params).fit(X,y),
                      'pair':CatBoostRanker(loss_function='PairLogit',**params).fit(X,y.astype(int),group_id=g)}

if __name__ == '__main__':
    main()
