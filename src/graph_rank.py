import argparse
import csv
import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from scipy.sparse import csr_matrix

from train_i2i import DAY, EVENT, FILES, SHARDS, lookup, prepare

PARTS = 32
TRAIN_DAYS = (-14, -10, -7, -5)
SELECT_DAY = -3
AUDIT_DAY = -1
FEATURES = [
    "repeat_local_rrf", "graph_rrf", "market_rank", "location_rank", "repeat_rank",
    "graph_rank", "contact_edge", "browse_edge", "anchor_contact_edge",
    "prior_views", "prior_favorites", "last_touch_hours", "same_location",
    "recent_views", "recent_favorites", "recent_contacts", "demand_24h",
    "contact_rate", "market_size", "buyer_market_events",
]
METHODS = ("repeat_local", "graph", "logloss", "pairlogit")


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(tmp, path)


def verify_work(path, manifest):
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError(f"Incompatible inputs or settings in {path.parent}. Choose a new work directory.")
    atomic_json(path, manifest)


def partition_events(cache, market, work):
    dest = work / "markets"
    if dest.exists():
        return dest
    with tempfile.TemporaryDirectory(dir=work) as temporary:
        root = Path(temporary)
        out = root / "markets"
        out.mkdir()
        for shard in range(SHARDS):
            x = np.load(cache / f"events{shard}.npy", mmap_mode="r")
            active = x[x["i"] >= 0]
            bucket = market[active["i"]] % PARTS
            order = np.argsort(bucket, kind="stable")
            boundaries = np.searchsorted(bucket[order], np.arange(PARTS + 1))
            for part in range(PARTS):
                with (root / f"{part}.raw").open("ab") as f:
                    active[order[boundaries[part]:boundaries[part+1]]].tofile(f)
        for part in range(PARTS):
            raw = root / f"{part}.raw"
            events = np.fromfile(raw, dtype=EVENT)
            order = np.lexsort((events["e"], events["i"], events["t"], events["u"],
                                market[events["i"]]))
            np.save(out / f"{part}.npy", events[order])
            raw.unlink()
        out.rename(dest)
    return dest


def build_graph(events, size, contacts):
    graph = csr_matrix((size, size), dtype=np.float32)
    for lag in range(1, (13 if contacts else 5)):
        left, right = events[:-lag], events[lag:]
        dt = right["t"] - left["t"]
        ok = ((left["u"] == right["u"]) & (left["i"] != right["i"]) &
              (left["e"] <= 2) & (dt > 0) & (dt <= (DAY if contacts else 7200)))
        ok &= right["e"] == 3 if contacts else right["e"] <= 2
        if not ok.any():
            continue
        weight = np.exp(-dt[ok] / (21600 if contacts else 3600)) / np.sqrt(lag)
        weight *= np.where(left["e"][ok] == 2, 1.8, 1.)
        graph += csr_matrix((weight.astype("f4"), (left["i"][ok], right["i"][ok])),
                            shape=(size, size))
    return graph


def best_indices(score, k):
    if len(score) > k:
        threshold = np.partition(score, -k)[-k]
        above = np.flatnonzero(score > threshold)
        ix = np.r_[above, np.flatnonzero(score == threshold)[:k-len(above)]]
    else:
        ix = np.arange(len(score))
    return ix[np.argsort(-score[ix], kind="stable")]


class Snapshot:
    def __init__(self, history, start, loc, day):
        self.start = start
        self.loc = loc
        self.cut = day * DAY
        self.h = history[history["t"] < self.cut]
        self.h["i"] -= start
        self.users = np.ascontiguousarray(self.h["u"])
        recent = self.h[self.h["t"] >= self.cut - 10 * DAY]
        size = len(loc)
        self.counts = np.stack([
            np.bincount(recent["i"][recent["e"] == e], minlength=size)
            for e in (1, 2, 3)
        ])
        fresh = recent[recent["t"] >= self.cut - DAY]
        self.daily = np.bincount(fresh["i"], weights=np.choose(fresh["e"]-1,[1,3,7]),
                                 minlength=size)
        views, favs, msgs = self.counts
        self.demand = np.log1p(views + 3*favs + 7*msgs) + .8*np.log1p(self.daily)
        self.pop = best_indices(self.demand, min(80, size))
        order = np.lexsort((np.arange(size), -self.demand, loc))
        groups = np.split(order, np.flatnonzero(np.diff(loc[order]))+1)
        self.local = {loc[group[0]]: group[:60] for group in groups}
        self.graphs = [build_graph(recent, size, contact) for contact in (True, False)]
        self.neighbors = lru_cache(maxsize=16384)(self._neighbors)

    def close(self):
        self.neighbors.cache_clear()
        del self.neighbors

    def _neighbors(self, kind, seed):
        g = self.graphs[kind]
        l, r = g.indptr[seed:seed+2]
        ids = g.indices[l:r]
        w = g.data[l:r] / np.power(1 + self.counts[0, ids], .35)
        top = best_indices(w, min(32,len(w)))
        return ids[top], w[top] / (1 + w.sum())**.65

    def candidates(self, user, anchor):
        a = int(anchor - self.start)
        h = self.h[np.searchsorted(self.users,user):np.searchsorted(self.users,user,side="right")]
        blocked = set(h["i"][h["e"] == 3])
        blocked.add(a)
        last = h[-256:]
        items, inv = np.unique(last["i"], return_inverse=True)
        views = np.bincount(inv, weights=last["e"]==1, minlength=len(items))
        fav = np.bincount(inv, weights=last["e"]==2, minlength=len(items))
        times = np.full(len(items), -2**31, dtype="i4")
        np.maximum.at(times, inv, last["t"])
        ages = (self.cut-times.astype("i8")) / 3600
        repeat = items[best_indices(np.log1p(views)+2*np.log1p(fav)-.7*np.log1p(ages),
                                    min(48,len(items)))]
        seeds = list(dict.fromkeys([a, *last["i"][::-1]]))[:6]
        edges = [{}, {}]
        anchor_edges = {}
        for j, seed in enumerate(seeds):
            for kind, scores in enumerate(edges):
                nbr, weights = self.neighbors(kind, seed)
                for item, weight in zip(nbr, weights):
                    scores[item] = scores.get(item, 0.) + float(weight) / (1+j)**.65
                if j == kind == 0:
                    anchor_edges = dict(zip(nbr,weights))
        discovered = sorted(edges[0].keys() | edges[1].keys(),
                            key=lambda i: (-(2*edges[0].get(i,0)+edges[1].get(i,0)), i))
        sources = [self.pop, self.local[self.loc[a]], repeat, discovered]
        ranks = []
        for source in sources:
            eligible = [i for i in source if i not in blocked][:64]
            ranks.append({i:1/(12+k) for k,i in enumerate(eligible,1)})
        baseline = set().union(*ranks[:3])
        fallback = set()
        if len(baseline) < 10:
            for i in range(len(self.loc)):
                if i not in blocked and i not in baseline:
                    fallback.add(i)
                if len(baseline) + len(fallback) == 10:
                    break
        ids = np.asarray(sorted(baseline | fallback | set(ranks[3])), dtype="i4")
        rs = [np.asarray([rank.get(i,0.) for i in ids]) for rank in ranks]
        base = .45*rs[0]+rs[1]+1.6*rs[2]
        base += np.asarray([1e-8 if i in fallback else 0. for i in ids])
        fusion = base + 1.7*rs[3]
        pos = lookup(items,ids) if len(items) else np.full(len(ids),-1)
        v,f,m = self.counts[:,ids]
        x = np.column_stack([base, fusion, *rs,
             *[[weights.get(i,0.) for i in ids] for weights in [*edges,anchor_edges]],
             np.r_[views,0][pos],np.r_[fav,0][pos],np.r_[ages,1000][pos],
             self.loc[ids]==self.loc[a],v,f,m,self.daily[ids],(m+.25)/(v+10),
             np.full(len(ids),len(self.loc)),np.full(len(ids),len(h))]).astype("f4")
        return ids+self.start, x


def collect_queries(cache, market, days):
    grouped = {d: {} for d in days}
    for shard in range(SHARDS):
        pairs = np.load(cache / f"pairs{shard}.npy", mmap_mode="r")
        for day in days:
            period = pairs[pairs[:,1] == day * DAY]
            for u, _, anchor, target in period:
                queries = grouped[day].setdefault(market[anchor], {})
                queries.setdefault((u,anchor), set()).add(target)
    return grouped


def markets_in_part(path, market):
    events = np.load(path, mmap_mode="r")
    values = market[events["i"]]
    bounds = np.r_[0,np.flatnonzero(np.diff(values))+1,len(values)]
    return {int(values[l]): events[l:r] for l,r in zip(bounds[:-1],bounds[1:]) if l<r}


def samples_path(work, day, part):
    return work / f"features_{day}_{part}.npz"


def build_samples(work, partitions, market, bounds, loc, grouped):
    for part in range(PARTS):
        missing = [d for d in grouped if not samples_path(work,d,part).exists()]
        if not missing:
            continue
        print(f"Historical features, market partition {part+1}/{PARTS}", flush=True)
        history = markets_in_part(partitions / f"{part}.npy", market)
        for day in missing:
            xs, ys, lengths, totals = [], [], [], []
            for m,queries in grouped[day].items():
                if m % PARTS != part:
                    continue
                l,r = bounds[m:m+2]
                snapshot = Snapshot(history[m], l, loc[l:r], day)
                for (u,a), gold in sorted(queries.items()):
                    ids, x = snapshot.candidates(u,a)
                    xs.append(x)
                    ys.append(np.isin(ids,list(gold)))
                    lengths.append(len(ids))
                    totals.append(len(gold))
                snapshot.close()
            path = samples_path(work,day,part)
            with path.with_suffix(".tmp").open("wb") as stream:
                np.savez_compressed(stream, x=np.concatenate(xs) if xs else
                    np.empty((0,len(FEATURES)),dtype="f4"), y=np.concatenate(ys) if ys else
                    np.empty(0,dtype=bool), sizes=np.asarray(lengths,dtype="i4"),
                    totals=np.asarray(totals,dtype="i4"))
            os.replace(path.with_suffix(".tmp"), path)


def load_samples(work, days):
    arrays = {key:[] for key in ("x","y","sizes","totals")}
    for day in days:
        for part in range(PARTS):
            with np.load(samples_path(work,day,part)) as data:
                for key in arrays:
                    arrays[key].append(data[key])
    return tuple(np.concatenate(arrays[key]) for key in arrays)


def fit_model(args, name, fold, data, trees):
    cls = CatBoostClassifier if name=="logloss" else CatBoostRanker
    model = cls()
    file = args.work / f"{fold}_{name}.cbm"
    if file.exists():
        model.load_model(str(file))
        return model
    x,y,sizes,_ = data
    if not y.any() or y.all():
        raise ValueError(f"{fold} needs historical candidates with positive and negative labels.")
    groups = np.repeat(np.arange(len(sizes),dtype="i8"),sizes)
    if name=="pairlogit" and not np.any(
            (np.bincount(groups,weights=y,minlength=len(sizes))>0) &
            (np.bincount(groups,weights=~y,minlength=len(sizes))>0)):
        raise ValueError("No mixed-label training group for pairwise ranking.")
    pool = Pool(x,label=y.astype("i4"),feature_names=FEATURES,
                group_id=groups if name=="pairlogit" else None)
    model = cls(loss_function="Logloss" if name=="logloss" else "PairLogit",
                iterations=trees,depth=7,learning_rate=.07,random_seed=2026,
                task_type=args.device,thread_count=args.threads,verbose=50,
                allow_writing_files=False)
    model.fit(pool)
    tmp = file.with_suffix(".tmp")
    model.save_model(str(tmp))
    os.replace(tmp,file)
    return model


def scores(method, x, models, threads, trees=0):
    if method=="repeat_local":
        return x[:,0]
    if method=="graph":
        return x[:,1]
    if method=="logloss":
        return models[method].predict_proba(x,thread_count=threads,ntree_end=trees)[:,1]
    return models[method].predict(x,thread_count=threads,ntree_end=trees)


def metrics(method, data, models, threads, trees=0):
    x,y,sizes,totals = data
    if not len(totals):
        raise ValueError("Evaluation date has no positive queries. Check the requested dates.")
    pred = scores(method,x,models,threads,trees)
    discount = 1/np.log2(np.arange(2,12))
    ndcg = recall = ceiling = 0.
    cursor = 0
    for size,total in zip(sizes,totals):
        rel = y[cursor:cursor+size]
        score = pred[cursor:cursor+size]
        if method=="repeat_local":
            rel,score = rel[score>0],score[score>0]
        top = best_indices(score,min(100,len(score)))
        hits = rel[top]
        ideal = discount[:total].sum()
        ndcg += discount[:len(hits[:10])] @ hits[:10] / ideal
        recall += hits.sum()/total
        ceiling += discount[:int(rel.sum())].sum()/ideal
        cursor += size
    return dict(positive_queries=len(totals),ndcg10=ndcg/len(totals),
                recall100=recall/len(totals),oracle_ndcg10=ceiling/len(totals))


def experiments(args, days, cache):
    train = load_samples(args.work,days)
    models = {n:fit_model(args,n,"dev",train,args.iterations) for n in METHODS[2:]}
    del train
    tune = load_samples(args.work,[SELECT_DAY])
    selection = {n:metrics(n,tune,models,args.threads) for n in METHODS[:2]}
    trials = {}
    budgets = sorted({min(limit,args.iterations) for limit in (100,250,args.iterations)})
    for name in METHODS[2:]:
        trials[name] = []
        for trees in budgets:
            result = metrics(name,tune,models,args.threads,trees)
            trials[name].append(dict(trees=trees,**result))
        selection[name] = max(trials[name],key=lambda trial:trial["ndcg10"])
    winner = max(METHODS,key=lambda n:selection[n]["ndcg10"])
    del tune
    audit = metrics(winner,load_samples(args.work,[AUDIT_DAY]),models,args.threads,selection[winner].get("trees",0))
    audit["all_requests"] = sum(len(np.load(cache / f"val{s}.npy",mmap_mode="r")) for s in range(SHARDS))
    audit["ndcg10_all"] = audit["ndcg10"] * audit["positive_queries"] / audit["all_requests"]
    report = dict(selection_day=SELECT_DAY,selection=selection,tree_trials=trials,winner=winner,
                  audit_day=AUDIT_DAY,audit=audit)
    atomic_json(args.work/"experiments.json",report)
    print(json.dumps(report,indent=2),flush=True)
    return report


def export(args, winner, models, partition_dir, ids, market, bounds, loc):
    req = pl.read_parquet(args.data/"requests_extra.parquet")
    if req["request_id"].n_unique()!=req.height:
        raise ValueError("Duplicate extra request IDs")
    order = np.argsort(ids)
    pos = lookup(ids[order],req["anchor_item_id"].to_numpy())
    if (pos<0).any():
        raise ValueError("Missing catalog anchor")
    anchors = order[pos]
    users = req["user_id"].to_numpy()
    markets = market[anchors]
    parts = []
    for part in range(PARTS):
        path = args.work / f"pred_{winner}_{part}.parquet"
        parts.append(path)
        if path.exists():
            continue
        history = markets_in_part(partition_dir/f"{part}.npy",market)
        row_ids,answers = [],[]
        subset = np.flatnonzero(markets % PARTS == part)
        subset = subset[np.argsort(markets[subset],kind="stable")]
        for rows in np.split(subset,np.flatnonzero(np.diff(markets[subset]))+1):
            if not len(rows):
                continue
            m = markets[rows[0]]
            l,r = bounds[m:m+2]
            snap = Snapshot(history.get(m,np.empty(0,EVENT)),l,loc[l:r],0)
            for batch in np.array_split(rows, (len(rows)+255)//256):
                lists = [snap.candidates(users[j],anchors[j]) for j in batch]
                x = np.concatenate([features for _,features in lists])
                pred = scores(winner,x,models,args.threads) if len(x) else np.empty(0)
                offset = 0
                for j,(items,_) in zip(batch,lists):
                    s = pred[offset:offset+len(items)]
                    offset += len(items)
                    if winner=="repeat_local":
                        items,s = items[s>0],s[s>0]
                    chosen = items[best_indices(s,min(10,len(s)))]
                    answers.append(" ".join(map(str,ids[chosen])))
                    row_ids.append(j)
            snap.close()
        tmp = path.with_suffix(".tmp")
        pl.DataFrame({"row":row_ids,"item_ids":answers},
                     schema={"row":pl.Int64,"item_ids":pl.String}).write_parquet(tmp)
        os.replace(tmp,path)
        print(f"Submission partitions complete through {part+1}/{PARTS}",flush=True)
    pred = pl.concat([pl.read_parquet(p) for p in parts]).sort("row")
    if not np.array_equal(pred["row"].to_numpy(),np.arange(req.height)):
        raise ValueError("Incomplete submission partitions")
    extra = req.select("request_id").with_columns(pred["item_ids"])
    scored = pl.read_parquet(args.data/"requests.parquet").select("request_id").join(
        extra,on="request_id",how="left",validate="1:1")
    if scored["item_ids"].null_count():
        raise ValueError("Scored request missing from extra predictions")
    for name,frame in [("answer",scored),("answer_extra",extra)]:
        path = args.work / f"{name}.csv"
        tmp = path.with_suffix(".tmp")
        with tmp.open("w",encoding="utf-8",newline="") as stream:
            writer = csv.writer(stream,lineterminator="\n")
            writer.writerow(frame.columns)
            writer.writerows(frame.iter_rows())
        if name=="answer" and tmp.stat().st_size>5_000_000:
            raise ValueError("Stepik file exceeds 5 MB")
        os.replace(tmp,path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["experiments","submit"])
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--cache",type=Path,help="Existing prepared transformer cache (read only)")
    parser.add_argument("--device",choices=["GPU","CPU"],default="GPU")
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--iterations",type=int,default=500)
    parser.add_argument("--train-days",type=int,nargs="+",default=list(TRAIN_DAYS))
    args = parser.parse_args()
    days = sorted(set(args.train_days))
    if max(days)>=SELECT_DAY or min(days)<-27 or args.iterations<1 or args.threads<1:
        parser.error("Use training days from -27 through -4 and positive iterations/threads.")
    args.work.mkdir(parents=True,exist_ok=True)
    signature = {n:[(args.data/f"{n}.parquet").stat().st_size,
                    pq.ParquetFile(args.data/f"{n}.parquet").metadata.num_rows] for n in FILES}
    verify_work(args.work/"config.json",dict(version=2,signature=signature,days=days,
                iterations=args.iterations,device=args.device,features=FEATURES))
    cache = args.cache or args.work/"cache"
    if not cache.exists():
        if args.cache:
            raise ValueError("The specified external cache does not exist")
        prepare(args.data,cache,signature)
    if json.loads((cache/"signature").read_text())!=signature:
        raise ValueError("Cache signature differs from input data")
    ids,market,loc = [np.load(cache/f"{n}.npy",mmap_mode="r") for n in ("ids","market","loc")]
    bounds = np.r_[0,np.flatnonzero(np.diff(market))+1,len(ids)]
    partitions = partition_events(cache,market,args.work)
    all_days = [*days,SELECT_DAY,AUDIT_DAY]
    report = args.work/"experiments.json"
    if not report.exists():
        build_samples(args.work,partitions,market,bounds,loc,collect_queries(cache,market,all_days))
        results = experiments(args,days,cache)
    else:
        results = json.loads(report.read_text())
        print(json.dumps(results,indent=2))
    winner = results["winner"]
    if args.action=="submit":
        models = {}
        if winner in METHODS[2:]:
            models[winner] = fit_model(args,winner,"final",load_samples(args.work,all_days),
                                       results["selection"][winner]["trees"])
        export(args,winner,models,partitions,ids,market,bounds,loc)


if __name__=="__main__":
    main()
