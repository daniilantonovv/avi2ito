import argparse
import csv
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

DAY = 86400
SHARDS = 64
ACTIONS = {"view": 1, "favorite": 2, "first_text_message": 3}
EVENT = np.dtype([(s, "<i4") for s in ("u", "t", "i", "e")])
FILES = ("catalog", "history", "requests", "requests_extra")


def batches(data, name, columns):
    for batch in pq.ParquetFile(data / f"{name}.parquet").iter_batches(
        columns=columns, batch_size=500_000
    ):
        yield pl.from_arrow(batch)


def lookup(keys, values):
    pos = np.searchsorted(keys, values)
    safe = np.minimum(pos, len(keys) - 1)
    return np.where((pos < len(keys)) & (keys[safe] == values), safe, -1)


def prepare(data, cache, signature):
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="i2i-build-", dir=cache.parent))
    try:
        cat = pl.read_parquet(data / "catalog.parquet").sort(
            ["microcat_id", "region_id", "item_id"], nulls_last=True
        )
        cat = cat.with_columns(
            pl.struct("microcat_id", "region_id").rle_id().cast(pl.Int32).alias("market"),
            pl.col("location_id").rank("dense").cast(pl.Int32).alias("loc"),
        )
        ids = cat["item_id"].to_numpy()
        markets = cat["market"].to_numpy()
        loc = cat["loc"].fill_null(0).to_numpy()
        for name, arr in [("ids", ids), ("market", markets), ("loc", loc)]:
            np.save(tmp / name, arr)
        order = np.argsort(ids).astype("i4")
        keys = ids[order]
        eligible = cat["region_id"].is_not_null().to_numpy()
        del cat
        for b in batches(data, "history", ["user_id","event_time_offset_us","item_id","event_type"]):
            x = np.empty(b.height, EVENT)
            x["u"] = b["user_id"].to_numpy()
            x["t"] = b["event_time_offset_us"].to_numpy() // 1_000_000
            raw = b["item_id"].to_numpy()
            idx = lookup(keys, raw)
            x["i"] = np.where(idx >= 0, order[idx], -1 - (raw.astype("i8") % 2147483647))
            x["e"] = b["event_type"].replace_strict(ACTIONS, return_dtype=pl.Int32).to_numpy()
            for s in np.unique(x["u"] % SHARDS):
                with (tmp / f"{s}.raw").open("ab") as f:
                    x[x["u"] % SHARDS == s].tofile(f)
        for s in range(SHARDS):
            rawpath = tmp / f"{s}.raw"
            x = np.fromfile(rawpath, EVENT) if rawpath.exists() else np.empty(0, EVENT)
            x.sort(order=["u","t","i","e"])
            np.save(tmp / f"events{s}", x)
            rawpath.unlink(missing_ok=True)
            valid = (x["i"] >= 0) & eligible[np.maximum(x["i"], 0)]
            d = pl.DataFrame({k:x[k][valid] for k in EVENT.names}).with_columns(
                pl.Series("m", markets[x["i"][valid]]),
                (pl.col("t") // DAY * DAY).alias("day"),
            )
            group = ["u","m","day"]
            anchors = (d.filter((pl.col("e")==1) & (pl.col("t")>=pl.col("day")+DAY-21600))
                .with_columns((pl.col("day")+DAY).alias("day"))
                .group_by(group).agg(pl.col("i").last().alias("a")))
            msgs = (d.filter(pl.col("e")==3).unique(["u","i"],keep="first",maintain_order=True)
                    .select(*group,"i"))
            positives = anchors.join(msgs,on=group).filter(pl.col("i")!=pl.col("a"))
            np.save(tmp / f"pairs{s}", positives.select("u","day","a","i").to_numpy().astype("i4"))
            np.save(tmp / f"val{s}", anchors.filter(pl.col("day")==-DAY)
                    .select("u","day","a").to_numpy().astype("i4"))
        (tmp / "signature").write_text(json.dumps(signature))
        tmp.rename(cache)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


class Retriever(nn.Module):
    def __init__(self, buckets, dim, depth, length, nloc, nmarket):
        super().__init__()
        self.item = nn.Embedding(buckets, dim)
        self.geo = nn.Embedding(nloc+1, dim)
        self.market = nn.Embedding(nmarket+1, dim)
        self.action = nn.Embedding(4, dim)
        self.age = nn.Embedding(24, dim)
        self.pos = nn.Embedding(length+1, dim)
        layer = nn.TransformerEncoderLayer(dim, 8, 4*dim, dropout=.1,
                    activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.q = nn.LayerNorm(dim)
        self.k = nn.Linear(dim, dim)

    def emb(self, i, loc, market):
        return self.item(i.remainder(self.item.num_embeddings))+self.geo(loc)+self.market(market)

    def query(self, i, loc, market, action, age, pad):
        h = self.emb(i,loc,market)+self.action(action)+self.age(age)
        h = h+self.pos(torch.arange(h.shape[1],device=h.device))
        h = self.encoder(h,src_key_padding_mask=pad)
        return F.normalize(self.q(h[:,-1]).float(),dim=-1)

    def key(self,i,loc,market,warm):
        h = self.geo(loc) + self.market(market)
        h = h + self.item(i.remainder(self.item.num_embeddings)) * warm.unsqueeze(-1)
        return F.normalize(self.k(h).float(),dim=-1)


class Run:
    def __init__(self,args):
        self.a=args
        self.cache=args.work/"cache"
        self.ids,self.market,self.loc=[np.load(self.cache/f"{n}.npy",mmap_mode="r")
                                      for n in ("ids","market","loc")]
        self.bounds=np.r_[0,np.flatnonzero(np.diff(self.market))+1,len(self.ids)]
        self.device=torch.device(args.device)
        self.model=Retriever(args.buckets,args.dim,args.depth,args.length,
                             int(self.loc.max()),int(self.market.max())).to(self.device)
        self.opt=torch.optim.AdamW(self.model.parameters(),lr=args.lr)
        self.rng=np.random.default_rng(args.seed)
        self.first=np.full(len(self.ids),np.iinfo(np.int32).max,dtype="i4")
        self.counts=np.zeros((2,SHARDS),dtype="i8")
        for shard in range(SHARDS):
            events=np.load(self.cache/f"events{shard}.npy",mmap_mode="r")
            eligible=events["i"]>=0
            prev,nxt=events[:-1],events[1:]
            self.counts[0,shard]=np.count_nonzero((nxt["u"]==prev["u"])&(prev["t"]<nxt["t"])&
                (nxt["t"]<self.cut)&(nxt["i"]>=0)&(prev["i"]!=nxt["i"]))
            pairs=np.load(self.cache/f"pairs{shard}.npy",mmap_mode="r")
            self.counts[1,shard]=np.count_nonzero(pairs[:,1]<self.cut)
            np.minimum.at(self.first,events["i"][eligible],events["t"][eligible])
        self.catalog_keys=None
        self.step=0
        self.adapted=False
        self.best_path=args.work/"dev_best.pt"
        self.path=args.work/f"{args.fold}.pt"
        self.config={k:getattr(args,k) for k in ("dim","depth","length","buckets","seed","fold","pretrain_steps","batch","negatives","steps","lr","adapt_steps")}
        self.config["data"]=json.loads((self.cache/"signature").read_text())
        if self.path.exists():
            state=torch.load(self.path,map_location="cpu",weights_only=True,mmap=True)
            if state["config"]!=self.config:
                raise ValueError("Checkpoint configuration differs. Use a separate work directory.")
            self.model.load_state_dict(state["model"])
            if args.action=="train":
                self.opt.load_state_dict(state["opt"])
            if args.action=="evaluate" and self.best_path.exists():
                best=torch.load(self.best_path,map_location="cpu",weights_only=True,mmap=True)
                self.model.load_state_dict(best["model"])
                print(f"Evaluating selected step {best['step']}",flush=True)
            self.step=state["step"]
            self.adapted=state.get("adapted",False)
            self.rng.bit_generator.state=state["rng"]
            torch.set_rng_state(state["torch_rng"])
            if self.device.type=="cuda" and state.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(state["cuda_rng"])
        elif args.from_dev:
            if args.fold!="final" or args.action!="train":
                raise ValueError("--from-dev is for training a new final checkpoint")
            src=torch.load(args.work/"dev.pt",map_location="cpu",weights_only=True,mmap=True)
            for key in ("dim","depth","length","buckets","data"):
                if src["config"][key]!=self.config[key]:
                    raise ValueError(f"Development checkpoint differs on {key}")
            if src["step"]<src["config"]["pretrain_steps"]:
                raise ValueError("Development pretraining is incomplete")
            if self.best_path.exists():
                src=torch.load(self.best_path,map_location="cpu",weights_only=True,mmap=True)
            self.model.load_state_dict(src["model"])
            self.adapted=True
            for group in self.opt.param_groups:
                group["lr"]=args.lr/4
            self.step=args.pretrain_steps
            print("Initialized final model from dev weights; starting contact fine-tuning.",flush=True)
        self.shard=None

    def save(self):
        temp=self.path.with_suffix(".tmp")
        torch.save(dict(model=self.model.state_dict(),opt=self.opt.state_dict(),step=self.step,adapted=self.adapted,
                        rng=self.rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state() if self.device.type=="cuda" else None,
                        config=self.config),temp)
        os.replace(temp,self.path)

    def load(self,s):
        if self.shard==s:
            return
        self.x=np.load(self.cache/f"events{s}.npy",mmap_mode="r")
        self.users=np.ascontiguousarray(self.x["u"])
        self.p=np.load(self.cache/f"pairs{s}.npy",mmap_mode="r")
        self.p=self.p[self.p[:,1]<self.cut]
        self.other_positives={}
        for user,day,anchor,item in self.p:
            self.other_positives.setdefault((user,day,anchor),[]).append(item)
        self.shard=s

    @property
    def cut(self):
        return -DAY if self.a.fold=="dev" else 0

    def tensor(self,x):
        return torch.as_tensor(np.asarray(x).astype("int64"),device=self.device)

    def fields(self,i):
        safe=np.maximum(i,0)
        return self.tensor(i),self.tensor(np.where(i>=0,self.loc[safe],0)),self.tensor(
            np.where(i>=0,self.market[safe]+1,0))

    def histories(self,u,t):
        x=self.x
        lo=np.searchsorted(self.users,u)
        hi=np.searchsorted(self.users,u,side="right")
        end=np.array([l+np.searchsorted(x["t"][l:r],v) for l,r,v in zip(lo,hi,t)],dtype="i8")
        return lo,end

    def query(self,u,t,a):
        lo,end=self.histories(u,t)
        ix=end[:,None]+np.arange(-self.a.length,0)
        pad=ix<lo[:,None]
        h=self.x[np.maximum(ix,0)]
        ids=np.column_stack([h["i"],a])
        actions=np.column_stack([h["e"],np.ones(len(a),dtype=int)])
        age=np.minimum(23,np.log2(1+np.maximum(0,t[:,None]-h["t"])).astype(int))
        age=np.column_stack([age,np.zeros(len(a),dtype=int)])
        mask=torch.as_tensor(np.column_stack([pad,np.zeros(len(a),dtype=bool)]),device=self.device)
        return self.model.query(*self.fields(ids),self.tensor(actions),self.tensor(age),mask)

    def train(self):
        a=self.a
        self.model.train()
        deadline=time.monotonic()+3600*a.hours if a.hours else float("inf")
        total=a.pretrain_steps+(min(a.steps,a.adapt_steps) if self.adapted else a.steps)
        if self.step>=total:
            return
        began=time.monotonic()
        initial_step=self.step
        while self.step<total:
            phase=int(self.step>=a.pretrain_steps)
            counts=self.counts[phase]
            if not counts.sum():
                raise ValueError(f"No usable training examples for phase {phase} at cutoff {self.cut}")
            s=int(self.rng.choice(SHARDS,p=counts/counts.sum()))
            self.load(s)
            if not len(self.x):
                continue
            for _ in range(32):
                if self.step<a.pretrain_steps:
                    ix=self.rng.integers(1,len(self.x),size=a.batch*3) if len(self.x)>1 else []
                    if not len(ix):
                        break
                    x=self.x[ix]
                    prev=self.x[ix-1]
                    ok=(x["u"]==prev["u"])&(prev["t"]<x["t"])&(x["t"]<self.cut)&(x["i"]>=0)&(prev["i"]!=x["i"])
                    x,prev=x[ok][:a.batch],prev[ok][:a.batch]
                    u,t,anchor,y=x["u"],x["t"],prev["i"],x["i"]
                else:
                    if not len(self.p):
                        break
                    u,t,anchor,y=self.p[self.rng.integers(len(self.p),size=a.batch)].T
                if not len(y):
                    break
                m=self.market[y]
                neg=self.rng.integers(self.bounds[m,None],self.bounds[m+1,None],size=(len(y),a.negatives))
                invalid=(neg==y[:,None])|(neg==anchor[:,None])
                if self.step>=a.pretrain_steps:
                    lo,end=self.histories(u,t)
                    for row,(l,r) in enumerate(zip(lo,end)):
                        recent=self.x[max(l,r-128):r]
                        items=recent["i"][(recent["i"]>=0)&(recent["e"]!=3)]
                        items=items[self.market[items]==m[row]]
                        positives=self.other_positives[u[row],t[row],anchor[row]]
                        hard=np.setdiff1d(items,[*positives,anchor[row]])
                        if len(hard):
                            take=min(8,len(hard),a.negatives//4)
                            neg[row,:take]=self.rng.choice(hard,take,replace=False)
                        invalid[row]=np.isin(neg[row],[*positives,anchor[row]])
                candidates=np.column_stack([y,neg])
                with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.device.type=="cuda"):
                    q=self.query(u,t,anchor)
                    k=self.model.key(*self.fields(candidates),torch.as_tensor(self.first[candidates]<t[:,None],device=self.device))
                    scores=(q[:,None]*k).sum(-1)/.07
                    scores[:,1:]=scores[:,1:].masked_fill(torch.as_tensor(invalid,device=self.device),-1e4)
                    loss=F.cross_entropy(scores,torch.zeros(len(y),device=self.device,dtype=torch.long))
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(),1.,error_if_nonfinite=True)
                self.opt.step()
                self.step+=1
                if self.step==1 or self.step%100==0:
                    rate=(self.step-initial_step)/max(.001,time.monotonic()-began)
                    print(f"step {self.step}/{total} loss {loss.item():.4f}  {rate:.2f} steps/s",flush=True)
                contact_step=self.step-a.pretrain_steps
                if a.fold=="dev" and a.select_every and contact_step>=0 and (
                    contact_step%a.select_every==0 or self.step==total
                ):
                    score=self.evaluate(sample=True)
                    previous=(torch.load(self.best_path,map_location="cpu",weights_only=True,mmap=True)["score"]
                              if self.best_path.exists() else -1.)
                    if score>previous:
                        temp=self.best_path.with_suffix(".tmp")
                        torch.save(dict(model=self.model.state_dict(),step=self.step,score=score),temp)
                        os.replace(temp,self.best_path)
                    self.catalog_keys=None
                    self.model.train()
                    self.load(s)
                if self.step%a.save_every==0 or self.step==total or self.step==a.pretrain_steps:
                    self.save()
                if self.step==total:
                    return
                if time.monotonic()>=deadline:
                    self.save()
                    print(f"Session budget reached. Saved step {self.step}.",flush=True)
                    raise SystemExit(75)

    @torch.inference_mode()
    def rank(self,rows,k):
        u,t,a=rows.T
        q=self.query(u,t,a)
        m=self.market[a[0]]
        lo,end=self.histories(u,t)
        blocked=[]
        for l,r,anchor in zip(lo,end,a):
            hist=self.x[l:r]
            blocked.append(np.append(hist["i"][hist["e"]==3],anchor))
        ban_rows=np.repeat(np.arange(len(a)),[len(b) for b in blocked])
        ban_ids=np.concatenate(blocked)
        if self.device.type=="cuda" and self.catalog_keys is None:
            self.catalog_keys=torch.empty((len(self.ids),self.a.dim),dtype=torch.float16,device=self.device)
            for start in range(0,len(self.ids),65536):
                chunk=np.arange(start,min(start+65536,len(self.ids)))
                self.catalog_keys[start:start+len(chunk)]=self.model.key(*self.fields(chunk),torch.as_tensor(self.first[chunk]<self.cut,device=self.device))
        best=q.new_empty((len(a),0))
        items=torch.empty((len(a),0),device=q.device,dtype=torch.long)
        for begin in range(self.bounds[m],self.bounds[m+1],16384):
            ix=np.arange(begin,min(begin+16384,self.bounds[m+1]))
            keys=(self.catalog_keys[begin:begin+len(ix)] if self.catalog_keys is not None
                  else self.model.key(*self.fields(ix),torch.as_tensor(self.first[ix]<self.cut,device=self.device)))
            scores=(q.to(keys.dtype)@keys.T).float()
            inside=(ban_ids>=begin)&(ban_ids<begin+len(ix))
            if inside.any():
                scores[self.tensor(ban_rows[inside]),self.tensor(ban_ids[inside]-begin)]=-torch.inf
            vals,idx=scores.topk(min(k,len(ix)))
            pool=torch.cat([best,vals],1)
            candidates=torch.cat([items,idx+int(begin)],1)
            best,pos=pool.topk(min(k,pool.shape[1]))
            items=candidates.gather(1,pos)
        return [v[np.isfinite(w)] for v,w in zip(items.cpu().numpy(),best.cpu().numpy())]

    def evaluate(self,sample=False):
        self.model.eval()
        n=pos=0
        dcg=rec=0.
        discount=1/np.log2(np.arange(2,12))
        for s in range(SHARDS):
            if sample and s%8!=0:
                continue
            self.load(s)
            rows=np.load(self.cache/f"val{s}.npy")
            labels=np.load(self.cache/f"pairs{s}.npy")
            gold={}
            for u,_,a,i in labels[labels[:,1]==-DAY]:
                gold.setdefault((u,a),set()).add(i)
            n+=len(rows)
            rows=np.array([r for r in rows if (r[0],r[2]) in gold],dtype="i4").reshape(-1,3)
            for batch in self.groups(rows):
                for (u,_,a),ranked in zip(batch,self.rank(batch,100)):
                    g=gold[u,a]
                    hits=np.isin(ranked,list(g))
                    dcg+=discount[:len(hits[:10])]@hits[:10]/discount[:min(10,len(g))].sum()
                    rec+=hits.sum()/len(g)
                    pos+=1
        print(dict(sample=sample,requests=n,positive=pos,ndcg_positive=dcg/max(pos,1),
                   recall100_positive=rec/max(pos,1),ndcg_all=dcg/max(n,1)),flush=True)
        return float(dcg/max(pos,1))

    def groups(self,rows):
        if not len(rows):
            return
        rows=rows[np.argsort(self.market[rows[:,2]],kind="stable")]
        for group in np.split(rows,np.flatnonzero(np.diff(self.market[rows[:,2]]))+1):
            for i in range(0,len(group),128):
                yield group[i:i+128]

    def submit(self):
        self.model.eval()
        req=pl.read_parquet(self.a.data/"requests_extra.parquet")
        order=np.argsort(self.ids)
        ix=lookup(self.ids[order],req["anchor_item_id"].to_numpy())
        if np.any(ix<0):
            raise ValueError("Missing catalog anchor")
        anchors=order[ix]
        users=req["user_id"].to_numpy()
        pred={}
        for s in range(SHARDS):
            self.load(s)
            ix=np.flatnonzero(users%SHARDS==s)
            rows=np.column_stack([users[ix],np.zeros(len(ix),dtype=int),anchors[ix]])
            for batch in self.groups(rows):
                for (u,_,a),ranked in zip(batch,self.rank(batch,10)):
                    pred[u,a]=" ".join(map(str,self.ids[ranked]))
        answers=[pred[u,a] for u,a in zip(users,anchors)]
        table=req.select("request_id").with_columns(pl.Series("item_ids",answers))
        scored=pl.read_parquet(self.a.data/"requests.parquet").select("request_id").join(
            table,on="request_id",how="left",validate="1:1")
        assert scored["item_ids"].null_count()==0
        for name,df in [("answer",scored),("answer_extra",table)]:
            path=self.a.work/f"{name}.csv"
            tmp=path.with_suffix(".tmp")
            with tmp.open("w",newline="",encoding="utf-8") as f:
                writer=csv.writer(f,lineterminator="\n")
                writer.writerow(df.columns)
                writer.writerows(df.iter_rows())
            if name=="answer" and tmp.stat().st_size>5_000_000:
                raise ValueError("Scored CSV exceeds 5 MB")
            os.replace(tmp,path)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["prepare","train","evaluate","submit"])
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--fold",choices=["dev","final"],default="dev")
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    for flag,val in dict(dim=192,depth=6,length=128,buckets=2097152,batch=384,negatives=128,
                         steps=12000,pretrain_steps=24000,save_every=500,seed=2026).items():
        p.add_argument("--"+flag.replace("_","-"),type=int,default=val)
    p.add_argument("--adapt-steps",type=int,default=1000,help="Maximum final tuning steps when starting from dev weights")
    p.add_argument("--select-every",type=int,default=2000,help="Contact steps between fixed buyer-sample validation runs (0 disables)")
    p.add_argument("--from-dev",action="store_true",help="Initialize a new final run from dev.pt and skip repeat pretraining")
    p.add_argument("--hours",type=float,default=0,help="Checkpoint and exit after this many training hours")
    p.add_argument("--lr",type=float,default=.0004)
    a=p.parse_args()
    if min(a.dim,a.depth,a.length,a.buckets,a.batch,a.negatives,a.save_every)<1 or a.dim%8 or min(a.steps,a.pretrain_steps)<0:
        p.error("Invalid model dimensions or step counts")
    if a.action=="evaluate" and a.fold!="dev" or a.action=="submit" and a.fold!="final":
        p.error("Use dev for evaluation and final for submission")
    a.work.mkdir(parents=True,exist_ok=True)
    cache=a.work/"cache"
    sig={n:[(a.data/f"{n}.parquet").stat().st_size,pq.ParquetFile(a.data/f"{n}.parquet").metadata.num_rows] for n in FILES}
    if not cache.exists():
        prepare(a.data,cache,sig)
    if json.loads((cache/"signature").read_text())!=sig:
        raise ValueError("Cache belongs to different data")
    if a.action=="prepare":
        return
    torch.manual_seed(a.seed)
    if a.device=="cuda":
        torch.set_float32_matmul_precision("high")
    run=Run(a)
    if a.action in ("evaluate","submit") and not run.step:
        p.error("A trained checkpoint is required")
    {"train":run.train,"evaluate":run.evaluate,"submit":run.submit}[a.action]()


if __name__=="__main__":
    main()
