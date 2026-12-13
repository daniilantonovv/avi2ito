import argparse
import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.sparse import csr_matrix
from torch import nn

from graph_rank import DAY, best_indices, build_graph, atomic_json
from train_i2i import ACTIONS, EVENT

MARKET = ["microcat_id", "region_id"]
DAYS = (-7, -3, -1)
K = 500
METHODS = ("popular", "repeat", "itemknn", "graph", "als", "cbow", "gru")


def prepare_markets(data, work, per_band):
    catalog = pl.read_parquet(data / "catalog.parquet").drop_nulls(MARKET)
    requests = pl.read_parquet(data / "requests_extra.parquet").join(
        catalog, left_on="anchor_item_id", right_on="item_id")
    sizes = catalog.group_by(MARKET).len().join(
        requests.group_by(MARKET).len("requests"), on=MARKET)
    if per_band:
        bands = [100, 1000, 5000, 20000, 80000]
        sizes = pl.concat([
            sizes.filter(pl.col("len").is_between(lo, hi, closed="left"))
            .sort(["requests", *MARKET], descending=[True, False, False]).head(per_band)
            for lo, hi in zip(bands, bands[1:])])
    sizes = sizes.sort(MARKET).with_row_index("market")
    print(sizes, flush=True)
    items = catalog.join(sizes.select(*MARKET, "market"), on=MARKET).sort("market", "item_id")
    items = items.select("market", "item_id", "location_id").with_row_index("idx")
    items.write_parquet(work / "items.parquet")
    events = (pl.scan_parquet(data / "history.parquet")
              .select("user_id", "item_id", "event_type", "event_time_offset_us")
              .join(items.lazy().select("item_id", "idx", "market"), on="item_id")
              .select("market", pl.col("user_id").cast(pl.Int32).alias("u"),
                      (pl.col("event_time_offset_us") // 1_000_000).cast(pl.Int32).alias("t"),
                      pl.col("idx").cast(pl.Int32).alias("i"),
                      pl.col("event_type").replace_strict(ACTIONS, return_dtype=pl.Int32).alias("e")))
    events.sink_parquet(work / "events.tmp", engine="streaming")
    (work / "events.tmp").replace(work / "events.parquet")


def split(events, day):
    cut = day * DAY
    history = events.filter(pl.col("t") < cut)
    anchors = (history.filter((pl.col("e") == 1) & (pl.col("t") >= cut - 21600))
               .group_by("u").agg(pl.col("i").last().alias("a")))
    contacts = (events.filter((pl.col("e") == 3) & (pl.col("t") < cut + DAY))
                .unique(["u", "i"], keep="first", maintain_order=True)
                .filter(pl.col("t") >= cut))
    queries = (anchors.join(contacts, on="u").filter(pl.col("i") != pl.col("a"))
               .group_by("u", "a").agg(pl.col("i").sort().alias("gold")).sort("u"))
    return history, queries


def interactions(h, n, cut):
    users, rows = np.unique(h["u"], return_inverse=True)
    weights = np.choose(h["e"] - 1, [1., 3., 7.]) * np.exp((h["t"] - cut) / (7 * DAY))
    matrix = csr_matrix((weights.astype("f4"), (rows, h["i"])), shape=(len(users), n))
    matrix.data = np.log1p(matrix.data)
    return users, matrix


def train_sequence(h, n, kind, device):
    length = 20
    step = np.flatnonzero((h["u"][1:] == h["u"][:-1]) &
                          (h["t"][1:] > h["t"][:-1]) & (h["i"][1:] != h["i"][:-1])) + 1
    if not len(step):
        return None
    ids = torch.tensor(h["i"].copy(), device=device, dtype=torch.long)
    buyers = torch.tensor(h["u"].copy(), device=device)
    steps = torch.tensor(step, device=device)
    vocab = torch.unique(ids)
    if len(vocab) < 2:
        return None
    emb = nn.Embedding(n + 1, 64, padding_idx=n, device=device)
    output = nn.Embedding(n, 64, device=device)
    nn.init.normal_(output.weight, std=.05)
    gru = nn.GRU(64, 64, batch_first=True, device=device) if kind == "gru" else None
    params = [emb.weight, output.weight]
    if gru is not None:
        params.extend(gru.parameters())
    opt = torch.optim.Adam(params, lr=.003)
    offsets = torch.arange(length, 0, -1, device=device)

    def encode(context):
        x = emb(context)
        if gru is not None:
            return gru(x)[1][0]
        return x.sum(1) / (context != n).sum(1, keepdim=True).clamp_min(1)

    for _ in range(2):
        for batch in steps[torch.randperm(len(steps), device=device)].split(1024):
            pos = batch[:, None] - offsets
            valid = (pos >= 0) & (buyers[pos.clamp_min(0)] == buyers[batch, None])
            context = torch.where(valid, ids[pos.clamp_min(0)], n)
            target = ids[batch, None]
            negatives = vocab[torch.randint(len(vocab), (len(batch), 64), device=device)]
            candidates = torch.cat((target, negatives), dim=1)
            logits = torch.einsum("bd,bkd->bk", encode(context), output(candidates))
            logits[:, 1:] = logits[:, 1:].masked_fill(negatives == target, -torch.inf)
            loss = nn.functional.cross_entropy(logits, torch.zeros_like(batch))
            opt.zero_grad()
            loss.backward()
            opt.step()
    warm = torch.zeros(n, device=device, dtype=torch.bool)
    warm[ids[steps]] = True

    @torch.no_grad()
    def predict(contexts):
        ctx = torch.as_tensor(contexts, device=device)
        scores = encode(ctx) @ output.weight.T
        return scores.masked_fill(~warm, -torch.inf).cpu().numpy()
    return predict


def top(scores, blocked):
    scores = np.asarray(scores, dtype="f4").copy()
    scores[blocked] = -np.inf
    idx = best_indices(scores, min(K, len(scores)))
    return idx[np.isfinite(scores[idx])]


def sparse_top(row, blocked):
    row = row.tocsr()
    row.sort_indices()
    keep = ~np.isin(row.indices, blocked) & (row.data > 0)
    data = row.data[keep]
    return row.indices[keep][best_indices(data, min(K, len(data)))]


def retrieve(history, queries, n, day, device, methods):
    h = np.empty(history.height, EVENT)
    for field in EVENT.names:
        h[field] = history[field].to_numpy()
    cut = day * DAY
    users, x = interactions(h, n, cut)
    demand = np.asarray(x.sum(axis=0)).ravel()
    popularity = np.argsort(-demand, kind="stable")
    norm = np.sqrt(np.asarray(x.power(2).sum(axis=0)).ravel())
    unit = x.multiply(1 / np.maximum(norm, 1e-8)).tocsr()
    transposed = unit.T.tocsr()
    recent = h[h["t"] >= cut - 10 * DAY]
    graph = 2 * build_graph(recent, n, True) + build_graph(recent, n, False)
    graph = graph.multiply((1 + demand) ** -.35).tocsr()
    rows = np.searchsorted(users, queries["u"].to_numpy())
    contexts = np.full((len(rows), 20), n, dtype=np.int64)
    blocked_lists, result = [], []
    for j, (u, a, _) in enumerate(queries.iter_rows()):
        lo, hi = np.searchsorted(h["u"], [u, u + 1])
        seq = h[lo:hi]
        blocked = np.unique(np.r_[a, seq["i"][seq["e"] == 3]])
        blocked_lists.append(blocked)
        tail = seq["i"][-20:]
        if tail[-1] != a:
            tail = np.r_[tail[-19:], a]
        contexts[j, -len(tail):] = tail
        seeds = list(dict.fromkeys([a, *seq["i"][-64:][::-1]]))[:6]
        weights = 1 / np.arange(1, len(seeds) + 1, dtype="f4") ** .65
        seed = csr_matrix((weights, ([0] * len(seeds), seeds)), shape=(1, n))
        pop = popularity[:K + len(blocked)]
        result.append(dict(popular=pop[~np.isin(pop, blocked)][:K],
                           repeat=sparse_top(x[rows[j]], blocked),
                           itemknn=sparse_top((seed @ transposed) @ unit, blocked),
                           graph=sparse_top(seed @ graph, blocked)))
    if "als" in methods:
        from implicit.cpu.als import AlternatingLeastSquares
        als = AlternatingLeastSquares(factors=48, iterations=10, regularization=.1,
                                      alpha=20., random_state=42, num_threads=4)
        als.fit(x, show_progress=False)
        for j, row in enumerate(rows):
            score = als.item_factors @ als.user_factors[row]
            score[norm == 0] = -np.inf
            result[j]["als"] = top(score, blocked_lists[j])
    for name in ("cbow", "gru"):
        if name not in methods:
            continue
        predict = train_sequence(h, n, name, device)
        for start in range(0, len(rows), 64):
            batch = contexts[start:start + 64]
            if predict is None:
                for j in range(start, start + len(batch)):
                    result[j][name] = np.empty(0, dtype=int)
                continue
            for j, score in enumerate(predict(batch), start):
                result[j][name] = top(score, blocked_lists[j])
        del predict
    return result


def evaluate(queries, predictions, methods, ids, path):
    discount = 1 / np.log2(np.arange(2, 12))
    totals = {}
    records = []
    for (user, anchor, gold), sources in zip(queries.iter_rows(), predictions, strict=True):
        fused = {}
        labels = set(gold)
        ideal = discount[:len(labels)].sum()
        for name in methods:
            for rank, item in enumerate(sources[name], 1):
                fused[item] = fused.get(item, 0.) + 1 / (60 + rank)
            pool = sorted(fused, key=lambda i: (-fused[i], i))[:K]
            for key, items in [(name, sources[name]), ("through_" + name, pool)]:
                hits = np.array([i in labels for i in items], dtype=bool)
                values = totals.setdefault(key, np.zeros(5))
                values += [hits[:100].sum() / len(labels), hits.sum() / len(labels),
                           discount[:hits.sum()].sum() / ideal,
                           discount[:len(hits)] @ hits[:10] / ideal, len(items)]
        records.append((user, int(ids[anchor]), ids[gold].tolist(), ids[pool].tolist()))
    pl.DataFrame(records, schema=["user_id", "anchor_item_id", "targets", "candidates"],
                 orient="row").write_parquet(path)
    return {k: v.tolist() for k, v in totals.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "raw")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--per-band", type=int, default=1, help="0 for all request markets")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--classic-only", action="store_true")
    parser.add_argument("--skip-als", action="store_true")
    args = parser.parse_args()
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    methods = [m for m in METHODS if not (args.skip_als and m == "als")
               and not (args.classic_only and m in ("gru", "cbow"))]
    from graph_rank import verify_work
    verify_work(work / "settings.json", dict(per_band=args.per_band, methods=methods,
                version=1, files={f.name: [f.stat().st_size, f.stat().st_mtime_ns]
                                  for f in args.data.glob("*.parquet")}))
    if not (work / "events.parquet").exists():
        prepare_markets(args.data, work, args.per_band)
    torch.set_num_threads(4)
    items = pl.read_parquet(work / "items.parquet")
    import pyarrow.parquet as pq
    import pyarrow.dataset as ds
    import tempfile
    if not (work / "parts").exists():
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            events = pq.ParquetFile(work / "events.parquet")
            chunks = (pl.from_arrow(b).with_columns((pl.col("market") % 64).alias("part"))
                      .to_arrow().to_batches()[0] for b in events.iter_batches(batch_size=500000))
            first = next(chunks)
            from itertools import chain
            ds.write_dataset(chain([first], chunks), Path(tmp) / "parts", schema=first.schema,
                             format="parquet", partitioning=["part"], max_open_files=64)
            (Path(tmp) / "parts").rename(work / "parts")
    report = {}
    names = ["recall100", "recall500", "oracle_ndcg10", "ndcg10", "mean_size"]
    for day in DAYS:
        total, count = {}, 0
        for part in sorted((work / "parts").iterdir()):
            frame = pl.read_parquet(part / "*.parquet")
            groups = frame.partition_by("market", as_dict=True)
            catalog = items.filter(pl.col("market") % 64 == int(part.name))
            for (market,), cat in catalog.group_by("market", maintain_order=True):
                if (market,) not in groups:
                    continue
                m = int(market)
                events = (groups[(market,)].with_columns(pl.col("i") - int(cat["idx"][0]))
                          .sort("u", "t", "i", "e"))
                hist, queries = split(events, day)
                if queries.is_empty():
                    continue
                stem = work / f"day{day}_market{m}"
                metrics = stem.with_suffix(".json")
                if not metrics.exists() or not stem.with_suffix(".parquet").exists():
                    torch.manual_seed(42 + m)
                    results = retrieve(hist, queries, len(cat), day, args.device, methods)
                    sums = evaluate(queries, results, methods, cat["item_id"].to_numpy(),
                                    stem.with_suffix(".parquet"))
                    atomic_json(metrics, sums)
                for key, values in json.loads(metrics.read_text()).items():
                    total[key] = total.get(key, np.zeros(5)) + values
                count += len(queries)
                print(day, m, len(queries), flush=True)
        if not count:
            raise ValueError(f"No positive queries for day {day}")
        report[str(day)] = dict(queries=count, scores={
            key: dict(zip(names, values / count)) for key, values in total.items()})
        atomic_json(work / "report.json", report)
        print(json.dumps(report[str(day)], indent=2), flush=True)


if __name__ == "__main__":
    main()
