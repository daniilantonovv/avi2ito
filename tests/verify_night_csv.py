from pathlib import Path
import argparse
import csv
import json
import os
os.environ.setdefault('POLARS_MAX_THREADS', '4')
import polars as pl
import pyarrow.parquet as pq


def verify(data, output, *, check_extra=True):
    if not __debug__:
        raise RuntimeError("Run the verifier without -O")
    main = pl.read_parquet(data / 'requests.parquet')
    assert main.height == main["request_id"].n_unique() == 31038
    extra = main
    filename = "answer.csv"
    if check_extra:
        filename = "answer_extra.csv"
        extra = pl.read_parquet(data / "requests_extra.parquet")
        assert extra.height == 539098
        assert not len(main.join(extra, on=main.columns, how="anti"))
    expected = extra.height
    assert (output / 'answer.csv').stat().st_size <= 5_000_000
    wanted = set(main['request_id'])
    matched = {}
    counts = []
    markets = ['microcat_id', 'region_id']
    cat = pl.read_parquet(data / 'catalog.parquet').select('item_id', *markets).drop_nulls()
    sizes = cat.group_by(markets).len('n').sort(markets).with_row_index('market')
    cat = cat.join(sizes, on=markets).select('item_id', 'market', 'n')
    assert cat['item_id'].n_unique() == len(cat)
    extra = extra.with_row_index('row').join(cat, left_on='anchor_item_id', right_on='item_id').sort('row')
    assert extra.height == extra['request_id'].n_unique() == expected
    contacts = []
    for batch in pq.ParquetFile(data / 'history.parquet').iter_batches(batch_size=500000,
                                                                       columns=['event_type', 'event_time_offset_us', 'user_id', 'item_id']):
        contacts.append(pl.from_arrow(batch).filter((pl.col('event_type') == 'first_text_message') &
                                                    (pl.col('event_time_offset_us') < 0)).select('user_id', 'item_id'))
    contacted = pl.concat(contacts).unique().join(cat.select('item_id', 'market'), on='item_id')
    blocked = contacted.group_by('user_id', 'market').len('past')
    extra = extra.join(blocked, on=['user_id', 'market'], how='left').join(
        contacted.select('user_id', pl.col('item_id').alias('anchor_item_id')).with_columns(anchor_contacted=pl.lit(1)),
        on=['user_id', 'anchor_item_id'], how='left').sort('row')
    eligible = extra['n'].cast(pl.Int64) - extra['past'].fill_null(0) - 1 + extra['anchor_contacted'].fill_null(0)
    with (output / filename).open(encoding='utf-8', newline='') as f:
        reader = csv.reader(f)
        assert next(reader) == ['request_id', 'item_ids']
        parts = []
        for (rid, a), k, (key, answer) in zip(extra.select('request_id', 'anchor_item_id').iter_rows(), eligible, reader, strict=True):
            ids = list(map(int, answer.split()))
            assert key == rid and a not in ids and len(ids) == len(set(ids)) == min(10, k), rid
            if rid in wanted:
                matched[rid] = answer
            counts.append(len(ids))
            parts.append(ids)
    with (output / 'answer.csv').open(encoding='utf-8', newline='') as f:
        reader = csv.reader(f)
        assert next(reader) == ['request_id', 'item_ids']
        for rid, row in zip(main['request_id'], reader, strict=True):
            assert row == [rid, matched[rid]]
    result = extra.select('market', 'user_id').with_columns(pl.Series('item_id', parts, dtype=pl.List(pl.Int32)))
    pairs = result.explode('item_id').drop_nulls('item_id')
    assert not len(pairs.join(cat, on=['market', 'item_id'], how='anti'))
    assert not len(pairs.join(contacted, on=['user_id', 'item_id'], how='semi'))
    return dict(main=len(matched), extra=len(counts) if check_extra else 0, distribution={k: counts.count(k) for k in sorted(set(counts))},
                items=len(pairs), valid=True)


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    default = base / "reproduce" / "data"
    if not (default / "catalog.parquet").exists() and (base / "data/raw").is_dir():
        default = base / "data/raw"
    parser = argparse.ArgumentParser(description=__doc__)
    reference = base / "submissions" / "v21_full_gmzbfj6x"
    parser.add_argument("output", nargs="?", type=Path, default=reference,
                        help="Directory with answer.csv, or answer.csv itself")
    parser.add_argument("--data", type=Path, default=default, help="Input Parquet directory")
    parser.add_argument("--extra", action="store_true", help="Also require the expanded CSV")
    args = parser.parse_args()
    output = args.output
    if output.is_file():
        if output.name != "answer.csv":
            parser.error("Expected answer.csv")
        output = output.parent
    expanded = args.extra or (output / "answer_extra.csv").is_file()
    print(json.dumps(verify(args.data, output, check_extra=expanded), indent=2))
