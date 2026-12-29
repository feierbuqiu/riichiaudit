"""How good is the wait of a riichi declared with the drawn tile, compared with one declared with a tile from the hand?

    python -m riichiaudit.recounts.tsumogiri_riichi --base DIR

A good shape is a wait with a two-sided part (three-way waits and the like included).  All test games, each room
separately; only riichi_samples is read.
"""

from __future__ import annotations

import pyarrow.parquet as pq

from riichiaudit.recounts import common as C


def one(path):
    t = pq.read_table(path, columns=["source", "split", "decl_tsumogiri", "good_shape", "wait_class"],
                      filters=[("split", "=", "test")])
    groups = t.group_by(["source", "decl_tsumogiri", "good_shape", "wait_class"]).aggregate([([], "count_all")])
    out = {}
    for x in groups.to_pylist():
        k = (x["source"], bool(x["decl_tsumogiri"]), bool(x["good_shape"]), x["wait_class"])
        out[k] = out.get(k, 0) + x["count_all"]
    return out


def main(argv=None):
    args = C.arguments(__doc__, parts=0, argv=argv)
    paths = [C.part_file(args.base, "riichi_samples", piece) for piece in C.chosen_parts(args, "riichi_samples")]
    total = {}
    with C.workers(args.procs) as pool:
        for d in pool.map(one, paths, chunksize=16):
            for k, v in d.items():
                total[k] = total.get(k, 0) + v
    report = {}
    for source in sorted({k[0] for k in total}):
        for tsumogiri, name in ((True, "riichi on the drawn tile"), (False, "riichi from hand")):
            n = sum(v for k, v in total.items() if k[0] == source and k[1] == tsumogiri)
            if not n:
                continue
            good = sum(v for k, v in total.items() if k[0] == source and k[1] == tsumogiri and k[2])
            classes = {}
            for k, v in total.items():
                if k[0] == source and k[1] == tsumogiri:
                    classes[k[3]] = classes.get(k[3], 0) + v
            report[f"{C.room_name(source)}, {name}"] = {
                "count": n, "good_shape_percent": round(100 * good / n, 2),
                "by_wait_class_percent": {c: round(100 * v / n, 1)
                                          for c, v in sorted(classes.items(), key=lambda z: -z[1])[:9]}}
    C.write(args.out, "tsumogiri_riichi", report, full=C.full_run(args))


if __name__ == "__main__":
    main()
