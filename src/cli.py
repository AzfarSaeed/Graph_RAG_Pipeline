import argparse
import json
import sys
from dataclasses import asdict
from .workflow import (
    Ingest, Query, Limits, INDEX, HYBRID, VECTOR, generate, open_services, run
)


def show(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def progress(message):
    print(message, file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--store", default="storage/graph")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index").add_argument("files", nargs="+")
    commands.add_parser("list")
    commands.add_parser("facts")
    ask = commands.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--vector", action="store_true")
    ask.add_argument("--answer", action="store_true")
    ask.add_argument("--hops", type=int, default=2)
    ask.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    limits = Limits(hops=getattr(args, "hops", 2), passages=getattr(args, "limit", 5))
    with open_services(args.store, limits) as ctx:
        if args.command == "index":
            ctx.report = progress
            for file in args.files:
                progress(f"Reading {file}")
                result = run(Ingest(file), ctx, INDEX)
                show(dict(file=file, receipt=result.receipt, trace=result.trace,
                          extracted=sum(map(len, result.batches))))
        elif args.command == "list":
            show(ctx.store.list_documents())
        elif args.command == "facts":
            show([dict(row) for row in ctx.store.db.execute("SELECT * FROM facts LIMIT 100")])
        else:
            steps = VECTOR if args.vector else HYBRID
            if args.answer:
                steps += (generate,)
            result = asdict(run(Query(args.question), ctx, steps))
            result["hits"] = [{k: hit[k] for k in ("chunk_id", "score")}
                              for hit in result["hits"]]
            show(result)


if __name__ == "__main__":
    main()
