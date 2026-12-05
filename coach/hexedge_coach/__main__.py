"""HexEdge Coach command line.

    python -m hexedge_coach                 start the coach (http://127.0.0.1:8766)
    python -m hexedge_coach refresh         fetch MetaTFT data now (about 1 minute, 1 request/s)
    python -m hexedge_coach brand           re-derive the page's logos from ../brand
    python -m hexedge_coach icons           store every champion, item, trait and augment icon under static/icons (MetaTFT CDN, 1 req/s; augments from the recorder)
    python -m hexedge_coach eval [--sessions DIR]
                                            how well the coach's parts work on MetaTFT's boards and your games
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import ROOT, load


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hexedge_coach")
    ap.add_argument("--config", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("serve")
    sub.add_parser("refresh")
    sub.add_parser("brand")
    sub.add_parser("icons")
    ev = sub.add_parser("eval")
    ev.add_argument("--sessions", type=Path, default=ROOT.parent / "recorder" / "data" / "sessions",
                    help="the recorder's sessions folder (read directly, so the recorder needn't run)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)          # one line per long-poll is noise
    cfg = load(args.config)

    if args.cmd == "refresh":
        from .engine import Engine

        eng = Engine(cfg)
        eng.load_all(offline=False)
        m = eng.meta("standard")
        du = eng.metas.get((False, True))
        print(json.dumps({"standard": m.summary() if m else {"error": eng.last_error},
                          "double_up": du.summary() if du else {"error": eng.du_error}}, indent=2, default=str))
        from .icons import sync_all

        print(json.dumps(sync_all(eng.client), indent=2))
        return 0 if m else 1

    if args.cmd == "icons":
        from .icons import sync_all
        from .metatft import MetaClient

        out = sync_all(MetaClient(cfg.cache_dir))
        print(json.dumps({k: {**v, "missing": len(v["missing"]), "missing_ids": v["missing"][:20]}
                          for k, v in out.items()}, indent=2))
        return 0

    if args.cmd == "brand":
        from .brand import sync

        written = sync()
        print("\n".join(str(f) for f in written) if written else "logos already match brand/")
        return 0

    if args.cmd == "eval":
        from .evaluate import run

        print(json.dumps(run(cfg, args.sessions), indent=2, default=str))
        return 0

    import uvicorn

    from .app import create_app

    uvicorn.run(create_app(cfg), host=cfg.host, port=cfg.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
