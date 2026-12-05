"""Command line entry point: ``python -m hexedge_recorder [command]``.

Commands:
    serve (default)          run the web app on 127.0.0.1
    record --seconds N       headless test recording (no web UI)
    monitors                 list monitors and their config index
    ddragon                  fetch/cache Data Dragon static data for the current set
    check-alignment SESSION  M1 acceptance (a): key/frame alignment from a stopwatch run
    export SESSION           write SESSION/export/match.json from the post-game stage outputs
    finetune [--no-eval] [--replace]
                             fine-tune DINOv2 on your labels; replaces data/models/dinov2_ft.pt only if better
    riot-join SESSION        compare final boards with Match-V1 (needs RIOT_API_KEY; --labels: auto-labels)
    metatft [--migrate-labels] [--dry-run] [--set auto|pbe|live] [--refresh] [--no-icons]
                             label vocabulary from MetaTFT's unit and augment lists (+ icons); rename labels to it
    augments [SESSION...] [--rename]
                             every player's augments (strip, crops, names); --rename: from the saved crops only
    multiframe-eval [SESSION...]  recognition with the view's other frames vs one frame (labelled crops)
    schema [--check]         write the JSON Schemas to recorder/schemas/ (--check: fail if they're outdated)
"""

from __future__ import annotations

import argparse
import json
import shutil
import logging
import sys
import time
from pathlib import Path

from .config import load_config
from .logging_setup import setup_logging


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="hexedge_recorder")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("serve")
    rec = sub.add_parser("record")
    rec.add_argument("--seconds", type=float, default=10.0)
    rec.add_argument("--no-keys", action="store_true", help="don't start the keyboard hook")
    sub.add_parser("monitors")
    dd = sub.add_parser("ddragon")
    dd.add_argument("--version", default=None, help="Data Dragon version (default: latest)")
    dd.add_argument("--no-icons", action="store_true")
    al = sub.add_parser("check-alignment")
    al.add_argument("session")
    ex = sub.add_parser("export")
    ex.add_argument("session")
    fte = sub.add_parser("finetune")
    fte.add_argument("--no-eval", action="store_true", help="skip the leave-one-session-out comparison")
    fte.add_argument("--epochs", type=int, default=12)
    fte.add_argument("--blocks", type=int, default=4, help="how many of the last transformer blocks to train")
    fte.add_argument("--occlusion", type=float, default=0.4, help="share of training crops with a fake unit in front")
    fte.add_argument("--compare", action="store_true", help="also evaluate fine-tuning without the fake occlusion")
    fte.add_argument("--force", action="store_true", help="train even while the game runs")
    fte.add_argument("--replace", action="store_true",
                     help="replace the current model without comparing (normally only a better model replaces it)")
    mt = sub.add_parser("metatft")
    mt.add_argument("--set", default="auto", choices=("auto", "pbe", "live"))
    mt.add_argument("--refresh", action="store_true", help="re-fetch MetaTFT's files even if cached")
    mt.add_argument("--no-icons", action="store_true")
    mt.add_argument("--migrate-labels", action="store_true", help="rename labels to MetaTFT's names (backup first)")
    mt.add_argument("--dry-run", action="store_true", help="with --migrate-labels: only show what would change")
    rj = sub.add_parser("riot-join")
    rj.add_argument("session")
    rj.add_argument("--labels", action="store_true", help="add confident one-to-one matches as labels (source riot)")
    aug = sub.add_parser("augments")
    aug.add_argument("sessions", nargs="*", help="session ids (default: every analysed session)")
    aug.add_argument("--rename", action="store_true", help="only name again from the saved crops (after labels)")
    mfe = sub.add_parser("multiframe-eval")
    mfe.add_argument("sessions", nargs="*", help="default: every session with labels")
    ds = sub.add_parser("dataset", help="views with unit and item boxes (COCO + YOLO) for whole-image training")
    ds.add_argument("--checked-only", action="store_true", help="only views you checked (complete annotations)")
    ds.add_argument("--include-combat", action="store_true", help="also combat views (units mid-fight)")
    ds.add_argument("--copy", action="store_true", help="copy the pictures instead of hard-linking them")
    ds.add_argument("--out", default=None, help="output directory (default: data/datasets/<timestamp>)")
    dt = sub.add_parser("detector", help="whole-image unit detector: train on unchecked views, test on checked ones")
    dt.add_argument("action", choices=["train", "eval", "both"])
    dt.add_argument("--iters", type=int, default=4000)
    dt.add_argument("--batch", type=int, default=4)
    dt.add_argument("--force", action="store_true", help="train even while the game is running")
    oc = sub.add_parser("occupancy", help="two-stage: occupied slots from the whole picture, then champions per slot")
    oc.add_argument("action", choices=["train", "eval", "both", "info", "restore"],
                    help="both = train, then evaluate on the held-out views and keep the new model only if it "
                         "scores at least as well; info = the current model and the checked views there are now; "
                         "restore = put the model from before the last 'both' back")
    oc.add_argument("--epochs", type=int, default=40)
    oc.add_argument("--force", action="store_true", help="train even while the game is running")
    oc.add_argument("--replace", action="store_true", help="both: keep the new model even if it scores worse")
    oc.add_argument("--eval-every", type=int, default=5, help="train: score the held-out views every N epochs")
    ck = sub.add_parser("clock", help="scout reminder: build the HUD digit templates, or replay a recorded game")
    ck.add_argument("action", choices=["templates", "replay"])
    ck.add_argument("session", nargs="?", help="replay: the session whose video to read")
    ck.add_argument("--reads", action="store_true", help="replay: print every read, not only the events")
    sc = sub.add_parser("schema")
    sc.add_argument("--check", action="store_true", help="only compare; exit 1 if the files are outdated")
    args = p.parse_args(argv)

    if args.cmd == "schema":   # needs no config, logs or data
        from .store.schema_files import check_schema_files, write_schema_files

        if args.check:
            stale = check_schema_files()
            print("up to date" if not stale else f"outdated: {', '.join(stale)} (run: python -m hexedge_recorder schema)")
            return 1 if stale else 0
        for path in write_schema_files():
            print(path)
        return 0

    cfg = load_config()
    setup_logging(cfg.logs_dir)
    log = logging.getLogger("hexedge_recorder")

    if args.cmd in (None, "serve"):
        import uvicorn

        from .app import create_app

        log.info("serving on http://%s:%d", cfg.server.host, cfg.server.port)
        uvicorn.run(create_app(cfg), host=cfg.server.host, port=cfg.server.port, log_level="warning")
        return 0

    if args.cmd == "monitors":
        from .capture.screen import list_monitors

        for m in list_monitors():
            print(json.dumps(m))
        return 0

    if args.cmd == "record":
        from .capture.keys import KeyListener
        from .capture.session import SessionManager

        mgr = SessionManager(cfg)
        listener = None if args.no_keys else KeyListener(cfg.keys.keymap(), mgr.on_key)
        if listener:
            listener.start()
        try:
            sess = mgr.start()
            t_end = time.monotonic() + args.seconds
            while time.monotonic() < t_end and mgr.recording:
                time.sleep(0.5)
                s = mgr.status()
                print(f"\r{s['elapsed_s']:6.1f}s fps={s['fps']:5.2f} drops={s['dropped_frames']} keys={s['key_count']}",
                      end="", flush=True)
            print()
            mgr.stop()
        finally:
            if listener:
                listener.stop()
        print(json.dumps({k: v for k, v in (sess.manifest()).items() if k != "config"}, indent=2))
        return 0

    if args.cmd == "ddragon":
        from .static_data.ddragon import fetch_static_data

        summary = fetch_static_data(cfg, version=args.version, icons=not args.no_icons)
        from .analysis.item_refs import ItemRefs
        from .store.export import load_index

        linked = ItemRefs(cfg).auto_map(load_index(cfg))     # your custom items that Data Dragon now has
        summary["custom_items_linked"] = [f"{c} -> {d}" for c, d in linked]
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "finetune":
        from .analysis.finetune import run
        from .gameproc import game_running

        if game_running(cfg.analysis.game_process) and not args.force:
            print("the game is running; training would take GPU time from it (use --force to train anyway)",
                  file=sys.stderr)
            return 2
        report = run(cfg, epochs=args.epochs, blocks=args.blocks, evaluate=not args.no_eval,
                     occlusion=args.occlusion, compare=args.compare, replace=args.replace,
                     progress=lambda m: (print(m, flush=True), log.info("finetune: %s", m)))
        print(json.dumps({k: v for k, v in report.items() if k != "eval"} | (
            {"eval_top1": report["eval"]["top1"]} if "eval" in report else {}), indent=2))
        g = report["gate"]
        print(("NEW MODEL SAVED: " if report.get("saved") else "KEPT THE CURRENT MODEL: ") + g["reason"])
        return 0

    if args.cmd == "metatft":
        from .static_data import metatft as MT

        try:
            idx = MT.refresh(cfg, args.set, icons=not args.no_icons, refresh_files=args.refresh)
        except Exception as e:                      # network or format problem
            print(f"metatft: {e}", file=sys.stderr)
            return 1
        units = idx["units"]
        print(json.dumps({"set": idx["set"], "variant": idx["variant"], "release": idx["release"],
                          "shop_units": sum(u["shop"] for u in units), "other_units": sum(not u["shop"] for u in units),
                          "icons": sum(bool(u["icon"]) for u in units), "augments": len(idx.get("augments") or []),
                          "augment_icons": sum(bool(a["icon"]) for a in idx.get("augments") or []),
                          "items": len(idx.get("items") or []),
                          "item_icons": sum(bool(i["icon"]) for i in idx.get("items") or []),
                          "item_frames": sorted({i["frame"] for i in idx.get("items") or [] if i.get("frame_icon")}),
                          "tftflow": idx.get("tftflow"),
                          "requests": idx["requests"],
                          "index": str(MT.index_path(cfg))}, indent=2))
        if args.migrate_labels:
            print(json.dumps(MT.migrate_labels(cfg, dry_run=args.dry_run), indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "augments":
        from .analysis import augments as AUG
        from .store.export import write_export

        book = AUG.Book(cfg)
        if not book:
            print("augments: no MetaTFT augment list yet: run  python -m hexedge_recorder metatft", file=sys.stderr)
            return 1
        sids = args.sessions or [d.name for d in sorted(cfg.sessions_dir.iterdir())
                                 if (d / "views" / "owner.json").exists()]
        for sid in sids:
            d = cfg.sessions_dir / sid
            try:
                summary = AUG.rename(d, cfg, book) if args.rename else AUG.run_augments(d, cfg, book=book)
                if (d / "export" / "match.json").exists():
                    write_export(d, cfg)
            except Exception as e:                  # one bad session never stops the others
                print(f"{sid}: {e}", file=sys.stderr)
                continue
            doc = AUG.load(d) or {}
            print(json.dumps({"session": sid, **{k: summary.get(k) for k in ("views", "no_strip", "cells", "named",
                                                                            "player_slots", "seconds")},
                              "players": {p: [x.get("name") or "?" for x in v]
                                          for p, v in (doc.get("players") or {}).items()}}, ensure_ascii=False))
        return 0

    if args.cmd == "multiframe-eval":
        from .analysis.multiframe_eval import run as mf_eval

        report = mf_eval(cfg, args.sessions or None, progress=lambda m: print(m, flush=True))
        out = cfg.data_dir / "models" / "multiframe_eval.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(json.dumps(report, indent=1))
        return 0

    if args.cmd == "riot-join":
        from .analysis.riot_join import RiotError, join
        from .capture.session import valid_session_id

        d = cfg.sessions_dir / args.session
        if not valid_session_id(args.session) or not (d / "views" / "build.json").exists():
            print(f"no built session: {args.session} (run Analyse first)", file=sys.stderr)
            return 2
        try:
            report = join(d, cfg, labels=args.labels)
        except RiotError as e:
            print(f"riot join: {e}", file=sys.stderr)
            return 1
        print(json.dumps({k: v for k, v in report.items() if k != "players"}, indent=2))
        return 0

    if args.cmd == "check-alignment":
        from .tools.alignment import check_alignment

        report = check_alignment(cfg.sessions_dir / args.session, cfg)
        print(json.dumps(report, indent=2))
        return 0 if report.get("pass") else 1

    if args.cmd == "detector":
        from .analysis import detector
        from .gameproc import game_running

        if args.action != "eval" and game_running(cfg.analysis.game_process) and not args.force:
            print("the game is running; training would take GPU time from it (use --force)", file=sys.stderr)
            return 2
        say = lambda m: (print(m, flush=True), log.info("detector: %s", m))
        if args.action in ("train", "both"):
            detector.train(cfg, iters=args.iters, batch=args.batch, progress=say)
        if args.action in ("eval", "both"):
            r = detector.evaluate(cfg, progress=say)
            print(json.dumps({k: r[k] for k in ("threshold", "test", "pipeline_test", "ms_per_view",
                                                "test_champions_not_in_training")}, indent=2))
        return 0

    if args.cmd == "occupancy":
        from .analysis import occupancy
        from .gameproc import game_running

        if args.action != "eval" and game_running(cfg.analysis.game_process) and not args.force:
            print("the game is running; training would take GPU time from it (use --force)", file=sys.stderr)
            return 2
        md = occupancy.model_dir(cfg)
        # every line, once each (2026-11-30): to the terminal that started this, live into its own run log (follow
        # it with `make occupancy-follow`, from any terminal), and into recorder.log (no second console copy)
        root = logging.getLogger()
        for h in list(root.handlers):
            if type(h) is logging.StreamHandler:
                root.removeHandler(h)
        run_log = None
        if args.action in ("train", "both", "eval"):
            md.mkdir(parents=True, exist_ok=True)
            run_log = (md / f"train_{time.strftime('%Y%m%d-%H%M%S')}.log").open("a", encoding="utf-8")

        def say(m: str) -> None:
            line = f"{time.strftime('%H:%M:%S')} {m}"
            print(line, flush=True)
            if run_log is not None:
                run_log.write(line + "\n")
                run_log.flush()
            log.info("occupancy: %s", m)

        say(f"occupancy {args.action}" + (f": {args.epochs} epochs" if args.action in ("train", "both") else "")
            + (f"; this run's log: {run_log.name}" if run_log is not None else ""))
        kept = ("heatmap.pt", "heatmap.json", "test_scores.json")

        def side() -> dict | None:
            p = md / "heatmap.json"
            return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

        def prev(n: str) -> Path:
            return md / n.replace("heatmap", "heatmap.prev").replace("test_scores", "test_scores.prev")

        if args.action == "info":
            cur = side()
            tr, held = occupancy.collect(cfg)
            evals = sorted(md.glob("eval_2*.json"))
            used = json.loads(evals[-1].read_text(encoding="utf-8")) if evals else {}
            print(json.dumps({"model": cur and {k: cur.get(k) for k in ("trained", "threshold", "split")},
                              "score": cur and (cur.get("held_out") or cur.get("test")),
                              "score_measured_on": cur and ("held-out views" if cur.get("held_out")
                                                            else "the old fixed 100 test views"),
                              "position_checked_views_now": {"train": len(tr), "held_out": len(held)},
                              "the_model_was_trained_on": used.get("train_views") or None,
                              "previous_model_kept": prev("heatmap.pt").exists()}, indent=1))
            return 0
        if args.action == "restore":
            if not prev("heatmap.pt").exists():
                print("no previous model kept (it's kept by 'occupancy both')", file=sys.stderr)
                return 1
            for n in kept:
                if prev(n).exists():
                    shutil.copyfile(prev(n), md / n)
            print(f"restored the model trained {(side() or {}).get('trained')}; re-run the analysis to use it "
                  f"(make reclassify)")
            return 0
        had_model = args.action == "both" and (md / "heatmap.pt").exists() and side() is not None
        if had_model:
            for n in kept:              # the current model, to go back to (restore) or keep if the new one is worse
                if (md / n).exists():
                    shutil.copyfile(md / n, prev(n))
        if args.action in ("train", "both"):
            occupancy.train(cfg, epochs=args.epochs, eval_every=args.eval_every, progress=say)
            if args.action == "train":
                say("trained. The analysis keeps the old threshold until 'occupancy eval' (or use 'both').")
        if args.action in ("eval", "both"):
            r = occupancy.evaluate(cfg, progress=say)
            print(json.dumps({k: r[k] for k in ("thresholds", "held_out", "champions")}, indent=1))
            if had_model:
                # both models on the same held-out views, the ones neither trained on (the previous model may have
                # trained on some of today's held-out views, e.g. before the 100 test views became normal data)
                c = occupancy.compare_models(cfg, [prev("heatmap.pt"), md / "heatmap.pt"], progress=say)
                old, new = (m["score"] or {} for m in c["models"])

                def key(t: dict) -> tuple:
                    return (t.get("f1") or 0, int(str(t.get("boards_all_right", "0/1")).split("/")[0]))

                say(f"on {c['views']} held-out views neither model trained on, slots found: before F1 {old.get('f1')} "
                    f"({old.get('boards_all_right')} boards all right), now F1 {new.get('f1')} "
                    f"({new.get('boards_all_right')})")
                if c["views"] and key(new) < key(old) and not args.replace:
                    for n in kept:
                        if prev(n).exists():
                            shutil.copyfile(prev(n), md / n)
                    say("the new model scores worse: kept the previous one (REPLACE=1 keeps the new one anyway)")
                    return 0
                if not c["views"]:
                    say("no held-out view that neither model trained on: kept the new one without a comparison")
            if args.action == "both":
                say("the new model is in use. Re-run the analysis of your games to apply it: make reclassify")
        return 0

    if args.cmd == "clock":
        from .analysis import round_clock as rc
        from .analysis.calibrate import active_profile

        prof = active_profile(cfg)
        if prof is None or "stage" not in prof.regions:
            print("no calibration profile with a stage region", file=sys.stderr)
            return 2
        r = prof.regions["stage"]
        box = (r.x, r.y, r.w, r.h)
        if args.action == "templates":
            tpl, info = rc.build_templates(cfg.sessions_dir, box, progress=print)
            if tpl is not None:
                tpl.save(rc.template_path(cfg, prof.id))
                info["path"] = str(rc.template_path(cfg, prof.id))
            print(json.dumps(info, indent=1))
            return 0 if tpl is not None else 1
        tpl = rc.ensure_templates(cfg, prof)
        video = cfg.sessions_dir / (args.session or "") / "video.mp4"
        if tpl is None or not args.session or not video.exists():
            print("need digit templates and a session with a video", file=sys.stderr)
            return 2
        s_cfg = cfg.scout_reminder
        tracker = rc.PhaseTracker(s_cfg.lead_s, s_cfg.skip_carousel, s_cfg.skip_pve)

        def show(t: float, rd: rc.Read) -> None:
            if args.reads:
                print(f"{t:8.2f} read {rd.stage or '?'} {rd.timer if rd.timer is not None else '?'}")

        for t, e in rc.replay_video(video, box, tpl, tracker=tracker, on_read=show):
            print(f"{t:8.2f} {e.event:6s} {e.stage or '?':4s} {e.round_phase:9s} {e.seconds_left:3d} s left")
        return 0

    if args.cmd == "dataset":
        from .analysis.dataset import export_dataset

        print(json.dumps(export_dataset(cfg, Path(args.out) if args.out else None, checked_only=args.checked_only,
                                        include_combat=args.include_combat, link=not args.copy), indent=2))
        return 0

    if args.cmd == "export":
        from .capture.session import valid_session_id
        from .store.export import match_path, write_export

        d = cfg.sessions_dir / args.session
        if not valid_session_id(args.session) or not d.is_dir():
            print(f"no such session: {args.session}", file=sys.stderr)
            return 2
        print(json.dumps(write_export(d, cfg), indent=2))
        print(match_path(d))
        return 0

    p.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
