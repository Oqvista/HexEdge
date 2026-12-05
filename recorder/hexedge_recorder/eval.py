"""Evaluation against hand-checked ground truth: ``python -m hexedge_recorder.eval <session>``.

Ground truth lives in ``<session>/ground_truth/`` (git-ignored with the session):

* ``stage.json``: ``{"views": {"<view_idx>": "X-Y", ...}, "checked_by": "...", "date": "..."}``
* ``owner.json``: ``{"views": {"<view_idx>": "<player name>" | "self", ...}, ...}``

Metrics that need later milestones (unit detection, champion top-1/top-3, star,
item and cell accuracy, trait-panel consistency) are reported as ``null`` with
the milestone that adds them. Nothing is estimated without ground truth.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .config import load_config


def _load(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _acc(pairs: list[tuple[Any, Any]]) -> dict[str, Any] | None:
    if not pairs:
        return None
    ok = sum(1 for pred, gt in pairs if pred == gt)
    return {"correct": ok, "of": len(pairs), "accuracy": round(ok / len(pairs), 4)}


def _ratio(ok: int, n: int) -> dict[str, Any] | None:
    return {"correct": ok, "of": n, "accuracy": round(ok / n, 4)} if n else None


def champion_metrics(cfg: Any) -> dict[str, Any]:
    """Leave-one-out top-1/top-3 over every labelled crop (all sessions).

    A crop's neighbours may not come from the same session and stage: the same
    unit seen again in the next view of that round would make it far too easy.
    """
    from .analysis.classify import NOT_UNIT, LabelStore, build_classifier, get_embedder

    store = LabelStore(cfg)
    emb = get_embedder(cfg)
    knn = build_classifier(store, emb, cfg)
    recs = store.all()
    meta = [(recs[c].get("session"), recs[c].get("stage")) for c in knn.ids]
    # scored on your labels only: auto-accepted guesses are references, not answers (not-visible isn't indexed)
    keep = [i for i, lab in enumerate(knn.labels) if lab != NOT_UNIT and not recs[knn.ids[i]].get("auto")]
    if not keep:
        return {"champion_top1": None, "champion_top3": None,
                "champion_eval": f"no champion labels yet (embedder {emb.name})"}
    exclude = [{j for j, m in enumerate(meta) if m == meta[i] and m != (None, None)} | {i} for i in keep]
    preds = knn.predict(knn.emb[keep], exclude=exclude)
    top1 = sum(p.champion == knn.labels[i] for p, i in zip(preds, keep))
    top3 = sum(knn.labels[i] in [n for n, _ in p.top3] for p, i in zip(preds, keep))
    errors: dict[str, int] = {}
    for p, i in zip(preds, keep):
        if p.champion != knn.labels[i]:
            k = f"{knn.labels[i]} -> {p.champion or 'unknown'}"
            errors[k] = errors.get(k, 0) + 1
    return {"champion_top1": _ratio(top1, len(keep)), "champion_top3": _ratio(top3, len(keep)),
            "champion_unknown": sum(p.champion is None for p in preds),
            "champion_eval": f"leave-one-out over {len(keep)} labelled champion crops ({len(set(knn.labels))} labels), "
                             f"no neighbours from the same session+stage; embedder {emb.name}",
            "champion_confusions": dict(sorted(errors.items(), key=lambda kv: -kv[1])[:15]),
            "champion_tracks": track_metrics(cfg, knn, recs, meta, keep, emb.name)}


def track_metrics(cfg: Any, knn: Any, recs: dict[str, Any], meta: list[Any], keep: list[int],
                  embedder: str) -> dict[str, Any] | None:
    """Image-level vs track-level top-1 under one strict rule: a labelled crop's neighbours may come
    neither from its session+stage nor from its own track (otherwise the vote would see its own labels)."""
    import numpy as np

    from collections import defaultdict

    track_of: dict[str, str] = {}
    members: dict[tuple[str, str], list[str]] = {}
    E: dict[str, Any] = {}
    unit_of: dict[str, dict[str, Any]] = {}
    for sess in {m[0] for m in meta if m[0]}:
        d = cfg.sessions_dir / sess
        units, npz = _load(d / "views" / "units.json"), d / "units" / "embeddings.npz"
        if units is None or not npz.exists():
            continue
        z = np.load(npz, allow_pickle=False)
        if str(z["embedder"]) != embedder:
            continue
        E.update(zip(z["ids"].tolist(), z["emb"]))
        for v in units["views"]:
            for u in v.get("units") or []:
                if u.get("crop_id"):
                    unit_of[u["crop_id"]] = u
                if u.get("track_id") and u.get("crop_id"):
                    track_of[u["crop_id"]] = f"{sess}/{u['track_id']}"
                    members.setdefault((sess, u["track_id"]), []).append(u["crop_id"])
    if not track_of:
        return None
    from .analysis.tracks import add_votes, decide, occluded

    idx = {c: i for i, c in enumerate(knn.ids)}
    img_ok = trk_ok = trk_answered = in_multi = n = 0
    occ = [0, 0, 0]          # labelled crops under a name plate: n, image right, track right
    for i in keep:
        cid, label = knn.ids[i], knn.labels[i]
        tkey = track_of.get(cid)
        mem = members.get(tuple(tkey.split("/", 1)), [cid]) if tkey else [cid]   # type: ignore[arg-type]
        mem = [c for c in mem if c in E] or [cid]
        excl = {j for j, m in enumerate(meta) if m == meta[i] and m != (None, None)} | {i}
        excl |= {idx[c] for c in mem if c in idx}
        own = knn.predict(knn.emb[i:i + 1], exclude=[excl])[0]
        M = np.stack([E[c] if c in E else knn.emb[i] for c in mem])
        votes: dict[str, float] = defaultdict(float)
        for c, p in zip(mem, knn.predict(M, exclude=[excl] * len(mem))):
            add_votes(votes, {"prediction": p.to_json(), "occluded": (unit_of.get(c) or {}).get("occluded", 0.0)})
        champ = decide(votes)[0]
        n += 1
        in_multi += len(mem) > 1
        img_ok += own.champion == label
        trk_ok += champ == label
        trk_answered += champ is not None
        if occluded(unit_of.get(cid) or {}):
            occ[0] += 1
            occ[1] += own.champion == label
            occ[2] += champ == label
    return {"image_top1": _ratio(img_ok, n), "track_top1": _ratio(trk_ok, n),
            "track_answered": trk_answered, "labelled_in_multi_view_tracks": in_multi,
            "occluded": {"labelled": occ[0], "image_top1": _ratio(occ[1], occ[0]), "track_top1": _ratio(occ[2], occ[0])},
            "rule": "no neighbours from the same session+stage or from the crop's own track"}


def unit_metrics(session: Path, cfg: Any = None) -> dict[str, Any]:
    """M4 metrics from ``views/units.json``, your labels and the view check (``ground_truth/units.json``)."""
    units = _load(session / "views" / "units.json")
    out: dict[str, Any] = {k: None for k in ("unit_detection", "star_accuracy", "item_accuracy", "cell_accuracy",
                                             "trait_panel_consistency", "champion_top1", "champion_top3")}
    if units is None:
        out["units_note"] = "no views/units.json: run the units stage"
        return out
    by_view = {str(v["view_idx"]): v for v in units["views"]}
    gt = (_load(session / "ground_truth" / "units.json") or {}).get("views", {})
    det = tp = missed = cell_ok = cell_n = item_ok = item_n = star_ok = star_n = 0
    slot_ok = slot_n = 0
    from .analysis import checks as CK
    from .analysis import removed as R

    gone = R.load(session)                      # detections you removed: false detections of the detector
    for vi, g in gt.items():
        v = by_view.get(vi)
        if v is None:
            continue
        asp = CK.aspects_of(g)
        if "pos" in asp:                        # detection is complete only in views whose positions you checked
            missed += int(g.get("missed", 0))
            det += len(gone.get(int(vi), []))
        for u in v.get("units") or []:
            chk = (g.get("units") or {}).get(str(u["idx"]), {})
            if "pos" in asp:
                det += 1
            if chk.get("not_unit"):
                continue
            if "pos" in asp:
                tp += 1
            pred = u.get("cell") or (f"bench_{u['bench_slot']}" if u.get("bench_slot") else None)
            if "pos" not in asp:
                pass
            elif chk.get("true_pos"):           # the position you confirmed or set: robust to a changed detector
                cell_n += 1
                cell_ok += pred == chk["true_pos"]
            elif pred:
                cell_n += 1
                cell_ok += bool(chk.get("cell_ok", True))
            if "items" not in asp:
                pass
            else:
                item_n += 1
                truth = chk.get("true_items")
                if truth is not None:           # corrected slot by slot: compare names ("?" = found but not identified)
                    found = [it.get("name") or "?" for it in u.get("items") or []]
                    found += ["no item"] * (3 - len(found))
                    truth = (list(truth) + ["no item"] * 3)[:3]
                    slot_n += 3
                    slot_ok += sum(a == b for a, b in zip(found, truth))
                    item_ok += found == truth
                else:
                    item_ok += bool(chk.get("items_ok", True))
            if "star" not in asp:
                pass
            elif chk.get("true_star"):
                star_n += 1
                star_ok += u.get("star") == chk["true_star"]
            elif u.get("star") is not None:
                star_n += 1
                star_ok += bool(chk.get("star_ok", True))
    out["unit_detection"] = {"precision": _ratio(tp, det), "recall": _ratio(tp, tp + missed),
                             "checked_views": sum("pos" in CK.aspects_of(g) for g in gt.values())} if gt else None
    out["cell_accuracy"] = _ratio(cell_ok, cell_n)
    out["item_accuracy"] = _ratio(item_ok, item_n)
    out["item_slot_accuracy"] = _ratio(slot_ok, slot_n)      # only units whose items you corrected
    star_labels = None
    if cfg is not None:
        from .analysis.classify import NOT_UNIT, NOT_VISIBLE, LabelStore

        recs = [r for c, r in LabelStore(cfg).all().items() if c.startswith(session.name + "_v")]
        lab = [r for r in recs if r["label"] != NOT_UNIT and r.get("star") and r.get("star_detected")]   # incl. not visible
        star_labels = _ratio(sum(r["star"] == r["star_detected"] for r in lab), len(lab))
        out["labelled_detections"] = {"units": sum(r["label"] != NOT_UNIT for r in recs),
                                      "not_a_unit": sum(r["label"] == NOT_UNIT for r in recs),
                                      "not_visible": sum(r["label"] == NOT_VISIBLE for r in recs)}
        out.update(champion_metrics(cfg))
    out["star_accuracy"] = {"view_check": _ratio(star_ok, star_n), "labels": star_labels}
    cons = [v["trait_consistency"]["score"] for v in units["views"]
            if v.get("trait_consistency") and v["trait_consistency"].get("score") is not None]
    out["trait_panel_consistency"] = {"mean": round(sum(cons) / len(cons), 4), "boards": len(cons)} if cons else None
    return out


def evaluate(session: Path, cfg: Any = None) -> dict[str, Any]:
    gt_dir = session / "ground_truth"
    hud = _load(session / "views" / "hud.json")
    owner = _load(session / "views" / "owner.json")
    rep: dict[str, Any] = {"session": session.name}

    gt_stage = (_load(gt_dir / "stage.json") or {}).get("views", {})
    if hud and gt_stage:
        by = {str(e["view_idx"]): e for e in hud["views"]}
        smoothed = [(by[k].get("stage"), v) for k, v in gt_stage.items() if k in by]
        raw = [(by[k].get("stage_raw"), v) for k, v in gt_stage.items() if k in by]
        rep["stage"] = _acc(smoothed)
        rep["stage_raw_ocr"] = _acc(raw)
        rep["stage_errors"] = [{"view": int(k), "pred": by[k].get("stage"), "raw": by[k].get("stage_raw"), "gt": v}
                               for k, v in gt_stage.items() if k in by and by[k].get("stage") != v]
    else:
        rep["stage"] = None

    gt_owner = (_load(gt_dir / "owner.json") or {}).get("views", {})
    if owner and gt_owner:
        by = {str(d["view_idx"]): d for d in owner["views"]}
        norm = lambda s: (s or "").casefold().replace(" ", "")  # noqa: E731
        pairs = [(norm(by[k].get("owner")), norm(v)) for k, v in gt_owner.items() if k in by]
        rep["owner"] = _acc(pairs)
        rep["owner_errors"] = [{"view": int(k), "pred": by[k].get("owner"), "conf": by[k].get("conf"),
                                "source": by[k].get("source"), "gt": v}
                               for k, v in gt_owner.items() if k in by and norm(by[k].get("owner")) != norm(v)]
    else:
        rep["owner"] = None

    rep.update(unit_metrics(session, cfg))
    (session / "analysis").mkdir(exist_ok=True)
    (session / "analysis" / "eval.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hexedge_recorder.eval")
    ap.add_argument("session")
    a = ap.parse_args(argv)
    cfg = load_config()
    rep = evaluate(cfg.sessions_dir / a.session, cfg)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
