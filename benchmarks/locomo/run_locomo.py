#!/usr/bin/env python3
"""LoCoMo retrieval benchmark for N.I.X. (retrieval only, no LLM answering).

Compares four recall modes on the official LoCoMo conversations (https://github.com/snap-research/locomo):

  cosine_topk    - top k by cosine only (no tier gate, half-life, or link expansion)
  vector         - tiered cosine-similarity recall
  graph          - the neuron graph in nix_brain/brain.py, no emoji palace
  graph_palace   - neuron graph plus 2-of-3 shared-slot palace synapses

Method (same as the frozen internal baseline):
  * every dialogue turn is stored as one memory:  "{session date}. {speaker}: {text}"  (+ image caption);
  * ``created_at`` is the session timestamp; the evaluation clock is 1 hour after the last session, so
    relative recency is preserved;
  * scoring uses ``recall(question, touch=False, memory_max_recall=5)`` and compares the first five returned
    turns to the gold evidence turns: Any-Evidence Hit@5, Full-Evidence Recall@5, MRR@5.
    The printed headline is categories 1-4. Category 5 (adversarial) is its own row and is not inside
    that Hit@5. Questions whose evidence cannot be mapped to an ingested turn are excluded from
    Hit/Recall/MRR only. The 6 Dec 2026 published table is a separate file and still includes category 5.

Usage:
    python scripts/download_model.py                        # bge-small, once
    python benchmarks/locomo/run_locomo.py                  # all 10 conversations (pinned locomo10.json download)
    python benchmarks/locomo/run_locomo.py --limit 1        # quick check
    python benchmarks/locomo/run_locomo.py --embedder hash  # no model: demo quality only

LoCoMo is licensed CC BY-NC 4.0 and is NOT redistributed here; the script downloads it to benchmarks/locomo/data/.
Results are written to benchmarks/locomo/results/ (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

HERE = Path(__file__).resolve().parent
DATA_JSON = HERE / "data" / "locomo10.json"
RESULTS = HERE / "results"
CAT_NAME = {1: "Multi-hop", 2: "Temporal", 3: "Open-domain", 4: "Single-hop", 5: "Adversarial"}
HEADLINE_CATEGORIES = {1, 2, 3, 4}
MODES = ("cosine_topk", "vector", "graph", "graph_palace")
DISCLOSURE = "benchmarks/locomo/TUNING.md"


def refuse_sweep(enabled: bool) -> None:
    if enabled:
        raise SystemExit("the headline entry point refuses --sweep")


def stamp_disclosure(report: dict[str, Any]) -> dict[str, Any]:
    from benchmarks.locomo.protocol import protocol_sha256

    report["disclosure"] = DISCLOSURE
    report["config_sha256"] = protocol_sha256()
    return report


def recall_mode_for(mode: str) -> str:
    """cosine_topk and vector are their own arms. graph_palace still recalls with the graph."""
    return mode if mode in ("vector", "cosine_topk") else "graph"


def abort_if_failed(failed: bool) -> None:
    if failed:
        raise SystemExit(1)


DIA_RE = re.compile(r"D(\d+):(\d+)")
DATE_RE = re.compile(r"(\d{1,2}):(\d{2})\s*(am|pm)\s+on\s+(\d{1,2})\s+([A-Za-z]+),\s+(\d{4})", re.I)
MONTHS = {m: i for i, m in enumerate(
    "January February March April May June July August September October November December".split(), 1)}
UTC = timezone.utc


def parse_session_dt(raw: str) -> datetime:
    m = DATE_RE.fullmatch((raw or "").strip())
    if not m:
        raise ValueError(f"unrecognised LoCoMo date: {raw!r}")
    hh, mm, ap, day, mon, year = m.groups()
    hh, mm = int(hh), int(mm)
    if ap.lower() == "pm" and hh != 12:
        hh += 12
    if ap.lower() == "am" and hh == 12:
        hh = 0
    return datetime(int(year), MONTHS[mon.title()], int(day), hh, mm, tzinfo=UTC)


def canon_dia(dia_id: str) -> str:
    m = DIA_RE.fullmatch((dia_id or "").strip())
    return f"D{int(m.group(1))}:{int(m.group(2))}" if m else (dia_id or "")


def parse_evidence(raw: Any) -> list[str]:
    out: list[str] = []
    for item in raw or []:
        for m in DIA_RE.finditer(str(item)):
            canon = f"D{int(m.group(1))}:{int(m.group(2))}"
            if canon not in out:
                out.append(canon)
    return out


def iter_sessions(conv: dict[str, Any]):
    nums = sorted(int(m.group(1)) for k in conv if (m := re.fullmatch(r"session_(\d+)$", k)) and isinstance(conv[k], list))
    for n in nums:
        yield n, conv[f"session_{n}_date_time"], conv[f"session_{n}"]


def load_locomo() -> list[dict[str, Any]]:
    from benchmarks.locomo.pinned import fetch_pinned, load_inputs, receipt_document

    spec = next(item for item in load_inputs()["files"] if item["id"] == "locomo10")
    DATA_JSON.parent.mkdir(parents=True, exist_ok=True)
    got = fetch_pinned(spec["url"], DATA_JSON, spec["sha256"], int(spec["bytes"]))
    got["id"] = spec["id"]
    got["filename"] = spec["filename"]
    (DATA_JSON.parent / "download-receipt.json").write_text(
        json.dumps(receipt_document([got]), indent=2) + "\n", encoding="utf-8")
    data = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise SystemExit("locomo10.json did not parse as a non-empty list")
    return data


def pct(n: float, d: int):
    return round(100.0 * n / d, 2) if d > 0 else None


def score_question(gold: list[int], retrieved: list[int], k: int = 5) -> dict[str, Any]:
    """Retrieval metrics on integer ids. This does not read dataset text.

    Hit@5 is 1 when any gold id sits in the returned prefix of length k, else 0.
    Full-Evidence Recall@5 is |gold ∩ prefix| / |gold| (the mean fraction of evidence
    found, not an all-or-nothing rate).
    MRR@5 is 1/rank of the first gold id in that prefix, or 0 when none is there.
    Empty gold is unscored. The adversarial empty-return rate is a separate count
    in summarise(), over category 5 only.
    """
    top = retrieved[:k]
    if not gold:
        return {"scored": False}
    g = set(gold)
    n_hit = sum(1 for mid in top if mid in g)
    mrr = next((1.0 / r for r, mid in enumerate(top, 1) if mid in g), 0.0)
    return {"scored": True, "hit": 1 if n_hit else 0, "recall": n_hit / len(g), "mrr": mrr}


def rows_in(rows: list[dict[str, Any]], categories: set[int]) -> list[dict[str, Any]]:
    return [r for r in rows if r.get("category") in categories]


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    sc = [r for r in rows if r.get("scored")]
    lats = sorted(r["latency_ms"] for r in rows)
    adv = [r for r in rows if r["category"] == 5]
    return {
        "n_questions": len(rows), "n_scored": len(sc),
        "hit_at_5": pct(sum(r["hit"] for r in sc), len(sc)),
        "full_evidence_recall_at_5": round(100 * sum(r["recall"] for r in sc) / len(sc), 2) if sc else None,
        "mrr_at_5": round(sum(r["mrr"] for r in sc) / len(sc), 4) if sc else None,
        "adversarial_empty_rate": pct(sum(1 for r in adv if r["n_retrieved"] == 0), len(adv)),
        "median_latency_ms": round(statistics.median(lats), 2) if lats else None,
        "p95_latency_ms": round(lats[min(len(lats) - 1, int(round(0.95 * (len(lats) - 1))))], 2) if lats else None,
    }


def headline_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Hit@5 and the other retrieval metrics on categories 1-4. Category 5 is not included."""
    return summarise(rows_in(rows, HEADLINE_CATEGORIES))


def adversarial_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return summarise(rows_in(rows, {5}))


def unscored_by_category(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Counts of unscored questions by category id. No question text."""
    counts: dict[str, int] = {}
    for row in rows:
        if row.get("scored"):
            continue
        key = str(int(row.get("category") or 0))
        counts[key] = counts.get(key, 0) + 1
    return counts


def heuristic_topics_fn():
    from nix_brain.memory import heuristic_topics
    return heuristic_topics


def run_conversation(memmod, item, cfg, shared_embedder) -> dict[str, Any]:
    from nix_brain.memory import NixMemory
    from nix_brain.palace import palace_pair_synapses

    tmp = Path(tempfile.mkdtemp(prefix="nix_locomo_"))
    previous_now = memmod.now_dt
    try:
        mem = NixMemory(tmp, cfg)
        mem.embedder = shared_embedder
        dia_to_mid: dict[str, int] = {}
        first = last = None
        n_turns = 0
        n_duplicate_dia = 0
        for _n, date_raw, turns in iter_sessions(item["conversation"]):
            dt = parse_session_dt(date_raw)
            first = dt if first is None else min(first, dt)
            last = dt if last is None else max(last, dt)
            for turn in turns:
                n_turns += 1
                text = f"{date_raw}. {(turn.get('speaker') or 'Unknown').strip()}: {(turn.get('text') or '').strip()}"
                cap = (turn.get("blip_caption") or "").strip()
                if cap:
                    text += f" [Image: {cap}]"
                mid = mem.add_memory(text, source="import", topics=heuristic_topics_fn()(text),
                                     created_at=dt.isoformat(timespec="seconds"), enriched=True)
                dia = turn.get("dia_id") or ""
                canon = canon_dia(dia)
                if canon and canon in dia_to_mid:
                    n_duplicate_dia += 1
                    print(f"warning: duplicate dialogue id {canon}", flush=True)
                dia_to_mid[dia] = mid
                dia_to_mid.setdefault(canon, mid)
        if last is not None:
            clock = last + timedelta(hours=1)
            memmod.now_dt = lambda at=clock: at  # evaluation clock, one hour after the last session
        with mem.lock:
            emoji_map = {int(r["id"]): r["emoji"] for r in
                         mem.db.execute("SELECT id, emoji FROM memories WHERE IFNULL(emoji,'')!=''").fetchall()}

        def set_palace(on: bool) -> None:
            with mem.lock:
                if on:
                    for mid, code in emoji_map.items():
                        mem.db.execute("UPDATE memories SET emoji=? WHERE id=?", (code, mid))
                else:
                    mem.db.execute("UPDATE memories SET emoji=''")
                mem.db.commit()
            mem._changed()
            mem._load_cache()
            mem.brain.g = None
            mem.brain.build()

        def evaluate(mode: str) -> list[dict[str, Any]]:
            rows = []
            for q in item["qa"]:
                gold = []
                for d in parse_evidence(q.get("evidence")):
                    mid = dia_to_mid.get(d)
                    if mid is not None and mid not in gold:
                        gold.append(mid)
                t0 = time.perf_counter()
                out = mem.recall(q.get("question") or "", test=False, touch=bool(cfg.get("touch", False)),
                                 mode=recall_mode_for(mode))
                ms = (time.perf_counter() - t0) * 1000
                if out.get("error"):
                    raise RuntimeError(out["error"])
                ids = [int(x["id"]) for x in (out.get("items") or [])]
                rows.append({"category": int(q.get("category") or 0), "n_retrieved": len(ids),
                             "latency_ms": ms, **score_question(gold, ids)})
            return rows

        set_palace(False)
        res = {"vector": evaluate("vector"), "graph": evaluate("graph")}
        set_palace(True)
        res["graph_palace"] = evaluate("graph_palace")
        return {"sample_id": item.get("sample_id"), "n_turns": n_turns, "rows": res,
                "n_duplicate_dia": n_duplicate_dia,
                "n_unscored": unscored_by_category(res["vector"]),
                "palace_synapses": len(palace_pair_synapses(list(mem._rows)))}
    finally:
        memmod.now_dt = previous_now
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N conversations")
    ap.add_argument("--embedder", default="bge", choices=["bge", "hash"])
    ap.add_argument("--synthetic", action="store_true",
                    help="score the built-in synthetic fixture; no LoCoMo download and no model API")
    ap.add_argument("--sweep", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    refuse_sweep(args.sweep)
    if args.synthetic:
        from benchmarks.locomo.answers import render_report, score_fixture
        report = stamp_disclosure(score_fixture())
        RESULTS.mkdir(parents=True, exist_ok=True)
        out = RESULTS / "synthetic_answers.json"
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(render_report(report))
        print("written:", out)
        return

    import nix_brain.memory as memmod
    from nix_brain.embedder import make_embedder
    from benchmarks.locomo.provenance import assemble_provenance
    from benchmarks.locomo.protocol import cfg_from_protocol, load_protocol, protocol_sha256

    protocol = load_protocol()
    cfg = cfg_from_protocol(protocol, embedder=args.embedder)
    shared = make_embedder(ROOT, cfg)
    data = load_locomo()
    if args.limit:
        data = data[: args.limit]
    all_rows: dict[str, list] = {m: [] for m in MODES}
    per_conv = []
    failures = []
    n_turns = 0
    for item in data:
        t0 = time.perf_counter()
        try:
            r = run_conversation(memmod, item, cfg, shared)
        except Exception as exc:
            failures.append({"sample_id": item.get("sample_id"), "error": str(exc)})
            print(f"  FAILED {item.get('sample_id')}: {exc}", flush=True)
            continue
        n_turns += r["n_turns"]
        for m in MODES:
            all_rows[m].extend(r["rows"][m])
        per_conv.append({"sample_id": r["sample_id"], "n_turns": r["n_turns"], "seconds": round(time.perf_counter() - t0, 1)})
        print(f"  {r['sample_id']}: {r['n_turns']} turns in {per_conv[-1]['seconds']}s", flush=True)

    provenance = assemble_provenance(ROOT)
    source_rows = next((all_rows[m] for m in MODES if all_rows[m]), [])
    provenance["n_unscored"] = unscored_by_category(source_rows)
    report = {"at": datetime.now(UTC).isoformat(timespec="seconds"), "embedder": args.embedder,
              "conversations": len(data), "turns": n_turns,
              "provenance": provenance,
              "failures": failures,
              "headline": {m: headline_summary(all_rows[m]) for m in MODES},
              "adversarial": {m: adversarial_summary(all_rows[m]) for m in MODES},
              "including_adversarial": {m: summarise(all_rows[m]) for m in MODES},
              "by_category": {CAT_NAME[c]: {m: summarise([r for r in all_rows[m] if r["category"] == c]) for m in MODES}
                              for c in CAT_NAME}}
    stamp_disclosure(report)
    print("config", report["config_sha256"])
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"locomo_{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}_{args.embedder}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nLoCoMo retrieval headline (categories 1-4; category 5 is separate), "
          f"{len(data)} conversations, {n_turns} turns, embedder={args.embedder}")
    print(f"{'mode':<14}{'Hit@5':>8}{'FullEv@5':>10}{'MRR@5':>8}{'p50 ms':>8}{'p95 ms':>8}")
    for m in MODES:
        s = report["headline"][m]
        print(f"{m:<14}{s['hit_at_5']:>8}{s['full_evidence_recall_at_5']:>10}{s['mrr_at_5']:>8}"
              f"{s['median_latency_ms']:>8}{s['p95_latency_ms']:>8}")
    print("category 5 adversarial (not in the headline Hit@5)")
    print(f"{'mode':<14}{'Hit@5':>8}{'FullEv@5':>10}{'MRR@5':>8}{'Empty%':>10}")
    for m in MODES:
        s = report["adversarial"][m]
        print(f"{m:<14}{s['hit_at_5']:>8}{s['full_evidence_recall_at_5']:>10}{s['mrr_at_5']:>8}"
              f"{s['adversarial_empty_rate']:>10}")
    print("\nwritten:", out)
    abort_if_failed(bool(failures))


if __name__ == "__main__":
    main()
