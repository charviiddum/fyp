"""
The feedback loop (roadmap step 5; handoff §7 L8 "feedback + learning"):

  1. collect labelled resolution decisions + efficacy interventions on CALIBRATION seeds (all modes)
  2. fit priority weights (RankNet) and trust beta (logistic); calibrate efficacy
  3. evaluate BEFORE (defaults) vs AFTER (fitted) on HELD-OUT test seeds: resolution accuracy, trust Brier/ECE
  4. append a version to the procedural store, with provenance

    python -m scripts.run_calibration --cache-from data/erb
    python -m scripts.run_maintenance_eval --procedural data/procedural.json --seed-start 21   # end-to-end effect

Calibration and test seeds must not overlap (checked).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from p1_data.loaders.enterprise_rag_bench import load_documents_jsonl, load_questions_jsonl
from p1_data.procedural import ProceduralStore
from p3_optimization import calibration as cal
from p3_optimization.conflict_graph import calibrate_efficacy
from p3_optimization.priority_resolver import PriorityWeights
from p3_optimization.trust_scorer import TrustModel
from serving.bm25 import BM25
from eval.erb_setup import build
from eval.maintenance_eval import run

INGEST_TIME, CHANGE_TIME = datetime(2026, 1, 1), datetime(2026, 3, 1)


def collect(s, index, modes, seeds, cases, efficacy_obs=None):
    log = []
    for mode in modes:
        for seed in seeds:
            run(s, index, n_cases=cases, mode=mode, at=CHANGE_TIME, seed=seed, strategies=("M0", "M6"),
                ablation=False, include_v1=False, decision_log=log,
                efficacy_obs=efficacy_obs if mode in ("FACT_LEVEL", "INJECTED") else None)
    return log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-from", default="data/erb")
    ap.add_argument("--store", default="data/procedural.json")
    ap.add_argument("--modes", default="FACT_LEVEL,INJECTED,ADVERSARIAL_LOW,ADVERSARIAL")
    ap.add_argument("--calib-seeds", default="11,12,13")
    ap.add_argument("--test-seeds", default="21,22")
    ap.add_argument("--cases", type=int, default=30)
    ap.add_argument("--no-balance", action="store_true", help="fit without mode balancing (for comparison)")
    a = ap.parse_args()
    calib = [int(x) for x in a.calib_seeds.split(",")]
    test = [int(x) for x in a.test_seeds.split(",")]
    if set(calib) & set(test):
        raise SystemExit(f"calibration and test seeds overlap: {sorted(set(calib) & set(test))}")
    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    src = Path(a.cache_from)
    if not (src / "subset_docs.jsonl").exists():
        raise SystemExit(f"No cached subset in {src}/ — run `python -m scripts.run_erb_audit --n-docs 5000` first.")
    t0 = time.time()
    s = build(load_documents_jsonl(src / "subset_docs.jsonl"), load_questions_jsonl(src / "questions.jsonl"),
              ingest_time=INGEST_TIME)
    index = BM25({n.artifact_id: n.content for n in s.graph.nodes("CHUNK", retrievable_only=True)})
    print(f"[{time.time() - t0:5.1f}s] collecting on calibration seeds {calib}, modes {modes} …")
    obs = []
    train = collect(s, index, modes, calib, a.cases, efficacy_obs=obs)
    print(f"[{time.time() - t0:5.1f}s] collecting on test seeds {test} …")
    held = collect(s, index, modes, test, a.cases)
    print(f"  labelled decisions: calibration {len(train)} {dict(Counter(d['mode'] for d in train))}")
    print(f"                      test        {len(held)} {dict(Counter(d['mode'] for d in held))}")
    fitted = cal.fit(train, balance_modes=not a.no_balance)
    unbalanced = cal.fit(train, balance_modes=False) if not a.no_balance else None
    # Trust model selection WITHOUT touching the test seeds: refit on all calibration seeds but the last,
    # compare against the default on the last one, adopt the fitted beta only if its ECE does not get worse.
    # (Corpus run, step 5: the fitted beta improved Brier but worsened held-out ECE 0.103 -> 0.279.)
    val_seed = calib[-1]
    fit_part = [d for d in train if d["seed"] != val_seed]
    val_part = [d for d in train if d["seed"] == val_seed]
    trust_choice, val_report = "default", {}
    if len(calib) >= 2 and len(fit_part) >= 10 and val_part:
        cand = cal.fit(fit_part, balance_modes=not a.no_balance)["trust"]
        e_fit = cal.evaluate(val_part, weights=PriorityWeights(), trust=cand)["trust_ece"]
        e_def = cal.evaluate(val_part, weights=PriorityWeights(), trust=TrustModel())["trust_ece"]
        val_report = {"validation_seed": val_seed, "ece_fitted": e_fit, "ece_default": e_def}
        trust_choice = "fitted" if e_fit <= e_def else "default"
    chosen_trust = fitted["trust"] if trust_choice == "fitted" else TrustModel()
    before = cal.evaluate(held, weights=PriorityWeights(), trust=TrustModel())
    after = cal.evaluate(held, weights=fitted["priority_weights"], trust=fitted["trust"])
    deployed = cal.evaluate(held, weights=fitted["priority_weights"], trust=chosen_trust)
    print(f"\n  priority weights  default {cal.weights_dict(PriorityWeights())}")
    print(f"                    fitted  {cal.weights_dict(fitted['priority_weights'])}")
    t = fitted["trust"]
    print(f"  trust beta        default {TrustModel().betas} (intercept {TrustModel().intercept:+.2f})")
    print(f"                    fitted  {tuple(round(b, 3) for b in t.betas)} (intercept {t.intercept:+.2f})"
          f"{'' if fitted['trust_fitted'] else '   [not fitted: one-class labels — default kept]'}")
    unb = (cal.evaluate(held, weights=unbalanced["priority_weights"], trust=unbalanced["trust"])
           if unbalanced else None)
    if unbalanced:
        print(f"                    fitted, unbalanced {cal.weights_dict(unbalanced['priority_weights'])}")
    head = "  before    after" + ("  unbalanced" if unb else "")
    print(f"\n  held-out test ({after['n']} decisions)    {head}")
    for k in ("resolution_accuracy", "trust_brier", "trust_ece", "trust_auc"):
        print(f"    {k:28s} {before[k]:8.3f} {after[k]:8.3f}" + (f"  {unb[k]:10.3f}" if unb else ""))
    for m in after["by_mode"]:
        print(f"    resolution accuracy {m:16s} {before['by_mode'][m]['resolution_accuracy']:8.3f} "
              f"{after['by_mode'][m]['resolution_accuracy']:8.3f}"
              + (f"  {unb['by_mode'][m]['resolution_accuracy']:10.3f}" if unb else "")
              + f"   n={after['by_mode'][m]['n']}")
    print("\n  trust by mode (DEFAULT beta, held-out): does low trust single out the wrong resolutions?")
    print(f"    {'mode':16s} {'n':>4s} {'winner ok':>9s} {'mean':>6s} {'q25':>6s} {'q50':>6s} {'q75':>6s} {'<0.4':>6s}")
    for m, b in before["by_mode"].items():
        q = b["trust_quartiles"]
        print(f"    {m:16s} {b['n']:4d} {b['winner_correct_rate']:9.2f} {b['trust_mean']:6.2f} {q[0]:6.2f} {q[1]:6.2f}"
              f" {q[2]:6.2f} {b['share_below_0.4']:6.0%}")
    print(f"    trust distinct values (before / after): {before['trust_distinct_values']} / "
          f"{after['trust_distinct_values']}")
    print("    reliability diagram (after): " + "  ".join(
        f"[{b['lo']:.1f}-{b['hi']:.1f}] conf {b['confidence']:.2f} acc {b['accuracy']:.2f} n={b['n']}"
        for b in after["reliability_diagram"]))
    if val_report:
        print(f"\n  trust selection on validation seed {val_report['validation_seed']} (test seeds untouched): "
              f"ECE fitted {val_report['ece_fitted']:.3f} vs default {val_report['ece_default']:.3f} "
              f"-> deploying the {trust_choice.upper()} trust beta")
    if after["trust_auc"] == after["trust_auc"] and after["trust_auc"] < 0.6:
        print(f"  NOTE: trust AUC {after['trust_auc']:.2f} — the trust components barely separate correct from "
              f"incorrect resolutions; calibration cannot add information that is not in the inputs.")
    eff = calibrate_efficacy(obs) if obs else {}
    store = ProceduralStore(a.store)
    v = store.add(priority_weights=cal.weights_dict(fitted["priority_weights"]),
                  trust={"betas": list(chosen_trust.betas), "beta0": chosen_trust.beta0, "selected": trust_choice,
                         "fitted_betas": list(t.betas), "fitted_beta0": t.beta0, "selection": val_report},
                  efficacy={f"{k[0]}|{k[1]}": val for k, val in eff.items()} or None,
                  provenance={"calibration_seeds": calib, "test_seeds": test, "modes": modes,
                              "n_train_decisions": len(train), "train_modes": fitted["train_modes"],
                              "n_efficacy_observations": len(obs), "corpus": str(src),
                              "held_out_before": before, "held_out_after": after,
                              "held_out_deployed": deployed})
    print(f"\nwrote procedural store {a.store} v{v['version']}  ({time.time() - t0:.1f}s)")
    print(f"end-to-end check: python -m scripts.run_maintenance_eval --procedural {a.store} "
          f"--seed-start {test[0]} --seeds {len(test)}")


if __name__ == "__main__":
    main()
