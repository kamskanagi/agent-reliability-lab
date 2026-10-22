"""
run.py - prompt regression tester. Runs a baseline and a candidate prompt
on the same eval set and shows which cases the change fixed and which it
broke. Exits 1 when the candidate breaks more cases than you allow, so it
can block a merge in CI.

Companion code for the prompt regression experiment (KaraMind Labs).

Usage:
    # Dry run: no API keys, no spend. Checks the pipeline end to end.
    python run.py --mock --model ollama_chat/qwen2.5:7b

    # Real run, local model via Ollama
    python run.py --workers 1 --model ollama_chat/qwen2.5:14b

    # Compare any two prompt files; allow up to 1 broken case
    python run.py --model openai/gpt-4o-mini --baseline prompts/v1.txt \
        --candidate prompts/v2.txt --max-regressions 1

Any model string LiteLLM understands works: https://docs.litellm.ai/docs/providers
"""
import argparse
import json
import math
import random
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import litellm

litellm.suppress_debug_info = True
litellm.drop_params = True  # e.g. reasoning models reject temperature=0; drop it instead of failing

FIELDS = ["vendor", "invoice_date", "total", "currency"]
LEGAL_SUFFIXES = {"ltd", "inc", "llc", "gmbh", "ag", "ab", "sl", "co", "corp"}


# ---------------------------------------------------------------- loading
def load_cases(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_prompt(path):
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


# ---------------------------------------------------------------- calling
def fake_answer(model, prompt, case):
    """Deterministic stand-in for a model, used only with --mock.
    The answer depends on the prompt too, so the two prompts disagree on
    some cases and the flip report has something to show. Numbers are invented."""
    rng = random.Random(f"{model}:{prompt}:{case['id']}")
    hard = {"date_format", "number_format", "multi_amount", "adversarial"} & set(case["tags"])
    has_rules = "Rules:" in prompt
    p_right = (0.85 if has_rules else 0.6) if hard else (0.9 if has_rules else 0.95)
    answer = dict(case["expected"])
    if rng.random() > p_right:  # a plausible wrong value, not garbage
        field = rng.choice(FIELDS)
        answer[field] = {"vendor": "Unknown Vendor", "invoice_date": "2026-01-01",
                         "total": 0, "currency": "USD"}[field]
        if answer[field] == case["expected"][field]:
            answer[field] = None
    return json.dumps(answer, ensure_ascii=False)


def call_model(model, prompt, case, mock=False, max_tokens=1000):
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": case["input"]},
    ]
    kwargs = {"mock_response": fake_answer(model, prompt, case)} if mock else {}
    start = time.perf_counter()
    try:
        resp = litellm.completion(model=model, messages=messages,
                                  temperature=0, max_tokens=max_tokens,
                                  num_retries=3, **kwargs)
        raw = resp.choices[0].message.content or ""
        if model.startswith(("ollama/", "ollama_chat/")):
            cost = 0.0  # local model: no API bill
        else:
            try:
                # Unknown models come back as 0.0 rather than an error; treat that as unknown.
                cost = litellm.completion_cost(completion_response=resp, model=model) or None
            except Exception:
                cost = None
        error = None
    except Exception as e:
        raw, cost, error = "", None, f"{type(e).__name__}: {e}"
    return {"raw": raw, "latency_s": time.perf_counter() - start,
            "cost_usd": cost, "error": error}


# ---------------------------------------------------------------- grading
def parse_output(raw):
    """Strict: the whole reply must be one JSON object with exactly the four
    keys. No rescuing it from prose or code fences - if production code
    can't parse it, it failed."""
    try:
        obj = json.loads(raw.strip())
    except (json.JSONDecodeError, AttributeError):
        return None
    if not isinstance(obj, dict) or set(obj) != set(FIELDS):
        return None
    return obj


def lenient_fields(raw):
    """Diagnosis only, never scoring: strip a ```json fence and read the fields
    anyway, so a format failure can't hide what the model actually extracted."""
    raw = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw or "")
    return parse_output(raw)


def norm_vendor(v):
    """Case, punctuation and a trailing legal suffix (Ltd, GmbH...) don't count."""
    words = re.sub(r"[^\w\s]", " ", v.casefold().replace(".", "")).split()  # "S.L." -> "sl"
    if words and words[-1] in LEGAL_SUFFIXES:
        words = words[:-1]
    return " ".join(words)


def field_ok(field, got, exp):
    if exp is None:
        return got is None
    if field == "vendor":
        return isinstance(got, str) and norm_vendor(got) == norm_vendor(exp)
    if field == "total":
        # A number, not "1,080.00" or "$1080": downstream code does arithmetic on it.
        return (isinstance(got, (int, float)) and not isinstance(got, bool)
                and abs(got - exp) < 0.005)
    return got == exp  # invoice_date: exact ISO string; currency: exact ISO 4217 code


def grade(case, parsed):
    valid = parsed is not None
    oks = {f"{f}_ok": valid and field_ok(f, parsed[f], case["expected"][f]) for f in FIELDS}
    return {"valid": valid, **oks, "correct": all(oks.values())}


# ---------------------------------------------------------------- stats
def wilson(k, n, z=1.96):
    """95% confidence interval for a pass rate. With small n it is WIDE."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b, c):
    """Two-sided exact McNemar test. Only the cases where the prompts
    disagree carry information; under 'no real difference' each of those
    is a coin flip."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def pct(x):
    return f"{100 * x:5.1f}%"


# ---------------------------------------------------------------- reports
def summarize(rows, labels):
    print("\n== Overall ==")
    print(f"{'prompt':24} {'correct':>8} {'95% CI':>15} {'valid':>7} "
          + "".join(f"{f[:8]:>9}" for f in FIELDS)
          + f" {'p50 s':>6} {'$/1k':>8} {'errors':>7}")
    for label in labels:
        # API errors are not answers: keep them out of accuracy, format and latency.
        r = [x for x in rows if x["prompt"] == label and not x["error"]]
        errs = sum(1 for x in rows if x["prompt"] == label and x["error"])
        n = len(r)
        if n == 0:
            print(f"{label:24} no successful calls ({errs} errors)")
            continue
        k = sum(x["correct"] for x in r)
        lo, hi = wilson(k, n)
        costs = [x["cost_usd"] for x in r if x["cost_usd"] is not None]
        per_1k = f"{1000 * statistics.mean(costs):8.3f}" if costs else "     n/a"
        print(f"{label:24} {pct(k / n):>8} {pct(lo)}-{pct(hi).strip():>6} "
              f"{pct(sum(x['valid'] for x in r) / n):>7} "
              + "".join(f"{pct(sum(x[f + '_ok'] for x in r) / n):>9}" for f in FIELDS)
              + f" {statistics.median(x['latency_s'] for x in r):6.2f} {per_1k} {errs:>7}")


def slice_report(rows, labels):
    print("\n== By slice (correct / n) ==")
    tags = sorted({t for x in rows for t in x["tags"]})
    print(f"{'slice':14}" + "".join(f"{l[:24]:>26}" for l in labels))
    for t in tags:
        line = f"{t:14}"
        for label in labels:
            r = [x for x in rows if x["prompt"] == label and t in x["tags"] and not x["error"]]
            k = sum(x["correct"] for x in r)
            cell = f"{k}/{len(r)}  ({pct(k / len(r)).strip()})" if r else "n/a"
            line += f"{cell:>26}"
        print(line)


def flips(rows, base, cand):
    """Pair each case's baseline and candidate result. Returns (fixed, regressed)."""
    by = {}
    for x in rows:
        by.setdefault(x["id"], {})[x["prompt"]] = x
    # Only compare cases both prompts actually answered.
    pairs = [(d[base], d[cand]) for d in by.values() if not d[base]["error"] and not d[cand]["error"]]
    fixed = [(a, b) for a, b in pairs if not a["correct"] and b["correct"]]
    regressed = [(a, b) for a, b in pairs if a["correct"] and not b["correct"]]
    return fixed, regressed


def flip_report(fixed, regressed):
    print(f"\n== Flips ==")
    print(f"fixed     (baseline wrong -> candidate right): {len(fixed)}  {[a['id'] for a, _ in fixed]}")
    print(f"regressed (baseline right -> candidate wrong): {len(regressed)}  {[a['id'] for a, _ in regressed]}")
    for a, b in regressed:
        broke = "format" if not b["valid"] else ", ".join(f for f in FIELDS if not b[f + "_ok"])
        print(f"\n  {a['id']} {a['tags']}  broke: {broke}")
        print(f"    baseline : {a['raw'].strip()[:200]}")
        print(f"    candidate: {b['raw'].strip()[:200]}")
    p = mcnemar_exact(len(fixed), len(regressed))
    print(f"\nExact McNemar p = {p:.3f} "
          f"({'unlikely to be noise' if p < 0.05 else 'could be noise at this sample size'})")


def hidden_regressions(rows, base, cand):
    """A baseline reply that fails the format check scores every field wrong,
    so a candidate that fixes the format can break a field without it ever
    counting as a regression. Compare the extracted values with the format ignored."""
    by = {}
    for x in rows:
        by.setdefault(x["id"], {})[x["prompt"]] = x
    print("\n== Content regressions hidden behind a format change (report only) ==")
    found = 0
    for i, d in by.items():
        a, b = d[base], d[cand]
        if a["error"] or b["error"] or a["valid"] == b["valid"]:
            continue  # same format outcome: the normal flip report already covers it
        fa, fb = lenient_fields(a["raw"]), lenient_fields(b["raw"])
        if fa is None or fb is None:
            continue
        broke = [f for f in FIELDS
                 if field_ok(f, fa[f], a["expected"][f]) and not field_ok(f, fb[f], a["expected"][f])]
        if broke:
            found += 1
            print(f"  {i} {a['tags']}  broke: {', '.join(broke)}  "
                  + "  ".join(f"{f}: {fa[f]!r} -> {fb[f]!r}" for f in broke))
    if not found:
        print("  none")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--baseline", default="prompts/v1.txt")
    ap.add_argument("--candidate", default="prompts/v2.txt")
    ap.add_argument("--evalset", default="evalset.jsonl")
    ap.add_argument("--out", default="results.jsonl")
    ap.add_argument("--max-regressions", type=int, default=0,
                    help="fail (exit 1) if the candidate breaks more cases than this")
    ap.add_argument("--workers", type=int, default=8,
                    help="use 1 for local models, or queueing inflates latency")
    ap.add_argument("--max-tokens", type=int, default=1000,
                    help="leave room for reasoning models that think before answering")
    ap.add_argument("--mock", action="store_true", help="no API calls; simulated answers")
    args = ap.parse_args()

    cases = load_cases(args.evalset)
    # Both prompts run in the same invocation: a cached baseline would go stale
    # the day the provider updates the model, and the diff would blame the prompt.
    prompts = {f"baseline:{args.baseline}": load_prompt(args.baseline),
               f"candidate:{args.candidate}": load_prompt(args.candidate)}
    base, cand = list(prompts)
    jobs = [(label, c) for label in prompts for c in cases]
    print(f"{len(cases)} cases x 2 prompts on {args.model} = {len(jobs)} calls"
          + ("  [MOCK - numbers are simulated]" if args.mock else ""))

    def run(job):
        label, case = job
        out = call_model(args.model, prompts[label], case, mock=args.mock,
                         max_tokens=args.max_tokens)
        parsed = parse_output(out["raw"])
        return {"id": case["id"], "prompt": label, "model": args.model,
                "tags": case["tags"], "expected": case["expected"],
                "parsed": parsed, **out, **grade(case, parsed)}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, jobs))

    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    errors = [r for r in rows if r["error"]]
    if errors:
        print(f"\n!! {len(errors)} calls errored (excluded from scores), "
              f"e.g. {errors[0]['error'][:120]}")

    summarize(rows, [base, cand])
    slice_report(rows, [base, cand])
    fixed, regressed = flips(rows, base, cand)
    flip_report(fixed, regressed)
    hidden_regressions(rows, base, cand)
    print(f"\nFull per-case results written to {args.out}")

    # A net gain does not excuse a broken case: the gate counts regressions, not the score.
    if len(regressed) > args.max_regressions:
        print(f"\nREGRESSION GATE FAILED: {len(regressed)} regressed > "
              f"--max-regressions {args.max_regressions}")
        sys.exit(1)
    print(f"\nRegression gate passed: {len(regressed)} regressed <= {args.max_regressions}")


if __name__ == "__main__":
    main()
