"""Прогнать golden-набор офлайн: python -m evals.run_golden [-v]

Без сети и ключей. Код возврата 1, если хотя бы один сценарий не прошёл.
"""

from __future__ import annotations

import asyncio
import sys
from collections import Counter

from evals.embedding import STUB_MAX_DISTANCE
from evals.harness import calibration_margins, run_all


async def main(verbose: bool) -> int:
    outcomes = await run_all()
    passed = sum(1 for _, _, failures in outcomes if not failures)

    print(f"Aurora golden eval: {len(outcomes)} cases (stub embeddings, no network)\n")
    for case, trace, failures in outcomes:
        mark = "PASS" if not failures else "FAIL"
        decision = trace.reply.decision
        print(f"{mark} {case['id']:<34} {decision.route.value:<10} {trace.reply.outcome.value}")
        if verbose or failures:
            print(f"     question: {trace.question!r}")
            print(f"     query:    {decision.retrieval_query!r}  [{decision.reason}]")
            ranked = ", ".join(
                f"{c['filename']}#{c['chunk_index']}={c['distance']:.3f}" for c in trace.ranked[:4]
            )
            print(f"     nearest:  {ranked or '-'}")
        for failure in failures:
            print(f"     ✗ {failure}")

    by_category: Counter[str] = Counter()
    passed_by_category: Counter[str] = Counter()
    for case, _, failures in outcomes:
        by_category[case["category"]] += 1
        passed_by_category[case["category"]] += not failures
    print("\nBy category:")
    for category, total in by_category.items():
        print(f"  {category:<18} {passed_by_category[category]}/{total}")

    needed, unwanted = calibration_margins([(case, trace) for case, trace, _ in outcomes])
    print(
        f"\nStub relevance threshold {STUB_MAX_DISTANCE}: farthest needed evidence {needed:.3f}, "
        f"nearest irrelevant chunk {unwanted:.3f}"
    )
    print(f"\n{passed}/{len(outcomes)} passed")
    return 0 if passed == len(outcomes) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main("-v" in sys.argv[1:])))
