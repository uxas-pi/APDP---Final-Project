#!/usr/bin/env python3
"""
Estimate LLM calls, tokens and GPU-hours BEFORE running. Per person.

    python scripts/estimate_budget.py --topologies chain,independent
    python scripts/estimate_budget.py --topologies star --papers 10
"""

import argparse

AGENT_COUNTS = [4, 16, 64, 128]
PROMPT_TOKENS = 2000
COMPLETION_TOKENS = 500
THROUGHPUT = 8          # calls/sec, vLLM batched, one 7-8B model, one GPU


def edges(topology: str, n: int, density: float = 0.03) -> int:
    if n <= 1 or topology == "independent":
        return 0
    if topology in ("chain", "star", "tree"):
        return n - 1            # all three are spanning structures
    if topology == "random":
        return max(n - 1, int(density * n * (n - 1) / 2))
    raise ValueError(topology)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topologies", default="chain",
                    help="comma separated; what YOU are running")
    ap.add_argument("--papers", type=int, default=97)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--shared-n1", action="store_true",
                    help="Uzayr only: include the shared n=1 row")
    a = ap.parse_args()

    print(f"papers={a.papers}  repeats={a.repeats}  rounds/edge={a.rounds}\n")
    print(f"{'topology':<14}{'n':>6}{'edges':>8}{'calls/paper':>13}"
          f"{'total':>12}{'hours':>8}")
    print("-" * 61)

    total = 0
    if a.shared_n1:
        c = a.papers * a.repeats
        total += c
        print(f"{'n=1 (shared)':<14}{1:>6}{0:>8}{1:>13}{c:>12}"
              f"{c/THROUGHPUT/3600:>8.2f}")

    for topo in a.topologies.split(","):
        for n in AGENT_COUNTS:
            e = edges(topo, n)
            per = n + e * 2 * a.rounds
            t = per * a.papers * a.repeats
            total += t
            print(f"{topo:<14}{n:>6}{e:>8}{per:>13}{t:>12}"
                  f"{t/THROUGHPUT/3600:>8.2f}")

    hrs = total / THROUGHPUT / 3600
    print("-" * 61)
    print(f"{'TOTAL':<14}{'':>6}{'':>8}{'':>13}{total:>12}{hrs:>8.2f}")
    print(f"\n  prompt tokens:     {total*PROMPT_TOKENS:>15,}")
    print(f"  completion tokens: {total*COMPLETION_TOKENS:>15,}")
    print(f"  GPU-hours @ {THROUGHPUT}/s:  {hrs:>12.1f}")
    print("\n  Replace PROMPT_TOKENS and THROUGHPUT with measured values after")
    print("  the anchor agent runs. Caching will cut the real figure further.")


if __name__ == "__main__":
    main()
