"""
evaluation/cost_analysis.py
Requirement 15/30: Industrial Cost Perspective.

Hypothetical costs (NOT real industry data -- stated explicitly per spec):
  False Accept Cost = PKR 5,000  (defective product reaches customer)
  False Reject Cost = PKR 200    (good product wasted / re-inspected)

Reuses the false-accept/false-reject counts already measured per-threshold
in experiments/exp04_threshold/results.json.
"""
import os
import json

DOCS = os.path.join(os.path.dirname(__file__), "..", "docs")
EXP04 = os.path.join(os.path.dirname(__file__), "..", "experiments", "exp04_threshold", "results.json")

FALSE_ACCEPT_COST = 5000
FALSE_REJECT_COST = 200


def main():
    thresholds = json.load(open(EXP04))
    results = {}
    for t, v in thresholds.items():
        if t == "best_f1_threshold":
            continue
        cost = v["false_accepts"] * FALSE_ACCEPT_COST + v["false_rejects"] * FALSE_REJECT_COST
        results[t] = {
            "false_accepts": v["false_accepts"],
            "false_rejects": v["false_rejects"],
            "f1": v["f1"],
            "total_hypothetical_cost_pkr": cost,
        }
        print(f"t={t}: FA={v['false_accepts']} FR={v['false_rejects']} F1={v['f1']:.3f} -> cost=PKR {cost:,}")

    best_cost_t = min(results, key=lambda k: results[k]["total_hypothetical_cost_pkr"])
    best_f1_t = max(results, key=lambda k: results[k]["f1"])

    conclusion = (
        f"Lowest-cost threshold: {best_cost_t} (PKR {results[best_cost_t]['total_hypothetical_cost_pkr']:,}). "
        f"Highest-F1 threshold: {best_f1_t} (F1={results[best_f1_t]['f1']:.3f}). "
    )
    if best_cost_t == best_f1_t:
        conclusion += (
            "In this run they coincide, because False Accept Cost (5000) is 25x False Reject Cost (200) "
            "and the model already reaches zero false accepts at a moderate threshold with zero false "
            "rejects too -- so there is no tradeoff to make at this operating point. In a noisier real "
            "deployment with a nonzero false-accept floor, the asymmetric cost would pull the chosen "
            "threshold LOWER than the F1-optimal point (favoring fewer false accepts over fewer false "
            "rejects), since one missed defect costs 25x a wasted good part."
        )
    else:
        conclusion += "These differ: the highest-F1 point is not the lowest-cost point once the asymmetric business cost is applied."

    results["conclusion"] = conclusion
    os.makedirs(DOCS, exist_ok=True)
    with open(os.path.join(DOCS, "cost_analysis.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\n" + conclusion)


if __name__ == "__main__":
    main()
