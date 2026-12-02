"""Summarize saved RepairJudge verification results without rerunning checks."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "outputs/repair/verification.json"

# Include audit checks even when the audit never ran for any input record.
AUDIT_CHECKS = {
    "llm_good_answer",
    "llm_bad_answer",
    "llm_good_stance",
    "llm_bad_stance",
    "llm_good_reasoning_valid",
    "llm_bad_single_flaw",
}


def summarize(records):
    groups = defaultdict(list)
    check_names = set(AUDIT_CHECKS)
    for record in records:
        groups[record["pair_type"]].append(record)
        check_names.update(record["checks"])

    for pair_type, pairs in sorted(groups.items()):
        passed = sum(pair["passed"] for pair in pairs)
        print(f"{pair_type}: {passed}/{len(pairs)} passed, {len(pairs) - passed} rejected")
        print(f"{'Check':36} {'Passed':>7} {'Failed':>7} {'Not run':>8}")
        for name in sorted(check_names):
            outcomes = [pair["checks"].get(name) for pair in pairs]
            print(
                f"{name:36} {outcomes.count(True):7} "
                f"{outcomes.count(False):7} {outcomes.count(None):8}"
            )
        print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=DEFAULT_INPUT)
    args = parser.parse_args()
    try:
        with args.input.open(encoding="utf-8") as file:
            records = json.load(file)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    summarize(records)


if __name__ == "__main__":
    main()
