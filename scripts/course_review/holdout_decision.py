"""Apply the fixed late-round acceptance rule to both judges' records."""
import argparse
import json
from pathlib import Path

from aggregate import interval


def evaluate(directory):
    scores = {}
    expected_seeds = list(range(1901, 1933))
    generation = json.loads((directory / "elf_late.json").read_text())
    calibration = json.loads((directory / "elf_trajectories.json").read_text())
    assert abs(generation["c"] - calibration["c"]) < 1e-7
    assert len(generation["rows"]) == 2 * len(expected_seeds)
    for judge in ("gpt", "qwen"):
        source = directory / f"elf_late_{judge}.json"
        scores[judge] = json.loads(source.read_text())
        for condition in ("exact", "last8"):
            seeds = sorted(row["seed"] for row in scores[judge]["sequences"]
                           if row["condition"] == condition and row["K"] == 32)
            assert seeds == expected_seeds

    def by_seed(condition):
        return {row["seed"]: row["entropy"] for row in scores["gpt"]["sequences"]
                if row["condition"] == condition}

    exact, late = by_seed("exact"), by_seed("last8")
    entropy = interval([late[seed] - exact[seed] for seed in expected_seeds])
    summary = {judge: next(row for row in dataset["summary"] if row["condition"] == "last8")
               for judge, dataset in scores.items()}
    ratios = {judge: row["ppl_ratio"] for judge, row in summary.items()}
    limits = {judge: ratio["ci95"][1] <= 1.10 for judge, ratio in ratios.items()}
    limits["entropy"] = entropy["ci95"][0] >= -.10
    return {"pairs": len(expected_seeds), "ppl_ratios": ratios, "entropy_change": entropy,
            "agreement": summary["gpt"]["agreement"], "state_error": summary["gpt"]["relative_final_rms"],
            "passed_each": limits, "passed_all": all(limits.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    (directory / "holdout_decision.json").write_text(json.dumps(evaluate(directory), indent=2) + "\n")
