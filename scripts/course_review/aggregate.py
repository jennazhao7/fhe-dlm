"""Derive paper statistics directly from the measured records."""
import argparse
import json
from pathlib import Path

import numpy as np


def interval(values):
    values = np.asarray(values)
    rng = np.random.default_rng(291126)
    samples = rng.integers(len(values), size=(4000, len(values)))
    means = values[samples].mean(axis=1)
    return {"point": float(values.mean()), "ci95": np.quantile(means, [.025, .975]).tolist()}


def hardware_summary(benchmark):
    records = benchmark["records"]
    arms = ("exact", "cached", "quadratic")
    expected = {(seed, arm) for seed in (901, 902, 903) for arm in arms}
    assert len(records) == len(expected)
    assert {(row["seed"], row["arm"]) for row in records} == expected
    assert benchmark["fold_bias"] and benchmark["public_has_secret_key"] is False
    hardware = {}
    for arm in arms:
        rows = [row for row in records if row["arm"] == arm]
        values = {name: [row[name] for row in rows] for name in
                  ("total_s", "client_s", "ckks_relative_error", "total_relative_error", "plain_relative_error")}
        for name in ("server_s", "up", "down", "ipc_s"):
            values[name] = [sum(stage[name] for stage in row["stages"]) for row in rows]
        values["mib"] = [(up + down) / 2**20 for up, down in zip(values["up"], values["down"])]
        hardware[arm] = {key: {"median": float(np.median(series)), "min": min(series), "max": max(series)}
                         for key, series in values.items()}
        visits = [len(row["stages"]) for row in rows]
        assert len(set(visits)) == 1
        hardware[arm]["visits"] = visits[0]
    return hardware


def aggregate(directory):
    def read(filename):
        return json.loads((directory / filename).read_text())

    benchmark = read("elf_ckks_ipc.json")
    quality = read("elf_quality.json")
    second = read("elf_quality_qwen.json")
    initial = read("elf_trajectories.json")
    extra = read("elf_trajectories_extra.json")
    assert abs(initial["c"] - extra["c"]) < 1e-7
    assert abs(initial["c"] - benchmark["c"]) < 1e-7
    arms = ("exact", "first", "every")
    expected = {(seed, count, arm) for seed in range(811, 875) for count in (8, 32) for arm in arms}
    for rows in (initial["rows"] + extra["rows"], quality["sequences"], second["sequences"]):
        assert len(rows) == len(expected)
        assert {(row["seed"], row["K"], row["condition"]) for row in rows} == expected

    trajectories = []
    effects = []
    for count in (8, 32):
        for arm in ("first", "every"):
            curves = np.asarray([row["state_relative_rms"] for row in extra["rows"]
                                 if row["K"] == count and row["condition"] == arm])
            assert curves.shape == (48, count)
            trajectories.append({"K": count, "arm": arm, "trace": [interval(column) for column in curves.T]})

        paired = {arm: sorted((row for row in quality["sequences"] if row["K"] == count and row["condition"] == arm),
                              key=lambda row: row["seed"]) for arm in arms}
        for metric in ("relative_final_rms", "agreement", "entropy", "rep4"):
            values = {arm: np.array([row[metric] for row in rows]) for arm, rows in paired.items()}
            effects.append({"K": count, "metric": metric,
                            "every_minus_first": interval(values["every"] - values["first"]),
                            "every_minus_exact": interval(values["every"] - values["exact"])})
    return {"key_bytes": benchmark["public_context_bytes"], "calibration": benchmark["c"],
            "hardware": hardware_summary(benchmark), "quality": quality["summary"],
            "trajectory": trajectories, "effects": effects}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    (directory / "findings.json").write_text(json.dumps(aggregate(directory), indent=2) + "\n")
