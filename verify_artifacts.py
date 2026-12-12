"""Check measured budgets, saved predictions and presence of research artifacts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.ensemble import Ensemble
from src.environment import Budget, evaluate
from src.utils import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=".")
    args = parser.parse_args()
    output_root = Path(args.output)
    summary = json.loads((output_root / "results" / "experiment_summary.json").read_text(encoding="utf-8"))
    checks = []
    for record in summary["runs"]:
        config = record["config"]
        budget = record["budget"]["training"]
        expected_networks = config["population_size"] + config["generations"] * config["offspring_per_generation"]
        assert budget["unique_network_evaluations"] == expected_networks
        assert budget["episodes"] == expected_networks * config["training_episodes_per_network"]
        assert budget["steps"] == budget["step_calls"]
        assert budget["episodes"] == budget["reset_calls"]
        assert record["budget"]["validation"]["episodes"] == (config["population_size"] + 3) * config["validation_episodes"]
        assert record["budget"]["test"]["episodes"] == 3 * config["test_episodes"]
        audit = json.loads((Path(record["metrics_path"]) / "selection_audit.json").read_text(encoding="utf-8"))
        assert len(audit) == config["population_size"] + config["generations"] * (config["population_size"] + config["offspring_per_generation"])
        # A fresh process reloads the actual archive and replays held-out episodes.
        replay_budget = Budget()
        loaded = Ensemble.load(record["selected_model"])
        replay_rewards, _ = evaluate(loaded, record["test_seeds"][:3], config, replay_budget)
        expected_rewards = record["test"][record["selected_method"]]["rewards"][:3]
        np.testing.assert_array_equal(replay_rewards, expected_rewards)
        assert (output_root / "results" / "figures" / f"learning_{record['run_id']}.png").exists()
        checks.append({"run_id": record["run_id"], "budget_verified": True,
                       "reload_replays_first_three_test_episodes": True, "replay_budget": replay_budget.as_dict()})
    failures = json.loads((output_root / "results" / "failure_cases.json").read_text(encoding="utf-8"))
    detailed_failures = [failure for failure in failures if "reproduces_saved_episode" in failure]
    assert len(detailed_failures) >= 2
    assert all(failure["reproduces_saved_episode"] for failure in detailed_failures)
    code_hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in [Path("main.py"), Path("config.json"), *Path("src").glob("*.py")]}
    stage_totals = {}
    for stage in ["training", "validation", "test", "robustness"]:
        stage_totals[stage] = {quantity: sum(record["budget"][stage][quantity] for record in summary["runs"])
                               for quantity in ["episodes", "steps", "reset_calls", "step_calls"]}
    demonstrations = []
    for metadata_path in (output_root / "results" / "demonstrations").glob("*.json"):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        with np.load(metadata_path.with_suffix(".npz"), allow_pickle=False) as trajectory:
            measured_steps = len(trajectory["actions"])
            assert measured_steps == len(trajectory["rewards"])
            assert float(trajectory["rewards"].sum()) == metadata["reward"]
        demonstrations.append({"path": str(metadata_path), "episodes": 1, "steps": measured_steps})
    write_json(output_root / "results" / "verification.json",
               {"checks": checks, "code_sha256": code_hashes,
                "detailed_reproduced_failures": len(detailed_failures),
                "experiment_stage_totals": stage_totals, "saved_demonstration_episodes": demonstrations,
                "note": "Replay and diagnostic episodes are additional verification, outside training/test budgets."})
    print(f"Verified {len(checks)} runs and {len(detailed_failures)} reproduced failure cases.")


if __name__ == "__main__":
    main()
