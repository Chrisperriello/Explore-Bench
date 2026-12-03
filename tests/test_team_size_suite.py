"""Check the Ada job graph and the task pairing before submitting on Slurm."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


def load_suite():
    path = Path(__file__).resolve().parents[1] / "hpc/jobs/team_size/suite.py"
    spec = importlib.util.spec_from_file_location("team_size_suite", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("profile", ["pilot", "full"])
def test_submit_queues_preparation_and_condition_scores(tmp_path, monkeypatch, profile):
    suite = load_suite()
    monkeypatch.setattr(suite, "ROOT", tmp_path / "repo")
    monkeypatch.setattr(suite, "git", lambda *args: "" if args[0] == "status" else "example-revision")
    submissions = {}

    def sbatch(command, **kwargs):
        assert command[0] == "sbatch"
        name = next(arg.split("=", 1)[1] for arg in command if arg.startswith("--job-name="))
        job = str(100 + len(submissions))
        submissions[name] = (job, command)
        return job + ";ada\n"

    monkeypatch.setattr(suite.subprocess, "check_output", sbatch)
    suite.submit(SimpleNamespace(tag="check", profile=profile, archive=None, map_seed=10, mmpf_concurrency=8))
    assert len(submissions) == 27
    assert "--dependency=afterok:100" in submissions["level0-mappo-train"][1]
    assert "--dependency=aftercorr:101" in submissions["level0-mappo-validate"][1]
    seed_count = len(suite.SEEDS[profile])
    test_maps = suite.SPLITS[profile][2]
    for index, (sensor, count) in enumerate(suite.CONDITIONS):
        label = "{}-{}r".format(sensor, count)
        assert "--array=0-{}%8".format(test_maps * 10 - 1) in submissions["level0-mmpf-" + label][1]
        select = submissions["level0-dqn-select"][0]
        matching_seeds = ["{}_{}".format(select, index * seed_count + seed) for seed in range(seed_count)]
        assert "--dependency=afterok:" + ":".join(matching_seeds) in submissions["level0-dqn-test-" + label][1]
        dependencies = [submissions["level0-" + stage + "-" + label][0]
                        for stage in ("cost", "mmpf", "mappo-test", "dqn-test")]
        assert "--dependency=afterok:" + ":".join(dependencies) in submissions["level0-score-" + label][1]
    receipt = tmp_path / "slurm/data/level0/team_size_check/jobs.tsv"
    assert len(receipt.read_text().splitlines()) == 28


def test_prepare_inputs_pairs_maps_and_starts(tmp_path):
    suite = load_suite()
    maps = sorted((suite.ROOT / "maps/dqn_rooms_train_v1").glob("*.pgm"))[:5]
    splits = {"train": [str(path) for path in maps[:3]],
              "validation": [str(maps[3])], "test": [str(maps[4])]}
    plan = {"tag": "check", "profile": "pilot"}
    suite.prepare_inputs(tmp_path, plan, splits)
    for condition, (sensor, count) in enumerate(suite.CONDITIONS):
        resolved = []
        for method in suite.METHODS:
            directory, inputs = suite.paths_for(tmp_path, plan, method, condition)
            record = suite.read_json(inputs / "tasks.json")
            spec = record["configuration"]
            assert spec["num_agents"] == count
            assert spec["sensor_type"] == ("four_beam" if sensor == "four_beam" else "omnidirectional")
            assert spec["maps"] == splits
            assert len(list(suite.evaluation_shards(plan, method, directory, inputs))) == 1
            resolved.append(record)
        assert resolved[0]["configuration_sha256"] != resolved[1]["configuration_sha256"]
        assert resolved[0]["tasks"] == resolved[1]["tasks"]
        directory, inputs = suite.paths_for(tmp_path, plan, "mappo", condition)
        assert len(list(suite.evaluation_shards(plan, "cost", directory, inputs))) == 1
        assert len(list(suite.evaluation_shards(plan, "mmpf", directory, inputs))) == 10
        with pytest.raises(FileNotFoundError, match="missing cost evaluation shard"):
            list(suite.inputs_for_score(tmp_path, plan, condition))
