"""Submit and run the HouseExpo team-size study on Ada."""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
CONDITIONS = tuple(product(("omni", "four_beam"), (3, 4)))
METHODS = ("mappo", "dqn")
SPLITS = {"pilot": (3, 1, 1), "full": (200, 20, 40)}
SEEDS = {"pilot": (1,), "full": (1, 2, 3, 4, 5)}
STARTS = 10
MAP_SET = "houseexpo_team_size_v1"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def run_id(plan, method, sensor, count):
    prefix = "{}_{}".format(method, sensor)
    if method == "mappo":
        prefix += "_3p5"
    return "{}_team{}_{}".format(prefix, count, plan["tag"])


def condition_id(sensor, count):
    return "{}_3p5_team{}".format(sensor, count)


def submit(args):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.tag):
        raise ValueError("use a new collection tag with letters, digits, underscores or hyphens")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("submit from a clean, committed checkout")
    if not 1 <= args.mmpf_concurrency <= 100:
        raise ValueError("MMPF concurrency per condition must be in 1..100")
    if args.archive and not args.archive.resolve().is_file():
        raise ValueError("HouseExpo archive does not exist")
    name = "team_size_" + args.tag
    slurm = ROOT.parent / "slurm"
    suite = slurm / "data" / "level0" / name
    logs = slurm / "logs" / "level0" / name
    suite.mkdir(parents=True, exist_ok=False)
    logs.mkdir(parents=True, exist_ok=True)
    plan = {"tag": args.tag, "profile": args.profile, "revision": git("rev-parse", "HEAD"),
            "archive": str(args.archive.resolve()) if args.archive else None,
            "map_seed": args.map_seed, "mmpf_concurrency": args.mmpf_concurrency}
    write_json(suite / "submission.json", plan)
    receipt = suite / "jobs.tsv"
    receipt.write_text("job\tjob_id\tdependency\tarray\tcpus\tmemory\ttime\n", encoding="utf-8")
    print("Submission receipt: {}".format(receipt), flush=True)

    def queue(name, stage, *items, size=None, limit=1, dependency=None,
              cpus=1, mem="8G", time="12:00:00"):
        # All index ranges are known from the profile before the maps exist.
        array = "0-{}%{}".format(size - 1, min(size, limit)) if size else None
        log_suffix = "%A_%a" if array else "%j"
        command = ["sbatch", "--parsable", "--partition=ada", "--exclude=ada[17-18]",
                   "--job-name=" + name, "--cpus-per-task=" + str(cpus), "--mem=" + mem,
                   "--time=" + time, "--output=" + str(logs / (name + "_" + log_suffix + ".out")),
                   "--error=" + str(logs / (name + "_" + log_suffix + ".err"))]
        if array:
            command.append("--array=" + array)
        if dependency:
            command.extend(("--dependency=" + dependency, "--kill-on-invalid-dep=yes"))
        command.extend((str(Path(__file__).with_name("run_stage.sbatch")), str(ROOT),
                        str(suite), stage, *items))
        job = subprocess.check_output(command, cwd=ROOT, text=True).strip().split(";", 1)[0]
        if not job.isdigit():
            raise ValueError("expected a Slurm job ID for {}: {!r}".format(name, job))
        with receipt.open("a", encoding="utf-8") as handle:
            handle.write("\t".join((name, job, dependency or "-", array or "-", str(cpus), mem, time)) + "\n")
        return job

    pilot = args.profile == "pilot"
    seed_count = len(SEEDS[args.profile])
    test_maps = SPLITS[args.profile][2]
    prepare_job = queue("level0-team-prepare", "prepare", cpus=1, mem="12G", time="04:00:00")
    ready = "afterok:" + prepare_job
    selectors = {}
    for method in METHODS:
        size = len(CONDITIONS) * seed_count
        train = queue("level0-{}-train".format(method), "train", method, size=size, limit=4,
                      dependency=ready, cpus=3 if pilot else {"mappo": 9, "dqn": 5}[method],
                      mem="16G", time="02:00:00" if pilot else {"mappo": "6-00:00:00", "dqn": "3-00:00:00"}[method])
        validation = queue("level0-{}-validate".format(method), "validate", method,
                           size=size, limit=4, dependency="aftercorr:" + train,
                           time="02:00:00" if pilot else "7-00:00:00")
        selectors[method] = queue("level0-{}-select".format(method), "select", method,
                                  size=size, dependency="aftercorr:" + validation, time="01:00:00")

    for index, (sensor, count) in enumerate(CONDITIONS):
        label = "{}-{}r".format(sensor, count)
        jobs = [queue("level0-cost-" + label, "evaluate", "cost", str(index),
                      size=test_maps, limit=2, dependency=ready),
                queue("level0-mmpf-" + label, "evaluate", "mmpf", str(index),
                      size=test_maps * STARTS, limit=args.mmpf_concurrency, dependency=ready,
                      time="02:00:00" if pilot else "1-00:00:00")]
        for method in METHODS:
            # This condition can test as soon as its own seeds have selected.
            # Other conditions can keep training or validating independently.
            selection_ids = ["{}_{}".format(selectors[method], index * seed_count + offset)
                             for offset in range(seed_count)]
            jobs.append(queue("level0-{}-test-{}".format(method, label), "evaluate", method, str(index),
                              size=test_maps * seed_count, limit=2,
                              dependency="afterok:" + ":".join(selection_ids)))
        queue("level0-score-" + label, "score", str(index), dependency="afterok:" + ":".join(jobs),
              time="04:00:00", mem="16G")
    print("Queued {} suite at {}".format(args.profile, suite), flush=True)


def config_for(plan, method, sensor, count, maps):
    base = "{}_{}_3p5{}_v1.json".format(method, sensor, "_baseline" if method == "dqn" else "")
    config = read_json(ROOT / "experiments" / base)
    profile = plan["profile"]
    config.update(name=run_id(plan, method, sensor, count), num_agents=count,
                  sensor_type="omnidirectional" if sensor == "omni" else "four_beam",
                  sensor_range=3.5, communication={"mode": "perfect"}, navigation="belief",
                  max_steps=32 if profile == "pilot" else 2000, maps=maps,
                  training_seeds=list(SEEDS[profile]))
    training = config.setdefault("training", {})
    if profile == "pilot":
        training.update(num_envs=2, rollout_length=8, total_steps=32, checkpoint_interval=16, ppo_epochs=1)
        if method == "dqn":
            config["dqn"].update(replay_capacity=64, batch_size=8, warmup_transitions=8,
                                 update_interval=4, epsilon_decay_steps=32, selection_min_steps=16)
    elif method == "mappo":
        training.update(total_steps=2048000, checkpoint_interval=409600)
    else:
        training.update(total_steps=262144, checkpoint_interval=65536)
        config["dqn"].update(selection_min_steps=65536)
    return config


def prepare(suite, plan):
    from explore_bench.config import file_hash

    sys.path.insert(0, str(ROOT / "scripts"))
    from preview_houseexpo_maps import ARCHIVE_SHA256, download_archive

    python = sys.executable
    source_root = ROOT.parent / "slurm" / "data" / "map_sources"
    if plan["archive"]:
        archive = Path(plan["archive"])
    else:
        source_root.mkdir(parents=True, exist_ok=True)
        archive = source_root / ("houseexpo_" + ARCHIVE_SHA256 + ".tar.gz")
        if not archive.exists():
            with tempfile.TemporaryDirectory(prefix=".houseexpo_", dir=source_root) as temporary:
                downloaded = download_archive(Path(temporary))
                # Concurrent preparations may download the same pinned bytes.
                downloaded.replace(archive)
    if file_hash(archive) != ARCHIVE_SHA256:
        raise ValueError("HouseExpo archive checksum mismatch: {}".format(archive))
    freezer = [python, str(ROOT / "scripts" / "freeze_map_set.py")]
    counts = SPLITS[plan["profile"]]
    maps = suite / "maps" / MAP_SET
    if not maps.exists():
        subprocess.run(freezer + ["--source", "houseexpo", "--name", "houseexpo_team_size", "--version", "1",
                                  "--archive", str(archive), "--root", str(maps.parent),
                                  "--seed", str(plan["map_seed"]), "--max-attempts", "4000", "--smoke-steps", "0",
                                  "--splits", *["{}={}".format(k, n) for k, n in
                                                zip(("train", "validation", "test"), counts)]], check=True)
    subprocess.run(freezer + ["--check", str(maps)], check=True)
    prepare_inputs(suite, plan, read_json(maps / "manifest.json")["splits"])


def prepare_inputs(suite, plan, maps):
    from explore_bench.config import configuration, task_for
    from explore_bench.controllers import ClassicalController
    from explore_bench.evaluation import baseline_view, prepare as prepare_tasks
    from explore_bench.session import Session

    if tuple(len(maps[key]) for key in ("train", "validation", "test")) != SPLITS[plan["profile"]]:
        raise ValueError("HouseExpo split sizes disagree with the array plan")
    if len({Path(path).stem for paths in maps.values() for path in paths}) != sum(map(len, maps.values())):
        raise ValueError("map file stems must be unique across splits")
    with tempfile.TemporaryDirectory(prefix=".prepare_", dir=suite) as temporary:
        prepared = Path(temporary) / "prepared"
        prepared.mkdir()
        paired = {}
        for sensor, count in CONDITIONS:
            for method in METHODS:
                directory = prepared / run_id(plan, method, sensor, count)
                directory.mkdir()
                config_path = directory / "config.json"
                write_json(config_path, config_for(plan, method, sensor, count, maps))
                spec = configuration(config_path)
                tasks_path = directory / "tasks.json"
                prepare_tasks(spec, tasks_path)
                tasks = read_json(tasks_path)["tasks"]
                if len(tasks["unseen"]) != len(maps["test"]) * STARTS:
                    raise ValueError("unexpected number of unseen task starts")
                if paired.setdefault(count, tasks) != tasks:
                    raise ValueError("task rows differ across methods or sensors for team {}".format(count))
                if method == "mappo":
                    env = Session(spec)
                    controller = ClassicalController("cost", lambda: baseline_view(env))
                    for split, paths in maps.items():
                        task = task_for(spec, paths[0], 30001, split)
                        actor, _, available = env.reset_task(task)
                        controller.reset(task)
                        if not (env.terminated or env.truncated):
                            request, _ = controller.act(actor, available_actions=available)
                            env.step_request(request)
        prepared.rename(suite / "prepared")


def paths_for(suite, plan, method, condition):
    run = run_id(plan, method, *CONDITIONS[condition])
    return suite / method / run, suite / "prepared" / run


def stage_command(stage, directory, inputs, seed):
    folder = "seed_{}".format(seed)
    if stage == "train":
        return ["train", "--config", str(inputs / "config.json"), "--seed", str(seed),
                "--output", str(directory / "train" / folder)]
    if stage == "validate":
        return ["validate", "--training-run", str(directory / "train" / folder),
                "--tasks", str(inputs / "tasks.json"), "--output", str(directory / "validation" / folder)]
    return ["select", "--validation", str(directory / "validation" / folder),
            "--output", str(directory / "selections" / (folder + ".json"))]


def evaluation_shards(plan, method, directory, inputs):
    tasks = read_json(inputs / "tasks.json")["tasks"]["unseen"]
    maps = list(dict.fromkeys(Path(task["map_path"]).stem for task in tasks))
    if method == "mmpf":
        for task in tasks:
            stem = Path(task["map_path"]).stem
            seed = task["seed"]
            yield directory / "baselines" / method / "unseen__{}__seed_{}".format(stem, seed), stem, seed, None
    elif method == "cost":
        for stem in maps:
            yield directory / "baselines" / method / ("unseen__" + stem), stem, None, None
    else:
        for seed, stem in product(SEEDS[plan["profile"]], maps):
            yield directory / "evaluation" / "seed_{}".format(seed) / ("unseen__" + stem), stem, None, seed


def inputs_for_score(suite, plan, condition):
    for method in ("cost", "mmpf", *METHODS):
        directory, inputs = paths_for(suite, plan, method if method in METHODS else "mappo", condition)
        for path, _, _, _ in evaluation_shards(plan, method, directory, inputs):
            if not (path / "manifest.json").is_file():
                raise FileNotFoundError("missing {} evaluation shard: {}".format(method, path))
            yield path


def run(args):
    suite = args.suite
    plan = read_json(suite / "submission.json")
    if git("rev-parse", "HEAD") != plan["revision"] or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("checkout changed after submission; workers need the original clean revision")
    if args.stage == "prepare":
        prepare(suite, plan)
        return
    if args.stage == "score":
        from explore_bench.scoring import score

        condition = int(args.items[0])
        score(list(inputs_for_score(suite, plan, condition)), suite / "scores" / condition_id(*CONDITIONS[condition]))
        return

    index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    method = args.items[0]
    if args.stage == "evaluate":
        condition = int(args.items[1])
        directory, inputs = paths_for(suite, plan, method if method in METHODS else "mappo", condition)
        destination, stem, episode_seed, training_seed = list(evaluation_shards(plan, method, directory, inputs))[index]
        command = ["evaluate", "--controller", method, "--tasks", str(inputs / "tasks.json"),
                   "--suite", "unseen", "--maps", stem, "--output", str(destination)]
        if training_seed is None:
            command += ["--config", str(inputs / "config.json")]
        else:
            command += ["--selection", str(directory / "selections" / "seed_{}.json".format(training_seed))]
        if episode_seed is not None:
            command += ["--seeds", str(episode_seed)]
    else:
        seeds = SEEDS[plan["profile"]]
        condition, offset = divmod(index, len(seeds))
        directory, inputs = paths_for(suite, plan, method, condition)
        command = stage_command(args.stage, directory, inputs, seeds[offset])
    # Keep Python as the Slurm batch process so its USR1 signal reaches training.
    os.execv(sys.executable, [sys.executable, "-m", "explore_bench", *command])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("submit")
    launch.add_argument("tag")
    launch.add_argument("--profile", choices=SPLITS, default="pilot")
    launch.add_argument("--archive", type=Path, help="existing HouseExpo archive accessible on compute nodes")
    launch.add_argument("--map-seed", type=int, default=20261202)
    launch.add_argument("--mmpf-concurrency", type=int, default=8, help="running MMPF tasks per condition")
    worker = commands.add_parser("run")
    worker.add_argument("suite", type=Path)
    worker.add_argument("stage", choices=("prepare", "train", "validate", "select", "evaluate", "score"))
    worker.add_argument("items", nargs="*")
    args = parser.parse_args()
    if args.command == "submit":
        submit(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
