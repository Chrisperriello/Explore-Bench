"""Explicit prepare/train/validate/select/evaluate/score experiment commands."""

import argparse
import json
from pathlib import Path

from .config import configuration


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sanity = commands.add_parser("sanity")
    sanity.add_argument("--output", type=Path, required=True)
    sanity.add_argument("--allow-dirty", action="store_true")
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--config", type=Path)
    prepare.add_argument("--output", type=Path, required=True)
    training = commands.add_parser("train")
    training.add_argument("--config", type=Path)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--seed", type=int, required=True)
    training.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    training.add_argument("--resume", type=Path)
    training.add_argument("--stop-after-updates", type=int)
    training.add_argument("--allow-dirty", action="store_true")
    validation = commands.add_parser("validate")
    validation.add_argument("--training-run", type=Path, required=True)
    validation.add_argument("--tasks", type=Path, required=True)
    validation.add_argument("--output", type=Path, required=True)
    selection = commands.add_parser("select")
    selection.add_argument("--validation", type=Path, required=True)
    selection.add_argument("--output", type=Path, required=True)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--config", type=Path)
    evaluation.add_argument("--selection", type=Path)
    evaluation.add_argument("--controller", choices=("mappo", "dqn", "random", "wait", "cost", "mmpf"))
    evaluation.add_argument("--tasks", type=Path, required=True)
    evaluation.add_argument("--suite", nargs="+", choices=("familiar", "unseen", "validation"), default=["familiar", "unseen"])
    # --maps shards an evaluation by map. MMPF runs about 4-27 decisions per
    # minute depending on the map, so its 100 test episodes take about six
    # days in one process; one job per map finishes in about a day. This
    # replaces the out-of-repo helper ~/slurm/tools/eval_shard.py used on
    # 2026-10-26, so sharding is now versioned and recorded in provenance.
    # Used by hpc/jobs/mappo/run_baseline_shard.sbatch.
    evaluation.add_argument("--maps", nargs="+", help="only these map names (file stems), e.g. one shard per map")
    # --seeds shards further, one job per episode. Four-beam MMPF took up to
    # 39 h per map (job 22702, 2026-11-02); one episode is about a tenth.
    evaluation.add_argument("--seeds", nargs="+", type=int, help="only these episode seeds, e.g. 30001")
    evaluation.add_argument("--output", type=Path, required=True)
    scoring = commands.add_parser("score")
    scoring.add_argument("--inputs", nargs="+", type=Path, required=True)
    scoring.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "sanity":
        from .sanity import learning_check
        return 0 if learning_check(args.output, args.allow_dirty)["status"] == "pass" else 1
    elif args.command == "prepare":
        from .evaluation import prepare
        prepare(configuration(args.config), args.output)
    elif args.command == "train":
        from .training import train
        if args.stop_after_updates is not None and args.stop_after_updates < 1:
            parser.error("--stop-after-updates must be positive")
        result = train(configuration(args.config), args.output, args.seed, args.device,
                       args.resume, args.stop_after_updates, args.allow_dirty)
        return 0 if result["status"] == "complete" or args.stop_after_updates is not None else 75
    elif args.command == "validate":
        from .evaluation import validate
        validate(args.training_run, args.tasks, args.output)
    elif args.command == "select":
        from .scoring import select
        selected = select(args.validation, args.output)
        print("selected:", selected["checkpoint"])
    elif args.command == "evaluate":
        from .controllers import ClassicalController, RandomController, WaitController
        from .evaluation import evaluate, learned_controller, read_tasks
        seed, checkpoint_hash = "", ""
        if args.controller in (None, "mappo", "dqn"):
            if not args.selection:
                parser.error("learned-controller testing requires --selection")
            with args.selection.open(encoding="utf-8") as handle:
                selection_record = json.load(handle)
            if selection_record.get("kind") != "selection" or selection_record.get("status") != "complete":
                parser.error("invalid checkpoint selection record")
            trained = selection_record["configuration"]
            method = "dqn" if "dqn" in trained else "mappo"
            if args.controller is not None and args.controller != method:
                parser.error("--controller disagrees with the checkpoint selection")
            controller = learned_controller(selection_record["selected"]["checkpoint"], trained)
            spec = trained
            if args.config:
                # Re-test on new test maps: the checkpoint is still verified
                # against its training configuration above, and the run
                # records that configuration's digest beside the new one.
                from .config import digest, retest_configuration
                spec = retest_configuration(trained, configuration(args.config))
                controller.trained_configuration_sha256 = digest(trained)
            if controller.checkpoint_hash != selection_record["selected"]["actor_sha256"]:
                raise ValueError("selection checkpoint hash mismatch")
            from .config import file_hash
            controller.selection_sha256 = file_hash(args.selection)
            seed, checkpoint_hash = selection_record["training_seed"], controller.checkpoint_hash
        else:
            if args.selection:
                parser.error("scripted controllers use --config, not --selection")
            spec = configuration(args.config)
            controller = (RandomController() if args.controller == "random" else WaitController()
                          if args.controller == "wait" else ClassicalController(args.controller, None))
        tasks = [task for suite in args.suite for task in read_tasks(args.tasks, spec, suite)]
        if args.maps:
            # Filter AFTER read_tasks, so every shard still verifies the full
            # frozen task table (hashes, spawns) before running its subset.
            # Each episode is reseeded from its own task (Session.reset_task),
            # so a shard produces the same episodes it would in a full run.
            tasks = [task for task in tasks if Path(task.map_path).stem in args.maps]
            # A typo in a map name must fail immediately, not produce an
            # empty or partial shard that score() later rejects as incomplete.
            missing = set(args.maps) - {Path(task.map_path).stem for task in tasks}
            if missing:
                parser.error("no tasks for maps {} in suites {}".format(sorted(missing), args.suite))
        if args.seeds:
            tasks = [task for task in tasks if task.seed in args.seeds]
            missing = set(args.seeds) - {task.seed for task in tasks}
            if missing:
                parser.error("no tasks for seeds {} in this selection".format(sorted(missing)))
        evaluate(spec, tasks, args.output, controller, seed, checkpoint_hash)
    else:
        from .scoring import score
        score(args.inputs, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
