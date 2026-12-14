"""Re-evaluate saved chunk policies on the exact prepared split in dataset.json."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

from so101.actuator.targets import JointTargets
from so101.data.demonstrations import DemonstrationDataset
from so101.data.lerobot_demos import load_sim_demos
from so101.data.lerobot_download import verify_interventions
from so101.evaluation.offline import diagnose
from so101.policy.actor import load_actor
from so101.policy.chunks import ActionCodec
from so101.trainer.runtime import runtime_info, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("dataset/lerobot-v3-bc-v1"))
    parser.add_argument("--corrections", type=Path)
    parser.add_argument("--real-data", type=Path, help="Override the real release root for a relocated study")
    parser.add_argument("--frame-cache", type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    actor, ckpt = load_actor(args.checkpoint, args.device)
    task, model = ckpt["task"], ckpt["model"]
    if "horizon" not in model:
        parser.error("Use a chunk policy")
    targets = JointTargets(**ckpt["targets"])
    manifest = json.loads(args.checkpoint.with_name("dataset.json").read_text())
    demos = load_sim_demos(args.data / "sim" / task, task, targets)
    if "intervention_sha256" in manifest:
        if not args.corrections or verify_interventions(args.corrections) != manifest["intervention_sha256"]:
            parser.error("Supply the original intervention release")
        demos.extend(load_sim_demos(args.corrections, task, targets))
    lookup = {d.directory.name: d for d in demos}
    codec = ActionCodec(targets, model).to(args.device)
    result = dict(task=task, runtime=runtime_info(args.device),
                  checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
    for name in ("train", "validation"):
        selected = []
        for row in manifest["episodes"]:
            if row["split"] != name or not row["used_steps"]:
                continue
            demo = lookup[row["episode"]]
            n = row["used_steps"]
            if (not demo.metadata.get("prepared") or n > len(demo.actions)
                    or demo.digest != row["metadata_and_rows_sha256"]):
                raise ValueError(f"{demo.directory}: mismatched trajectory")
            selected.append(replace(demo, states=demo.states[:n], actions=demo.actions[:n]))
        data = DemonstrationDataset(selected, targets, (model["width"], model["height"]),
                                    horizon=model["horizon"], history_stride=model["history_stride"])
        result[name] = diagnose(actor, codec, data, args.device, args.batch_size)
        print(name, result[name]["groups"]["all"]["1"], flush=True)
    if "real" in manifest:
        from so101.data.real_demos import load_real_demos
        real = manifest["real"]
        root = args.real_data / "real" / task if args.real_data else Path(real["root"])
        size = model["width"], model["height"]
        cache = args.frame_cache or args.checkpoint.parent.parent / "frames"
        demos = load_real_demos(root, task, targets, model["history_stride"], cache, size)
        groups = {"train": [], "validation": []}
        for demo, row in zip(demos, real["episodes"], strict=True):
            if (demo.directory.name != row["episode"] or demo.digest != real["checksums_sha256"]
                    or demo.metadata["modified"] != row["modified"]):
                raise ValueError(f"{demo.directory}: mismatched real trajectory")
            if row["eligible"]:
                groups[row["split"]].append(demo)
        for name, selected in groups.items():
            data = DemonstrationDataset(selected, targets, size, horizon=model["horizon"],
                                        history_stride=model["history_stride"])
            result["real_" + name] = diagnose(actor, codec, data, args.device, args.batch_size)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
