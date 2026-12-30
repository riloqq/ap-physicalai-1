"""Пять запусков PPO и дополнительная проверка чувствительности к seed."""

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def execute(script, args, log):
    with log.open("x", encoding="utf-8") as file:
        subprocess.run([sys.executable, "-u", script, *args], cwd=ROOT, check=True,
                       stdout=file, stderr=subprocess.STDOUT)


def experiment(name, options, iterations, seed):
    path = ROOT / "logs" / name
    train_log = OUT / f"{name}.train.log"
    command = ["--exp_name", name, "--seed", str(seed), *options]
    if not train_log.exists():
        if path.exists():
            raise FileExistsError(path)
        execute("train.py", command, train_log)
    log = train_log.read_text(encoding="utf-8")
    duration = re.search(r"Обучение завершено за (\d+) с", log)
    model = path / f"model_{iterations - 1}.pt"
    if not duration or not model.is_file():
        raise RuntimeError(f"Проверьте журнал {train_log}")
    config = json.loads((path / "config.json").read_text())
    envs = int(options[options.index("--num_envs") + 1])
    scales = {"box_target": 8.0, "gripper_box": 4.0, "no_floor_collision": 0.25, "robot_target_qpos": 0.3}
    if "--reward-scale" in options:
        key, value = options[options.index("--reward-scale") + 1:]
        scales[key] = float(value)
    if (config["max_iterations"] != iterations or config["seed"] != seed
            or config["num_envs"] != envs or config["reward_scales"] != scales):
        raise ValueError(f"{name}: сохранён другой эксперимент")
    (OUT / f"{name}.config.json").write_text(json.dumps(config, indent=2) + "\n")
    metrics = OUT / f"{name}.json"
    evaluation_log = OUT / f"{name}.eval.log"
    if not evaluation_log.exists():
        execute("inference.py", ["--headless", "--checkpoint", str(model), "--seed", "42",
                                 "--episodes", "10", "--metrics", str(metrics)], evaluation_log)
    if "success rate =" not in evaluation_log.read_text(encoding="utf-8"):
        raise RuntimeError(f"Проверьте журнал {evaluation_log}")
    episodes = json.loads(metrics.read_text())
    if [ep["seed"] for ep in episodes] != list(range(42, 52)):
        raise ValueError("Неполная проверка инференса")
    curve = {}
    for block in log.split("Learning iteration ")[1:]:
        reward = re.search(r"Mean reward:\s*([+-]?[\d.]+)", block)
        if reward:
            curve[int(block.split("/")[0]) + 1] = float(reward[1])
    return {
        "experiment": name,
        "command": "python3 train.py " + " ".join(command),
        "mean_reward": curve[iterations],
        "SR_of_10": sum(ep["success"] for ep in episodes),
        "reached_of_10": sum(ep["reached_box"] for ep in episodes),
        "grasped_of_10": sum(ep["grasp"] for ep in episodes),
        "mean_final_distance_m": round(mean(ep["final_distance_m"] for ep in episodes), 4),
        "train_seconds": int(duration[1]),
    }, curve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=1001)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--comparison-seed", type=int, help="Дополнительный baseline с другим seed обучения")
    args = parser.parse_args()
    if args.comparison_seed == args.seed:
        parser.error("Для сравнения выберите другой seed обучения")
    OUT.mkdir(exist_ok=True)
    variants = {
        "baseline": [],
        "scale_half": ["--num_envs", str(args.envs // 2)],
        "box_target_strong": ["--reward-scale", "box_target", "40"],
        "qpos_strong": ["--reward-scale", "robot_target_qpos", "30"],
        "gripper_box_strong": ["--reward-scale", "gripper_box", "16"],
    }
    if args.comparison_seed is not None:
        variants[f"baseline_seed_{args.comparison_seed}"] = []
    records = []
    fig, axes = plt.subplots(3, 2, layout="constrained", figsize=(10, 8))
    for axis, (name, flags) in zip(axes.flat, variants.items()):
        print(f"Запуск {name}", flush=True)
        options = ["--max_iters", str(args.iterations)]
        if name != "scale_half":
            options.extend(["--num_envs", str(args.envs)])
        comparison = name.startswith("baseline_seed_")
        seed = args.comparison_seed if comparison else args.seed
        record, curve = experiment(name, options + flags, args.iterations, seed)
        if name == "baseline":
            baseline_curve = curve
        records.append(record)
        record["delta_reward"] = round(record["mean_reward"] - records[0]["mean_reward"], 2)
        record["delta_sr_pp"] = 10 * (record["SR_of_10"] - records[0]["SR_of_10"])
        print(record, flush=True)
        if comparison:
            axis.plot(list(baseline_curve), list(baseline_curve.values()), color="#c16625",
                      label=f"seed {args.seed}")
        axis.plot(list(curve), list(curve.values()), color="#205c87", label=f"seed {seed}")
        if comparison:
            axis.legend(loc="lower right")
        axis.set(title="Сравнение baseline" if comparison else name,
                 xlabel="Итерация", ylabel="Средняя награда")
        axis.grid(alpha=0.25)
    if args.comparison_seed is None:
        axes.flat[-1].set_axis_off()
    fig.savefig(OUT / "curves.png", dpi=150)
    with (OUT / "experiments.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
