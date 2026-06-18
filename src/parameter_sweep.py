"""Run reproducible Q-learning parameter experiments and draw report figures.

Examples:
    python parameter_sweep.py --smoke
    python parameter_sweep.py --quick
    python parameter_sweep.py --iterations 50000 --eval-episodes 100

The script changes one parameter at a time around BASE_CONFIG. It exports:
    experiment_results.csv
    evaluation_scores.csv
    training_curves.csv
    parameter_comparison.png
    obs_mul_factor.png
    training_curve.png
    q_best_scan.pkl
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, median, pstdev

import flappy_bird_gymnasium
import gymnasium
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from q_learning import GameAI


BASE_CONFIG = {
    "alpha": 0.5,
    "gamma": 0.90,
    "epsilon": 0.1,
    "obs_mul_factor": 30,
    "death_reward": -1000.0,
}

SCAN_VALUES = {
    "alpha": [0.3, 0.5, 0.7],
    "gamma": [0.85, 0.90, 0.95, 0.99],
    "epsilon": [0.05, 0.1, 0.2],
    "obs_mul_factor": [10, 20, 30, 50],
    "death_reward": [-1.0, -100.0, -1000.0],
}


@dataclass(frozen=True)
class Experiment:
    experiment_id: str
    varied_parameter: str
    varied_value: float
    alpha: float
    gamma: float
    epsilon: float
    obs_mul_factor: int
    death_reward: float


def process_obs(obs, obs_mul_factor: int) -> tuple[int, int, int]:
    """Use the state definition from the assignment PDF."""
    bird_x = 0.2
    pipe_width = 52 / 288

    if bird_x > obs[0] + pipe_width:
        first_pipe_x = obs[3]
        first_bottom_pipe_y = obs[5]
    else:
        first_pipe_x = obs[0]
        first_bottom_pipe_y = obs[2]

    return (
        int(obs_mul_factor * (first_pipe_x - bird_x)),
        int(obs_mul_factor * (first_bottom_pipe_y - obs[9])),
        int(obs_mul_factor * obs[10]),
    )


def make_env(score_limit: int | None = None):
    return gymnasium.make(
        "FlappyBird-v0",
        render_mode=None,
        use_lidar=False,
        normalize_obs=True,
        score_limit=score_limit,
    )


def build_experiments() -> list[Experiment]:
    """Create a one-factor-at-a-time experiment set without duplicates."""
    experiments = [
        Experiment(
            experiment_id="exp_01",
            varied_parameter="baseline",
            varied_value=0.0,
            **BASE_CONFIG,
        )
    ]

    for parameter, values in SCAN_VALUES.items():
        for value in values:
            if value == BASE_CONFIG[parameter]:
                continue
            config = dict(BASE_CONFIG)
            config[parameter] = value
            experiments.append(
                Experiment(
                    experiment_id=f"exp_{len(experiments) + 1:02d}",
                    varied_parameter=parameter,
                    varied_value=float(value),
                    **config,
                )
            )
    return experiments


def train_agent(
    experiment: Experiment,
    iterations: int,
    train_seed: int,
    curve_interval: int,
    score_limit: int,
):
    random.seed(train_seed)
    np.random.seed(train_seed)

    agent = GameAI(
        alpha=experiment.alpha,
        gamma=experiment.gamma,
        epsilon=experiment.epsilon,
    )
    env = make_env(score_limit=score_limit)
    curve = []
    interval_scores = []

    for episode in range(1, iterations + 1):
        obs, _ = env.reset(seed=train_seed + episode)

        while True:
            state = process_obs(obs, experiment.obs_mul_factor)
            action = agent.choose_action(state)
            next_obs, reward, terminated, truncated, info = env.step(action)

            if reward == -1:
                reward = experiment.death_reward

            agent.update(
                state,
                action,
                process_obs(next_obs, experiment.obs_mul_factor),
                reward,
            )

            if terminated or truncated:
                interval_scores.append(info["score"])
                break
            obs = next_obs

        if episode % curve_interval == 0:
            curve.append(
                {
                    "experiment_id": experiment.experiment_id,
                    "episode": episode,
                    "training_average_score": mean(interval_scores),
                }
            )
            interval_scores.clear()

    if interval_scores:
        curve.append(
            {
                "experiment_id": experiment.experiment_id,
                "episode": iterations,
                "training_average_score": mean(interval_scores),
            }
        )

    env.close()
    return agent, curve


def evaluate_agent(
    agent: GameAI,
    obs_mul_factor: int,
    episodes: int,
    eval_seed: int,
    score_limit: int,
) -> list[int]:
    random.seed(eval_seed)
    np.random.seed(eval_seed)
    env = make_env(score_limit=score_limit)
    scores = []

    for episode in range(episodes):
        obs, _ = env.reset(seed=eval_seed + episode)
        while True:
            action = agent.choose_action(
                process_obs(obs, obs_mul_factor),
                use_epsilon=False,
            )
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                scores.append(info["score"])
                break

    env.close()
    return scores


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_parameter_comparison(results: list[dict], output_dir: Path) -> None:
    parameters = ["alpha", "gamma", "epsilon", "death_reward"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    baseline = next(
        row for row in results
        if row["varied_parameter"] == "baseline"
    )

    for axis, parameter in zip(axes.flat, parameters):
        rows = [
            row for row in results
            if row["varied_parameter"] == parameter
        ]
        rows.append(baseline)
        rows.sort(key=lambda row: float(row[parameter]))
        x = [float(row[parameter]) for row in rows]
        y = [float(row["mean_score"]) for row in rows]
        error = [float(row["score_std"]) for row in rows]
        axis.errorbar(x, y, yerr=error, marker="o", capsize=4)
        axis.set_title(f"Effect of {parameter}")
        axis.set_xlabel(parameter)
        axis.set_ylabel("Evaluation mean score")
        axis.grid(alpha=0.3)

    fig.suptitle("Q-learning Parameter Comparison")
    fig.tight_layout()
    fig.savefig(output_dir / "parameter_comparison.png", dpi=180)
    plt.close(fig)


def has_meaningful_results(results: list[dict]) -> bool:
    """Return whether at least one evaluated policy passed a pipe."""
    return any(float(row["max_score"]) > 0 for row in results)


def plot_obs_factor(results: list[dict], output_dir: Path) -> None:
    rows = [
        row for row in results
        if row["varied_parameter"] == "obs_mul_factor"
    ]
    rows.append(
        next(
            row for row in results
            if row["varied_parameter"] == "baseline"
        )
    )
    rows.sort(key=lambda row: float(row["obs_mul_factor"]))
    x = [float(row["obs_mul_factor"]) for row in rows]
    y = [float(row["mean_score"]) for row in rows]
    error = [float(row["score_std"]) for row in rows]

    fig, axis = plt.subplots(figsize=(7, 5))
    axis.errorbar(x, y, yerr=error, marker="o", capsize=4)
    axis.set_title("State Granularity vs. Average Score")
    axis.set_xlabel("obs_mul_factor")
    axis.set_ylabel("Evaluation mean score")
    axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "obs_mul_factor.png", dpi=180)
    plt.close(fig)


def plot_training_curve(
    curves: list[dict],
    best_experiment_id: str,
    output_dir: Path,
) -> None:
    rows = [
        row for row in curves
        if row["experiment_id"] == best_experiment_id
    ]
    rows.sort(key=lambda row: int(row["episode"]))

    fig, axis = plt.subplots(figsize=(8, 5))
    axis.plot(
        [int(row["episode"]) for row in rows],
        [float(row["training_average_score"]) for row in rows],
    )
    axis.set_title(f"Training Curve: {best_experiment_id}")
    axis.set_xlabel("Training episodes")
    axis.set_ylabel("Interval average score")
    axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "training_curve.png", dpi=180)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Scan Q-learning parameters and export report figures."
    )
    parser.add_argument("--iterations", type=int, default=50_000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--curve-interval", type=int, default=500)
    parser.add_argument("--score-limit", type=int, default=1000)
    parser.add_argument("--train-seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=100_000)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "experiment_results",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use 10000 training games and 30 evaluation games.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Only verify the pipeline; do not generate report figures.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.iterations = 5
        args.eval_episodes = 2
        args.curve_interval = 1
    elif args.quick:
        args.iterations = 10_000
        args.eval_episodes = 30
        args.curve_interval = 500

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    experiments = build_experiments()
    results = []
    evaluation_rows = []
    all_curves = []
    best_agent = None
    best_experiment = None
    best_mean = float("-inf")

    print(
        f"Running {len(experiments)} experiments: "
        f"{args.iterations} training games and "
        f"{args.eval_episodes} evaluation games each."
    )

    for index, experiment in enumerate(experiments, start=1):
        print(
            f"[{index}/{len(experiments)}] "
            f"{experiment.varied_parameter}={experiment.varied_value:g}"
        )
        start = time.time()
        agent, curve = train_agent(
            experiment,
            iterations=args.iterations,
            train_seed=args.train_seed,
            curve_interval=args.curve_interval,
            score_limit=args.score_limit,
        )
        scores = evaluate_agent(
            agent,
            obs_mul_factor=experiment.obs_mul_factor,
            episodes=args.eval_episodes,
            eval_seed=args.eval_seed,
            score_limit=args.score_limit,
        )

        result = {
            **asdict(experiment),
            "iterations": args.iterations,
            "eval_episodes": args.eval_episodes,
            "train_seed": args.train_seed,
            "eval_seed": args.eval_seed,
            "mean_score": mean(scores),
            "median_score": median(scores),
            "score_std": pstdev(scores),
            "min_score": min(scores),
            "max_score": max(scores),
            "zero_score_rate": sum(score == 0 for score in scores) / len(scores),
            "q_table_entries": len(agent.q),
            "elapsed_seconds": time.time() - start,
        }
        results.append(result)
        all_curves.extend(curve)
        evaluation_rows.extend(
            {
                "experiment_id": experiment.experiment_id,
                "evaluation_episode": episode,
                "score": score,
            }
            for episode, score in enumerate(scores, start=1)
        )

        print(
            f"  mean={result['mean_score']:.2f}, "
            f"median={result['median_score']:.2f}, "
            f"max={result['max_score']}, "
            f"Q entries={result['q_table_entries']}"
        )

        if result["mean_score"] > best_mean:
            best_mean = result["mean_score"]
            best_agent = agent
            best_experiment = experiment

        save_csv(output_dir / "experiment_results.csv", results)
        save_csv(output_dir / "evaluation_scores.csv", evaluation_rows)
        save_csv(output_dir / "training_curves.csv", all_curves)

    assert best_agent is not None and best_experiment is not None
    best_agent.save_q(str(output_dir / "q_best_scan.pkl"))

    if args.smoke:
        print(
            "Smoke test complete. Figures were intentionally not generated."
        )
    elif not has_meaningful_results(results):
        print(
            "No policy passed a pipe. CSV files were saved, but figures "
            "were not generated because the training run was insufficient."
        )
    else:
        plot_parameter_comparison(results, output_dir)
        plot_obs_factor(results, output_dir)
        plot_training_curve(
            all_curves,
            best_experiment.experiment_id,
            output_dir,
        )

    print(
        f"Best experiment: {best_experiment.experiment_id}, "
        f"mean score={best_mean:.2f}"
    )
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
