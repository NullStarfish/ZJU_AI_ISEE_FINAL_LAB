"""Compare alternative discrete state definitions for Flappy Bird Q-learning.

This script does not modify q_learning.py. It trains and evaluates each state
definition under the same Q-learning parameters and random seeds.
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path
from statistics import mean, median, pstdev

import flappy_bird_gymnasium
import gymnasium
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from q_learning import GameAI


STATE_DESCRIPTIONS = {
    "baseline3": "(dx, distance to bottom pipe, vertical velocity)",
    "gap_center3": "(dx, distance to gap center, vertical velocity)",
    "boundaries4": "(dx, distance to top, distance to bottom, vertical velocity)",
    "angle4": "(baseline3 + rotation)",
    "next_pipe5": "(baseline3 + next-pipe dx and gap-center distance)",
    "rich7": "(boundaries4 + rotation + next-pipe dx and gap-center distance)",
    "bird_y4": "(baseline3 + coarsely quantized absolute bird height)",
    "next_gap4": "(baseline3 + coarse next-pipe gap-center distance)",
    "bird_next5": "(baseline3 + coarse bird height and next gap distance)",
}


def nearest_pipe_indices(obs) -> tuple[int, int]:
    """Return the starts of the current and following real pipe slots."""
    bird_x = 0.2
    pipe_width = 52 / 288

    if bird_x > obs[0] + pipe_width:
        return 3, 6
    return 0, 3


def quantize(value: float, factor: int) -> int:
    return int(factor * value)


def make_state(obs, mode: str, factor: int) -> tuple[int, ...]:
    """Build one of the candidate sparse Q-table states."""
    current, following = nearest_pipe_indices(obs)
    bird_x = 0.2
    bird_y = obs[9]
    velocity = obs[10]
    angle = obs[11]

    pipe_x = obs[current]
    top_y = obs[current + 1]
    bottom_y = obs[current + 2]
    gap_center_y = 0.5 * (top_y + bottom_y)

    dx = pipe_x - bird_x
    top_distance = top_y - bird_y
    bottom_distance = bottom_y - bird_y
    center_distance = gap_center_y - bird_y

    baseline = (
        quantize(dx, factor),
        quantize(bottom_distance, factor),
        quantize(velocity, factor),
    )

    if mode == "baseline3":
        return baseline
    if mode == "gap_center3":
        return (
            quantize(dx, factor),
            quantize(center_distance, factor),
            quantize(velocity, factor),
        )
    if mode == "boundaries4":
        return (
            quantize(dx, factor),
            quantize(top_distance, factor),
            quantize(bottom_distance, factor),
            quantize(velocity, factor),
        )
    if mode == "angle4":
        return baseline + (quantize(angle, factor),)
    if mode == "bird_y4":
        return baseline + (quantize(bird_y, 10),)

    next_x = obs[following]
    next_top = obs[following + 1]
    next_bottom = obs[following + 2]
    next_center_distance = 0.5 * (next_top + next_bottom) - bird_y
    next_features = (
        quantize(next_x - bird_x, factor),
        quantize(next_center_distance, factor),
    )

    if mode == "next_pipe5":
        return baseline + next_features
    if mode == "next_gap4":
        return baseline + (quantize(next_center_distance, 10),)
    if mode == "bird_next5":
        return baseline + (
            quantize(bird_y, 10),
            quantize(next_center_distance, 10),
        )
    if mode == "rich7":
        return (
            quantize(dx, factor),
            quantize(top_distance, factor),
            quantize(bottom_distance, factor),
            quantize(velocity, factor),
            quantize(angle, factor),
            *next_features,
        )
    raise ValueError(f"Unknown state mode: {mode}")


def make_env(score_limit: int):
    return gymnasium.make(
        "FlappyBird-v0",
        render_mode=None,
        use_lidar=False,
        normalize_obs=True,
        score_limit=score_limit,
    )


def train(
    mode: str,
    factor: int,
    iterations: int,
    alpha: float,
    gamma: float,
    epsilon: float,
    death_reward: float,
    train_seed: int,
    score_limit: int,
) -> GameAI:
    random.seed(train_seed)
    np.random.seed(train_seed)
    agent = GameAI(alpha=alpha, gamma=gamma, epsilon=epsilon)
    env = make_env(score_limit)

    for episode in range(iterations):
        obs, _ = env.reset(seed=train_seed + episode)
        while True:
            state = make_state(obs, mode, factor)
            action = agent.choose_action(state)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            if reward == -1:
                reward = death_reward
            agent.update(
                state,
                action,
                make_state(next_obs, mode, factor),
                reward,
            )
            if terminated or truncated:
                break
            obs = next_obs

    env.close()
    return agent


def evaluate(
    agent: GameAI,
    mode: str,
    factor: int,
    episodes: int,
    eval_seed: int,
    score_limit: int,
) -> list[int]:
    random.seed(eval_seed)
    np.random.seed(eval_seed)
    env = make_env(score_limit)
    scores = []

    for episode in range(episodes):
        obs, _ = env.reset(seed=eval_seed + episode)
        while True:
            action = agent.choose_action(
                make_state(obs, mode, factor),
                use_epsilon=False,
            )
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                scores.append(info["score"])
                break

    env.close()
    return scores


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(results: list[dict], output_dir: Path) -> None:
    labels = [row["state_mode"] for row in results]
    means = [row["mean_score"] for row in results]
    errors = [row["score_std"] for row in results]

    fig, axis = plt.subplots(figsize=(10, 5.5))
    positions = np.arange(len(labels))
    axis.bar(positions, means, yerr=errors, capsize=4)
    axis.set_xticks(positions, labels, rotation=20, ha="right")
    axis.set_ylabel("Evaluation mean score")
    axis.set_title("Comparison of State Definitions")
    axis.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "state_comparison.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 5))
    entries = [row["q_table_entries"] for row in results]
    axis.scatter(entries, means, s=70)
    for entry, score, label in zip(entries, means, labels):
        axis.annotate(label, (entry, score), xytext=(5, 5),
                      textcoords="offset points")
    axis.set_xlabel("Q-table entries")
    axis.set_ylabel("Evaluation mean score")
    axis.set_title("State Size vs. Performance")
    axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "state_size_vs_score.png", dpi=180)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=50_000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--factor", type=int, default=30)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--death-reward", type=float, default=-1000)
    parser.add_argument("--train-seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=100_000)
    parser.add_argument("--score-limit", type=int, default=1000)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=list(STATE_DESCRIPTIONS),
        default=list(STATE_DESCRIPTIONS),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "state_results",
    )
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.quick:
        args.iterations = 10_000
        args.eval_episodes = 30

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    best_mean = float("-inf")

    for index, mode in enumerate(args.modes, start=1):
        print(f"[{index}/{len(args.modes)}] Training state={mode}")
        start = time.time()
        agent = train(
            mode=mode,
            factor=args.factor,
            iterations=args.iterations,
            alpha=args.alpha,
            gamma=args.gamma,
            epsilon=args.epsilon,
            death_reward=args.death_reward,
            train_seed=args.train_seed,
            score_limit=args.score_limit,
        )
        scores = evaluate(
            agent,
            mode=mode,
            factor=args.factor,
            episodes=args.eval_episodes,
            eval_seed=args.eval_seed,
            score_limit=args.score_limit,
        )
        row = {
            "state_mode": mode,
            "description": STATE_DESCRIPTIONS[mode],
            "dimensions": len(make_state(
                np.array([1, 0.2, 0.4, 1, 0.3, 0.5,
                          1, 0.4, 0.6, 0.5, 0, 0]),
                mode,
                args.factor,
            )),
            "obs_mul_factor": args.factor,
            "alpha": args.alpha,
            "gamma": args.gamma,
            "epsilon": args.epsilon,
            "iterations": args.iterations,
            "eval_episodes": args.eval_episodes,
            "mean_score": mean(scores),
            "median_score": median(scores),
            "score_std": pstdev(scores),
            "min_score": min(scores),
            "max_score": max(scores),
            "q_table_entries": len(agent.q),
            "elapsed_seconds": time.time() - start,
        }
        results.append(row)
        print(
            f"  mean={row['mean_score']:.2f}, "
            f"median={row['median_score']:.2f}, "
            f"max={row['max_score']}, entries={row['q_table_entries']}"
        )
        agent.save_q(str(output_dir / f"q_{mode}.pkl"))
        if row["mean_score"] > best_mean:
            best_mean = row["mean_score"]
            agent.save_q(str(output_dir / "q_best_state.pkl"))
        write_csv(output_dir / "state_results.csv", results)

    plot_results(results, output_dir)
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
