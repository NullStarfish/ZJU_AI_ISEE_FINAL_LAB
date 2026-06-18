from typing import List, Dict, Tuple, Set
import random
import gymnasium
import numpy as np
import flappy_bird_gymnasium
import pickle
import datetime
import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

random.seed(42)
np.random.seed(42)

class GameAI():

    def __init__(self, alpha=0.5, gamma=1, epsilon=0.1):
        """
        初始化：
        一个字典self.q表示Q-Function，存储从（状态，行动）对到Q-Value的映射，

        Args:
        * alpha: 学习率
        * gamma: 折扣因子
        * epsilon: 行动时的探索概率
        """
        self.q = dict()
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

    def save_q(self, path:str):
        """
        根据path保存Q-Function

        Args:
        * path: Q-Function的保存路径
        """
        with open(path, 'wb') as ff:
            pickle.dump(self.q, ff)

    def load_q(self, path:str):
        """
        根据path读取Q-Function

        Args:
        * path: Q-Function文件的读取路径
        """
        with open(path, 'rb') as ff:
            self.q = pickle.load(ff)

    def get_q_value(self, state: Tuple[int, ...], action:int) -> float:
        """
        返回(state, action)对的Q-Value，
        如果self.q中不存在对应的Q-Value，则返回0。

        Args:
        * state: 状态
        * action: 行动

        Returns:
        * (state, action)对的Q-Value
        """

        """
        TODO 1:
            请在此处实现get_q_value()的功能
            然后删除或注释掉raise NotImplementedError
        """
        if (state, action) in self.q:
            return self.q[(state, action)]
        else:
            return 0

    def best_future_reward(self, state: Tuple[int, ...]) -> float:
        """
        给定状态state，考虑该状态中所有可能的（状态，行动）对，返回所有Q-Value的最大值。
        如果（状态，行动）对不在self.q中，则使用0作为Q-Value。
        如果该状态下没有合法行动，则返回0。

        Args:
        * state: 状态

        Returns:
        * 最大的Q-Value
        """

        """
        TODO 2:
            请在此处实现best_future_reward()的功能
            然后删除或注释掉raise NotImplementedError
        """
        return max([ self.get_q_value(state, action) for action in range(2)])


    def update(self, old_state: Tuple[int, ...], action: int, new_state: Tuple[int, ...], reward):
        """
        给定一个(old_state, action, new_state, reward)样本对，
        使用Q-Learning算法更新Q-Value。

        Args:
        * old_state: 旧状态
        * action: 行动
        * new_state: 新状态
        * reward: 回报
        """

        """
        TODO 3:
            请在此处实现update()的功能
            然后删除或注释掉raise NotImplementedError
        """
        old_q = self.get_q_value(old_state, action)
        future_reward = self.best_future_reward(new_state)

        self.q[(old_state, action)] = (
            (1 - self.alpha) * old_q
            + self.alpha * (
                reward + self.gamma * future_reward
            )
        )

    def choose_action(self, state: Tuple[int, ...], use_epsilon=True) -> int:
        """
        给定状态，返回要采取的行动。
        如果epsilon为False，则返回该状态下的最优行动（具有最高Q-Value的行动，如果self.q中不存在则Q-Value为0）。
        如果epsilon为True，则以概率self.epsilon选择一个随机的合法行动，以概率1-self.epsilon选择最优行动。
        如果多个行动具有相同的Q-Value，则可以返回其中任何一个。

        Args:
        * state: 当前的状态
        * use_epsilon: 是否使用epsilon-greedy算法

        Returns:
        * 采取的行动
        """

        """
        TODO 4:
            请在此处实现choose_action()的功能
            然后删除或注释掉raise NotImplementedError
        """
        q0 = self.get_q_value(state, 0)
        q1 = self.get_q_value(state, 1)

        if q0 == q1:
            optimal_action = random.choice([0, 1])
        elif q0 > q1:
            optimal_action = 0
        else:
            optimal_action = 1

        if use_epsilon:
            whether_random = random.random() < self.epsilon
            if whether_random:
                return random.randint(0, 1)
            else:
                return optimal_action
        else:
            return optimal_action
            
            


    @classmethod
    def available_actions(cls, state: Tuple[int, ...]) -> Set[int]:
        """
        对给定的状态state，返回该状态下的所有合法行动。
        @classmethod表示这是类方法，因此不需要创建Nim的实例就可以调用该方法。
        调用方式为：GameAI.available_actions(state)。

        Args:
        * state: 当前的状态

        Returns:
        * 所有合法的行动
        """
        # 使用集合set来存储行动，确保集合中的元素不重复
        # 因为Bird的动作在任何状态下都是两个，所以传入的state实际上没有作用
        actions = set()
        actions.add(0)
        actions.add(1) # 1 means flap
        return actions

def process_obs(obs) -> Tuple[int, ...]:
    """
    通过obs_mul_factor，将游戏环境返回的各种观测值obs转换成合适的状态值。

    obs[0]: the last pipe's horizontal position
    obs[1]: the last top pipe's vertical position
    obs[2]: the last bottom pipe's vertical position
    obs[3]: the next pipe's horizontal position
    obs[4]: the next top pipe's vertical position
    obs[5]: the next bottom pipe's vertical position
    obs[6]: the next next pipe's horizontal position
    obs[7]: the next next top pipe's vertical position
    obs[8]: the next next bottom pipe's vertical position
    obs[9]: player's vertical position
    obs[10]: player's vertical velocity
    obs[11]: player's rotation

    Args:
    * obs: Flappy Bird游戏环境返回的各种观测值

    Return:
    * 根据状态设计，将当前的观测值转换成对应的状态state
    """
    obs_mul_factor = 30
    state = []
    """
    TODO 5:
        请在此处实现process_obs()的功能
        通过给定的观测值，合理设计并表示一个状态(不需要用到全部的观测值)
        提示：
        1. 可以使用文档中提到的状态设计示例，或者设计你认为更优的状态表示。
        2. 注意：由于字典的键必须是可哈希的，请务必确保最终返回的 state 是一个 tuple，而不是 list！
    """
    bird_x = 0.2
    pipe_width = 52 / 288

    # 当小鸟左端超过 last pipe 的右端时，最近管道切换为 next pipe。
    if bird_x > obs[0] + pipe_width:
        first_pipe_x = obs[3]
        first_bottom_pipe_y = obs[5]
    else:
        first_pipe_x = obs[0]
        first_bottom_pipe_y = obs[2]

    state = (
        int(obs_mul_factor * (first_pipe_x - bird_x)),
        int(obs_mul_factor * (first_bottom_pipe_y - obs[9])),
        int(obs_mul_factor * obs[10]),
    )
    return state

def train(iteration, alpha, gamma, epsilon):
    """
    通过让AI进行n次游戏来进行强化学习。

    Args:
    * iteration: 训练时进行的游戏次数
    * alpha: 学习率
    * gamma: 折扣因子
    * epsilon: 行动时的探索概率
    """
    player = GameAI(alpha=alpha, gamma=gamma, epsilon=epsilon)

    env = gymnasium.make("FlappyBird-v0", render_mode=None, use_lidar=False, normalize_obs=True)
    curve_interval = 500
    evaluation_episodes = 20
    interval_scores = []
    training_curve = []

    def evaluate_current_policy():
        """
        关闭epsilon，在固定测试环境中评估当前Q表。
        保存并恢复随机数状态，避免评估过程改变后续训练轨迹。
        """
        random_state = random.getstate()
        numpy_random_state = np.random.get_state()
        evaluation_env = gymnasium.make(
            "FlappyBird-v0",
            render_mode=None,
            use_lidar=False,
            normalize_obs=True,
        )
        evaluation_scores = []

        for episode in range(evaluation_episodes):
            evaluation_obs, _ = evaluation_env.reset(seed=100000 + episode)
            while True:
                evaluation_action = player.choose_action(
                    process_obs(evaluation_obs),
                    use_epsilon=False,
                )
                evaluation_obs, _, terminated, truncated, info = (
                    evaluation_env.step(evaluation_action)
                )
                if terminated or truncated:
                    evaluation_scores.append(info["score"])
                    break

        evaluation_env.close()
        random.setstate(random_state)
        np.random.set_state(numpy_random_state)
        return sum(evaluation_scores) / len(evaluation_scores)

    # 使用seed可以确保每次训练时游戏的随机性都是一致的
    obs, _ = env.reset(seed=42)
    # 进行多次游戏
    for i in range(iteration):
        if (i+1) % 5000 == 0:
            current_time = datetime.datetime.now().strftime("%H:%M:%S")
            print(f"[{current_time}] Training progress: {i+1} / {iteration} games (epsilon: {epsilon})")
        obs, _ = env.reset()
        while True:
            # Next action:
            # (feed the observation to your agent here)
            action = player.choose_action(process_obs(obs))

            # Processing:
            next_obs, reward, terminated, _, info = env.step(action)
            if reward == -1:
                reward = -1000

            # update the agent
            player.update(process_obs(obs), action, process_obs(next_obs), reward)

            # Checking if the player is still alive
            if terminated:
                interval_scores.append(info["score"])
                break

            obs = next_obs

        # 每隔N局记录一次区间平均分，用于绘制训练曲线
        if (i + 1) % curve_interval == 0:
            training_average_score = sum(interval_scores) / len(interval_scores)
            evaluation_average_score = evaluate_current_policy()
            training_curve.append(
                (
                    i + 1,
                    training_average_score,
                    evaluation_average_score,
                )
            )
            interval_scores.clear()

    env.close()

    # 当训练局数不能被curve_interval整除时，保存最后一段数据
    if interval_scores:
        training_average_score = sum(interval_scores) / len(interval_scores)
        evaluation_average_score = evaluate_current_policy()
        training_curve.append(
            (
                iteration,
                training_average_score,
                evaluation_average_score,
            )
        )

    output_dir = Path(__file__).resolve().parent / "training_outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "training_curve.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "episode",
                "training_average_score",
                "greedy_evaluation_average_score",
            ]
        )
        writer.writerows(training_curve)

    figure_path = output_dir / "training_curve.png"
    episodes = [row[0] for row in training_curve]
    training_average_scores = [row[1] for row in training_curve]
    evaluation_average_scores = [row[2] for row in training_curve]
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(8, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    axes[0].plot(
        episodes,
        evaluation_average_scores,
        color="tab:blue",
    )
    axes[0].set_ylabel("Greedy evaluation score")
    axes[0].set_title(
        f"Greedy Policy Evaluation ({evaluation_episodes} episodes)"
    )
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        episodes,
        training_average_scores,
        color="tab:orange",
    )
    axes[1].set_xlabel("Training episodes")
    axes[1].set_ylabel("Training score")
    axes[1].set_title("Training Policy (epsilon=0.1)")
    axes[1].grid(alpha=0.3)

    figure.suptitle("Q-Learning Training Curve")
    figure.tight_layout()
    figure.savefig(figure_path, dpi=180)
    plt.close(figure)

    print("Done training")
    print(f"Training curve data saved to: {csv_path}")
    print(f"Training curve figure saved to: {figure_path}")
    # 返回训练完毕的AI
    return player


def play(ai, audio_on=False, render_mode=None):
    env = gymnasium.make("FlappyBird-v0", audio_on=audio_on, render_mode=render_mode, use_lidar=False)
    scores = []
    # 同样，使用seed可以确保每次游戏的随机性都是一致的
    obs, _ = env.reset(seed=332)

    for _ in range(0, 100, 1):
        # print(obs)
        obs, _ = env.reset()
        while True:

            action = ai.choose_action(process_obs(obs), use_epsilon=False)

            # Processing:
            obs, _, done , _, info = env.step(action)
            """
            这里将Obs的输出注释掉了，如有调试需要，可以自行开启
            """
            # print(f"Obs: {obs}\n" f"Score: {info['score']}\n")

            if done:
                scores.append(info['score'])
                print(f"This try gets {info['score']} score(s).")
                break

    env.close()
    print(f'The average score(s) of Q-Function: {sum(scores) / len(scores)}')
    assert obs.shape == env.observation_space.shape
