from q_learning import train, play, GameAI
import datetime
import argparse
import time
import random
import numpy as np

random.seed(42)
np.random.seed(42)

parser = argparse.ArgumentParser(description="Flappy Bird")
parser.add_argument("--train", action=argparse.BooleanOptionalAction, default=False,
	help='Enable or disable the training process, use --no-train to disable it')
args = parser.parse_args()

# 参数设置
alpha     = 0.3
gamma     = 0.90
epsilon   = 0.1
iteration = 40000
if args.train:
	now_time = datetime.datetime.now().strftime('%m%d_%H%M%S')
	# 根据当前时间给Q-Function命名
	#path = 'q_' + now_time + '.pkl'
	path = 'q_file.pkl'
	start_time = time.time()
	ai = train(iteration, alpha, gamma, epsilon)
	interval = int(time.time() - start_time)  # Get elapsed time in seconds
	minute = interval // 60
	second = interval % 60
	print("Training time:", f"{minute} min and {second} sec")
	ai.save_q(path)
else:
	ai = GameAI()
	"""
	请将'q_timestamp.pkl'替换成你自己的Q-Function的保存路径
	"""
	#path = 'q_timestamp.pkl'
	path='q_real_best.pkl'
	ai.load_q(path)
	play(ai, render_mode=None)

