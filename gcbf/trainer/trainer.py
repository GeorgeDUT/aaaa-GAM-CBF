import csv
import os
import numpy as np
import torch

from typing import Tuple
from time import time
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from torch_geometric.data import Data

from gcbf.env import MultiAgentEnv
from gcbf.algo import Algorithm


class Trainer:

    def __init__(
            self,
            env: MultiAgentEnv,
            env_test: MultiAgentEnv,
            algo: Algorithm,
            log_dir: str
    ):
        self.env = env
        self.env_test = env_test
        self.algo = algo
        self.log_dir = log_dir

        # make dir for the models
        if not os.path.exists(log_dir):
            os.mkdir(log_dir)
        self.model_dir = os.path.join(log_dir, 'models')
        if not os.path.exists(self.model_dir):
            os.mkdir(self.model_dir)

        # set up log writer
        self.summary_dir = os.path.join(log_dir, 'summary')
        self.writer = SummaryWriter(log_dir=self.summary_dir)

        self.eval_log_path = os.path.join(log_dir, 'train_eval_log.csv')
        self.best_success = -float('inf')
        self.best_safe_success = -float('inf')
        if not os.path.exists(self.eval_log_path):
            with open(self.eval_log_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'step', 'elapsed_time', 'reward_mean', 'reward_std',
                    'length_mean', 'length_std', 'safe_mean', 'safe_std',
                    'reach_mean', 'reach_std', 'success_mean', 'success_std',
                    'checkpoint_path'
                ])

    def train(self, steps: int, eval_interval: int, eval_epi: int):
        """
        Start training

        Parameters
        ----------
        steps: int,
            number of training steps
        eval_interval: int,
            interval of steps between evaluations
        eval_epi: int,
            number of episodes for evaluation
        """
        # record start time
        start_time = time()

        # reset the environment
        data = self.env.reset()

        verbose = None
        for step in tqdm(range(1, steps + 1), ncols=80):
            data.update(Data(u_ref=self.env.u_ref(data)))
            action = self.algo.step(data, prob=1 - (step - 1) / steps)
            next_data, reward, done, info = self.env.step(action)
            next_data.update(Data(u_ref=self.env.u_ref(next_data)))
            self.algo.post_step(data, action, reward, done, next_data)
            if done:
                data = self.env.reset()
            else:
                data = next_data

            # update the algorithm
            if self.algo.is_update(step):
                verbose = self.algo.update(step, self.writer)

            # evaluate the algorithm
            if step % eval_interval == 0:
                if eval_epi > 0:
                    if eval_epi > 0:
                        eval_info = self.eval(step, eval_epi)
                        elapsed_time = time() - start_time
                        reward = eval_info['reward_mean']
                        eval_verbose = f"step: {step}, time: {elapsed_time:.0f}s, reward: {reward:.2f}"
                        eval_verbose += f", safe: {eval_info['safe_mean']:.2f}, reach: {eval_info['reach_mean']:.2f}, success: {eval_info['success_mean']:.2f}, length: {eval_info['length_mean']:.2f}"
                        tqdm.write(eval_verbose)
                if verbose is not None:
                    verbose_update = f'step: {step}'
                    for key in verbose.keys():
                        verbose_update += f', {key}: {verbose[key]:.3f}'
                    tqdm.write(verbose_update)
                checkpoint_path = os.path.join(self.model_dir, f'step_{step}')
                self.algo.save(checkpoint_path)
                if eval_epi > 0:
                    elapsed_time = time() - start_time
                    self._write_eval_log(step, elapsed_time, eval_info, checkpoint_path)
                    success_mean = eval_info['success_mean']
                    safe_success_score = eval_info['success_mean'] + 0.1 * eval_info['safe_mean']
                    if success_mean > self.best_success:
                        self.algo.save(os.path.join(self.model_dir, 'best_success'))
                        self.best_success = success_mean
                    if safe_success_score > self.best_safe_success:
                        self.algo.save(os.path.join(self.model_dir, 'best_safe_success'))
                        self.best_safe_success = safe_success_score
                self.algo._env = self.env

        self.algo.save(os.path.join(self.model_dir, 'final'))
        print(f'> Done in {time() - start_time:.0f} seconds')

    def _write_eval_log(self, step: int, elapsed_time: float, eval_info: dict, checkpoint_path: str):
        with open(self.eval_log_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                step, elapsed_time, eval_info['reward_mean'], eval_info['reward_std'],
                eval_info['length_mean'], eval_info['length_std'],
                eval_info['safe_mean'], eval_info['safe_std'],
                eval_info['reach_mean'], eval_info['reach_std'],
                eval_info['success_mean'], eval_info['success_std'], checkpoint_path,
            ])

    def eval(self, step: int, eval_epi: int) -> Tuple[float, dict]:
        """
        Evaluate the current model

        Parameters
        ----------
        step: int,
            current training step
        eval_epi: int,
            number of episodes for evaluation

        Returns
        -------
        reward: float
            average episode reward
        info: dict
            other information
        """
        rewards = []
        lengths = []
        safe_rates = []
        reach_rates = []
        success_rates = []
        self.algo._env = self.env_test
        for i_epi in range(eval_epi):
            safe_agent = torch.ones(self.env_test.num_agents).bool()
            reach = torch.zeros(self.env_test.num_agents).bool()
            data = self.env_test.reset()
            epi_reward = 0.
            epi_length = 0.
            while True:
                data.update(Data(u_ref=self.env_test.u_ref(data)))
                action = self.algo.apply(data)
                data, reward, done, info = self.env_test.step(action)
                epi_reward += np.mean(reward)
                epi_length += 1
                if 'collision' in info.keys():
                    safe_agent[info['collision']] = False
                if 'reach' in info.keys():
                    reach = info['reach'].cpu()
                if done:
                    break

            success_agent = torch.logical_and(reach, safe_agent)
            rewards.append(epi_reward)
            lengths.append(epi_length)
            safe_rates.append(safe_agent.sum().item() / self.env_test.num_agents)
            reach_rates.append(reach.sum().item() / self.env_test.num_agents)
            success_rates.append(success_agent.sum().item() / self.env_test.num_agents)

        eval_info = {
            'reward_mean': float(np.mean(rewards)),
            'reward_std': float(np.std(rewards)),
            'length_mean': float(np.mean(lengths)),
            'length_std': float(np.std(lengths)),
            'safe_mean': float(np.mean(safe_rates)),
            'safe_std': float(np.std(safe_rates)),
            'reach_mean': float(np.mean(reach_rates)),
            'reach_std': float(np.std(reach_rates)),
            'success_mean': float(np.mean(success_rates)),
            'success_std': float(np.std(success_rates)),
        }
        self.writer.add_scalar('test/reward', eval_info['reward_mean'], step)
        self.writer.add_scalar('test/safe_rate', eval_info['safe_mean'], step)
        self.writer.add_scalar('test/reach_rate', eval_info['reach_mean'], step)
        self.writer.add_scalar('test/success_rate', eval_info['success_mean'], step)
        self.writer.add_scalar('test/length', eval_info['length_mean'], step)
        return eval_info
