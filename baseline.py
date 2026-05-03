##
## EPITECH PROJECT, 2026
## G-AIA-401-PAR-4-1-starttrek-15
## File description:
## baseline
##

import argparse
import random
import gymnasium as gym
import numpy as np
import yaml
import pygame
from collections import deque
import torch
import torch.nn as nn
import torch.nn.functional as F

LEARNING_RATE = 5e-4
GAMMA = 0.99
BATCH_SIZE = 32
MEMORY_CAPACITY = 10000
EPISODES = 500
FRAMES = 1000
UPDATE_FREQUENCY = 1000


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def random_policy(_obs):
    return random.randint(0, 3)

def heuristic_policy(obs):
    _, _, _, vy, angle, angular_vel, left_leg, right_leg = obs

    if left_leg and right_leg:
        return 0
    tilt = angle + 0.5 * angular_vel
    if tilt > 0.15:
        return 3
    if tilt < -0.15:
        return 1
    if vy < -1.0:
        return 2
    return 0

class NeuralNetwork(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.linear1 = nn.Linear(env.observation_space.shape[0], 128)
        self.linear2 = nn.Linear(128, 128)
        self.linear3 = nn.Linear(128, env.action_space.n)

    def forward(self, x):
        x = F.relu(self.linear1(x))
        x = F.relu(self.linear2(x))
        x = self.linear3(x)
        return x

    def predict(self, x):
        return x.argmax().detach().item()


class Memory():
    def __init__(self, N):
        self.D = deque(maxlen=N)

    def store_transition(self, state, action, reward, done, new_state):
        return self.D.append((state, action, reward, done, new_state))
    
    def retrieve_transitions(self):
        transitions = random.sample(self.D, BATCH_SIZE)

        states = ([t[0] for t in transitions])
        actions = ([t[1] for t in transitions])
        rewards = ([t[2] for t in transitions])
        dones = ([t[3] for t in transitions])
        new_states = ([t[4] for t in transitions])

        states_t = torch.FloatTensor(states).to(device)
        actions_t = torch.LongTensor(actions).unsqueeze(1).to(device)
        rewards_t = torch.FloatTensor(rewards).unsqueeze(1).to(device)
        dones_t = torch.FloatTensor(dones).unsqueeze(1).to(device)
        new_states_t = torch.FloatTensor(new_states).to(device)

        return states_t, actions_t, rewards_t, dones_t, new_states_t

replay = Memory(MEMORY_CAPACITY)

def  DQN( epsilon, greedy_action, action_space):
    random_value = random.random()
    if random_value > epsilon:
        return greedy_action
    if random_value <= epsilon:
        return action_space.sample()

POLICIES = {
    "random": random_policy,
    "heuristic": heuristic_policy,
    "DQN" : DQN,
}

def get_end_event(obs, terminated, truncated):
    if truncated:
        return "sleep"
    if terminated:
        if obs[6] and obs[7]:
            return "landed"
        if abs(obs[0]) >= 0.95:
            return "out_of_view"
        return "crash"
    return "quit"

def run(cfg, render=False):
    policy = POLICIES[cfg["policy"]]
    render_mode = "human" if render else None
    env = gym.make("LunarLander-v3", render_mode=render_mode)

    online_network = NeuralNetwork(env)
    target_network = NeuralNetwork(env)
    # Voir si on peut utiliser un optimizer 
    optimizer = torch.optim.RMSprop(params=online_network.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.SmoothL1Loss()
    for episode in range(cfg["episodes"]):
        obs, _ = env.reset(seed=cfg["seed"] + episode)
        total_reward = 0.0
        terminated = truncated = quit_requested = False
        while True:
            if render:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        quit_requested = True
                        break
            if quit_requested:
                break
            action = policy(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        cause = get_end_event(obs, terminated, truncated) if not quit_requested else "quit"
        print(f"episode {episode + 1:4d} | reward {total_reward:8.2f} | {cause}")
        if quit_requested:
            break
    env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    run(cfg, render=args.render)
