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
from collections import deque
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
import matplotlib.pyplot as plt
import os

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def random_policy(_obs):
    return random.randint(0, 3)

def heuristic(obs):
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

def heuristic_policy(obs):
    return heuristic(obs)


class NeuralNetwork(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.linear1 = nn.Linear(env.observation_space.shape[0], 64)
        self.linear2 = nn.Linear(64, 64)
        self.linear3 = nn.Linear(64, env.action_space.n)

    def forward(self, x):
        x = F.relu(self.linear1(x))
        x = F.relu(self.linear2(x))
        x = self.linear3(x)
        return x

    def predict(self, x):
        return x.argmax().detach().item()


class Memory():
    def __init__(self, capacity, batch_size):
        self.D = deque(maxlen=capacity)
        self.batch_size = batch_size

    def store_transition(self, state, action, reward, done, new_state):
        return self.D.append((state, action, reward, done, new_state))

    def retrieve_transitions(self):
        transitions = random.sample(self.D, self.batch_size)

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
    def get_action(self, epsilon, greedy_action, action_space):
        random_value = random.random()
        if random_value > epsilon:
            return greedy_action
        if random_value <= epsilon:
            return action_space.sample()

def DQN(epsilon, online_network, target_network, loss_fn, optimizer, env, state, steps,
        replay, gamma, frames, update_frequency):
    episode_reward = 0.0
    episode_loss = []

    for _ in range(frames):
        epsilon = max(0.01, epsilon * 0.99995)
        # interacting with the environment
        state_t = torch.as_tensor(np.array(state), dtype=torch.float32).to(device)
        q_values = online_network.forward(state_t)
        greedy_action = online_network.predict(q_values)
        action = replay.get_action(epsilon, greedy_action, env.action_space)

        new_state, reward, done, trunc, _ = env.step(action)
        episode_reward += reward
        replay.store_transition(state, action, reward, done, new_state)

        state = new_state
        ## updating network
        states, actions, rewards, dones, new_states = replay.retrieve_transitions()

        max_next_Q = target_network.forward(new_states).max(dim=1, keepdim=True)[0]
        Y = rewards + gamma * (1 - dones) * max_next_Q

        current_Q = online_network.forward(states).gather(dim=1, index=actions)

        loss = loss_fn(Y, current_Q)
        episode_loss.append(loss.item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if steps % update_frequency == 0:
            target_network.load_state_dict(online_network.state_dict())
        steps += 1
        if done or trunc:
            break

    cause = get_end_event(state, done, trunc)
    return episode_reward, episode_loss, epsilon, steps, cause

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
    policy_name  = cfg["policy"]
    learning_rate = cfg["learning_rate"]
    gamma = cfg["gamma"]
    batch_size = cfg["batch_size"]
    memory_capacity = cfg["memory_capacity"]
    frames = cfg["frames"]
    update_frequency = cfg["update_frequency"]

    render_mode = "human" if render else None
    env = gym.make("LunarLander-v3", render_mode=render_mode)

    online_network = NeuralNetwork(env).to(device)
    target_network = NeuralNetwork(env).to(device)
    target_network.load_state_dict(online_network.state_dict())
    optimizer = torch.optim.RMSprop(params=online_network.parameters(), lr=learning_rate)
    loss_fn = nn.SmoothL1Loss()
    replay = Memory(memory_capacity, batch_size)

    epsilon = 1.0
    steps = 0
    train_rewards = []
    train_epsilons = []
    train_losses = []
    train_causes = []

    if policy_name == "DQN":
        state, _ = env.reset(seed=cfg["seed"])
        for _ in range(memory_capacity):
            action = env.action_space.sample()

            new_state, reward, done, _, _ = env.step(action)

            replay.store_transition(state, action, reward, done, new_state)

            state = new_state

            if done:
                state, _ = env.reset()
    for episode in range(cfg["episodes"]):
        obs, _ = env.reset(seed=cfg["seed"] + episode)

        if policy_name == "DQN":
            ep_reward, ep_loss, epsilon, steps, cause = DQN(
                epsilon, online_network, target_network, loss_fn, optimizer, env, obs, steps,
                replay, gamma, frames, update_frequency
            )
            mean_loss = np.mean(ep_loss) if ep_loss else 0.0
            train_epsilons.append(epsilon)
            train_losses.append(mean_loss)
            print(f"Episode {episode + 1:4d} | reward: {ep_reward:8.2f} | loss: {mean_loss:.4f} | eps: {epsilon:.3f} | cause: {cause}")
        else:
            ep_reward = 0.0
            terminated = truncated = False
            policy = POLICIES[policy_name]
            while True:
                action = policy(obs)
                obs, reward, terminated, truncated, _ = env.step(action)
                ep_reward += reward
                if terminated or truncated:
                    break
            cause = get_end_event(obs, terminated, truncated)
            print(f"Episode {episode + 1:4d} | reward: {ep_reward:8.2f} | cause: {cause}")

        train_rewards.append(ep_reward)
        train_causes.append(cause)

    env.close()

    if policy_name == "DQN":
        model_path = cfg.get("model_path", "model.pth")
        torch.save(online_network.state_dict(), model_path)
        print(f"Model saved to {model_path}")

    return train_rewards

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    run(cfg, render=args.render)
