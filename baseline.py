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

POLICIES = {
    "random": random_policy,
    "heuristic": heuristic_policy,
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
