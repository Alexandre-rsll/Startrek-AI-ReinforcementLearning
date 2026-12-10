# Startrek

A reinforcement learning agent that learns to land a lunar module in the Gymnasium LunarLander-v3 simulator. Three value-based agents (DQN, Double DQN, Double DQN with prioritized replay) are implemented in PyTorch and compared, and the best one, Double DQN, scores **241.4 on average over 100 evaluation episodes**, above the 200 "solved" threshold.

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C)
![Gymnasium](https://img.shields.io/badge/Gymnasium-LunarLander--v3-0081A5)
![Eval score](https://img.shields.io/badge/Double%20DQN%20eval-241.4-brightgreen)

## The problem

A relay base on the Moon needs supply landings, but there is no pilot on board each module. The module has to learn to land by itself, from trial and error in a simulator.

The agent observes 8 values (position, velocity, angle, angular velocity, left and right leg contact) and chooses one of 4 actions: do nothing, fire the left engine, fire the main engine, fire the right engine. The environment gives a shaped reward: positive for a soft landing between the flags, negative for crashing or wasting fuel. An episode scoring 200 or more counts as a successful landing, and a mean of 200 over 100 episodes means the task is solved.

No landing rule is coded into the learning agents. They learn everything from the reward signal.

## Features

- **Two reference policies**: a random policy and a hand-written heuristic (tilt correction, then main engine when falling too fast).
- **DQN**: online and target networks, experience replay, epsilon-greedy exploration, Huber loss.
- **Double DQN**: the online network picks the next action and the target network evaluates it, which reduces Q-value overestimation.
- **Double DQN + PER**: prioritized experience replay on a sum tree, sampling transitions in proportion to their TD error, with importance-sampling weights.
- **Config-driven**: every run is described by a YAML file (algorithm, episodes, seed, learning rate, batch size, buffer size, target update period).
- **Training diagnostics**: reward with a rolling mean, episode length, epsilon decay, mean loss per episode, and a histogram of why episodes end (landed, crash, sleep, out of view).
- **Video recording**: an MP4 of the agent every N episodes during training, or live rendering in a window.
- **Greedy evaluation**: a trained model is replayed for 100 episodes without exploration, and the mean and standard deviation of the reward are reported.
- **Multi-seed runs**: train and evaluate the same config on several seeds, then export a CSV and a plot with 95% confidence intervals.

## Architecture

```mermaid
flowchart LR
    C[YAML config] --> T[train.py]
    T --> W[Warm-up: fill buffer with random transitions]
    W --> R[Replay buffer: uniform or sum tree PER]
    E[LunarLander-v3] -->|state, reward| A[Epsilon-greedy agent]
    A -->|action| E
    A -->|transition| R
    R -->|mini-batch| L[Loss: online Q vs target Q]
    L --> O[RMSprop]
    O --> N[Online network 8-64-64-4]
    N -->|copy every N steps| G[Target network]
    G --> L
    N --> M[.pth model, plots, videos]
    M --> V[eval.py: 100 greedy episodes]
    T --> S[multi_seed.py: N seeds, CSV + CI plot]
```

Each algorithm is one function that plays one episode and performs a gradient step after every environment step. `train.py` picks the function from the `policy` key of the config, runs the episodes, saves the weights and draws the plots. `eval.py` and `multi_seed.py` reuse the same network class and termination logic.

**Technical choices**

- **Small MLP (8-64-64-4).** The state is a vector of 8 values, so a two-layer network with ReLU is enough to approximate the Q-function, and it trains on CPU.
- **Target network with hard updates.** The target network is a frozen copy of the online network, synced every `update_frequency` gradient steps. It keeps the regression target stable while the online network moves.
- **Double DQN.** Plain DQN takes the max over its own noisy estimates and tends to overestimate. Separating action selection (online network) from evaluation (target network) gave the best and most stable score in our runs.
- **Prioritized replay on a sum tree.** Sampling by priority costs O(log n) per transition with a sum tree, instead of O(n) with a flat list. Priorities follow `(|TD error| + 1e-5)^0.6`, and the importance-sampling exponent beta grows from 0.4 to 1 over 50,000 samples to correct the bias.
- **Huber loss and RMSprop.** The Huber (smooth L1) loss limits the effect of large TD errors early in training. Epsilon decays by a factor of 0.99995 per step, down to 0.01.
- **Buffer warm-up.** Before the first episode, the replay buffer is filled with random transitions so the first mini-batches are not drawn from a handful of samples.

## Tech stack

| Component | Technology | Role |
|---|---|---|
| Language | Python 3.11+ | All scripts |
| Deep learning | PyTorch | Q-networks, loss, RMSprop, CPU or CUDA |
| Environment | Gymnasium (LunarLander-v3, Box2D) | Physics simulation and reward |
| Video | Gymnasium `RecordVideo`, MoviePy | MP4 recording of training episodes |
| Numerics | NumPy | Sum tree, statistics, confidence intervals |
| Plots | Matplotlib | Training curves, termination causes, multi-seed results |
| Config | PyYAML | Run configurations |

## Installation

Requirements: Python 3.11 or newer, `pip`, and the `swig` tool needed to build Box2D. `requirements.txt` is a full freeze from a Linux machine with CUDA (it pins `nvidia-*` and `triton` packages), so it installs as is on Linux only.

1. Clone the repository and create a virtual environment.

```bash
git clone <repo-url> startrek && cd startrek
python3 -m venv venv
source venv/bin/activate
```

2. Install the dependencies. On Linux, use the frozen file. On other systems, install the direct dependencies only.

```bash
pip install -r requirements.txt                                        # Linux
pip install "gymnasium[box2d]" torch numpy matplotlib pyyaml           # other systems
```

3. Install MoviePy. Training records videos through Gymnasium's `RecordVideo`, which requires it, and it is not in `requirements.txt`.

```bash
pip install moviepy
```

## Usage

### Quick start

No trained model is shipped. Train a Double DQN agent (500 episodes) and evaluate it:

```bash
mkdir -p runs
python3 train.py --config configs/double_dqn.yaml
python3 eval.py --config configs/double_dqn.yaml
```

Training prints one line per episode (reward, mean loss, epsilon, termination cause) and saves the model, plots and videos under `runs/`:

```
Videos will be saved to runs/double_dqn_videos/ every 100 episodes
Episode    1 | reward: ... | loss: ... | eps: ... | cause: ...
...
Model saved to runs/double_dqn.pth
Plots saved to runs/double_dqn_training.png and runs/double_dqn_causes.png
```

Evaluation plays 100 greedy episodes and ends with a summary line such as `Mean reward over 100 episodes: 241.42 +/- 52.89`.

### Commands

| Command | Description |
|---|---|
| `python3 train.py --config FILE` | Train the agent described by the config, save `model_path`, plots and videos |
| `python3 train.py --config FILE --render` | Same, with a live window instead of video recording (slower) |
| `python3 train.py --config FILE --video-interval N` | Record a video every N episodes (default 100, overrides the config) |
| `python3 eval.py --config FILE` | Load `model_path` and play 100 greedy episodes, seeds `seed` to `seed + 99` |
| `python3 eval.py --config FILE --render` | Same, with a live window |
| `python3 multi_seed.py --config FILE --seeds N` | Train and evaluate on seeds 0 to N-1 (default 5), write `<model>_multiseed.csv` and `.png` |
| `./repro.sh` | Run the baselines, train and evaluate DQN and Double DQN, then the multi-seed run of Double DQN + PER (see Known limitations) |

`baseline.py` is an identical copy of `train.py`. It is kept because `eval.py`, `multi_seed.py` and `repro.sh` import or call it under that name.

## Configuration

Each run is a YAML file in `configs/`:

| File | Agent |
|---|---|
| `baseline_random.yaml` | Random actions |
| `baseline_heuristic.yaml` | Hand-written heuristic |
| `dqn.yaml` | DQN |
| `double_dqn.yaml` | Double DQN |
| `double_dqn_per.yaml` | Double DQN + prioritized replay |

Keys:

| Key | Value in the provided configs | Description |
|---|---|---|
| `policy` | `random`, `heuristic`, `DQN`, `DoubleDQN`, `DoubleDQNPER` | Algorithm to run |
| `episodes` | `500` (`200` for the baselines) | Number of training episodes |
| `seed` | `0` | Episode `i` is reset with seed `seed + i` |
| `learning_rate` | `0.0005` | RMSprop learning rate |
| `gamma` | `0.99` | Discount factor |
| `batch_size` | `32` (`64` for PER) | Mini-batch size |
| `memory_capacity` | `10000` | Replay buffer size, also the number of warm-up transitions |
| `frames` | `1000` | Maximum steps per episode |
| `update_frequency` | `1000` | Gradient steps between two target network syncs |
| `model_path` | `runs/<agent>.pth` | Where weights are saved; plots and videos use the same prefix |

Exploration settings (epsilon from 1.0, decay 0.99995 per step, floor 0.01) and PER settings (alpha 0.6, beta 0.4 to 1) are set in the code.

## Results

Each agent was trained for 500 episodes with seed 0, then evaluated for 100 greedy episodes. Numbers come from the project report ([`report.pdf`](report.pdf)).

| Agent | Eval mean reward | Eval std | Landing rate during training | Solved (mean >= 200) |
|---|---|---|---|---|
| DQN | 195.10 | 87.23 | 55.6% | No, close |
| **Double DQN** | **241.42** | **52.89** | 62.8% | Yes |
| Double DQN + PER | 225.59 | 68.01 | 67.8% | Yes |

- **Double DQN** is the best final model: highest mean and lowest variance.
- **Double DQN + PER** lands most often during training, but its greedy policy is less stable at evaluation. Prioritizing rare high-error transitions may make it focus on specific situations rather than general behavior.
- **DQN** clearly learns, but finishes just under the threshold with a high variance: many landings, still a significant share of crashes and time-outs.

`multi_seed.py` runs the same comparison over 5 seeds. The report labels its multi-seed and ablation tables as preliminary, so they are not reproduced here.

## Project structure

```
train.py              # agents (random, heuristic, DQN, Double DQN, PER), training loop, plots
baseline.py           # identical copy of train.py, imported by eval.py and multi_seed.py
eval.py               # greedy evaluation over 100 episodes
multi_seed.py         # training + evaluation over N seeds, CSV and 95% CI plot
configs/              # one YAML file per agent
repro.sh              # runs every experiment in sequence
requirements.txt      # frozen dependencies (Linux, CUDA)
report.pdf            # results report
runs/                 # created at run time: .pth models, plots, videos, CSV
```

## Known limitations

- The baseline configs do not run: `run()` reads `learning_rate`, `gamma` and the other DQN keys unconditionally, so `baseline_random.yaml` and `baseline_heuristic.yaml` stop with a `KeyError`, and `repro.sh` (which uses `set -e`) stops at its first step.
- Evaluation is not on held-out episodes: `eval.py` uses seeds `seed` to `seed + 99`, which are also the seeds of the first 100 training episodes.
- The main comparison relies on one training run per agent. RL results vary a lot between seeds, so differences of a few points between agents are not conclusive until the multi-seed runs are completed.
- Exploration and PER hyperparameters are hard-coded, and the network size is fixed, so they cannot be tuned from the config.
- `requirements.txt` is a machine-specific freeze (CUDA packages, Jupyter, TensorBoard) and does not list MoviePy, which training needs.

## Documentation

The [results report](report.pdf) describes the experimental setup, the training curves and termination causes of each agent, and the comparison between the three algorithms.

## My role

Built in 3 weeks at Epitech (module G-AIA-401), graded A. I worked across the entire codebase and master every technical part of the project:

- **Value-based RL**: Q-learning targets, DQN, Double DQN, target networks, discount factor, epsilon-greedy exploration with decay.
- **Experience replay**: uniform replay buffer with warm-up, prioritized replay on a sum tree with importance-sampling correction.
- **Deep learning with PyTorch**: MLP Q-network, Huber loss, RMSprop, CPU and CUDA device handling, model saving and loading.
- **Environment**: Gymnasium LunarLander-v3, state and action spaces, reward shaping, termination analysis, video recording.
- **Baselines**: random policy and a hand-written heuristic controller.
- **Evaluation methodology**: greedy evaluation, multi-seed training, 95% confidence intervals, comparison of algorithms.
- **Tooling**: YAML-driven experiments, Matplotlib diagnostics, a reproduction script.

### Team

Team of 3 at Epitech.
