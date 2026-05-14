# Start Trek

## Introduction

You are part of one of the first teams exploring our solar system.

Destination: Mars.

However, to carry humans safely across space, we must first set up a relay base with resources on the Moon.

While the long-term objective is to be able to launch manned missions, we can’t afford to put a pilot in every lunar module just yet.

Thus, you will have to train the module to land by itself.

Your role is to train a module in a simulator to do just that.

---

## Description

Start Trek is a reinforcement learning project based on the **Lunar Lander** environment from Gymnasium.

The goal is to train an autonomous agent able to control a lunar module and make it land safely.

The project uses Python, Gymnasium and PyTorch.

---

## Requirements

Before launching the project, make sure you have:

- Python 3
- pip
- virtualenv

---

## Installation

Create a virtual environment:

```bash
python3 -m venv venv
```

Activate the virtual environment:

```bash
source venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

If there is a problem with Box2D, you can install the dependencies manually:

```bash
pip install gymnasium[box2d] torch numpy matplotlib pyyaml pygame
```

---

## Launch the Training

Before training, create the folder used to save the model:

```bash
mkdir -p runs
```

Then launch the training:

```bash
python3 baseline.py --config configs/dqn.yaml
```

The trained model will be saved in:

```bash
runs/dqn.pth
```

---

## Launch the Training with Rendering

To see the environment while the agent is training:

```bash
python3 baseline.py --config configs/dqn.yaml --render
```

Rendering can make the training slower.

---

## Launch the Evaluation

After training, you can evaluate the saved model with:

```bash
python3 eval.py --config configs/dqn.yaml
```

---

## Launch the Evaluation with Rendering

To see the trained agent in the environment:

```bash
python3 eval.py --config configs/dqn.yaml --render
```

---

## Configuration

The main configuration file is:

```bash
configs/dqn.yaml
```

It contains the training parameters such as:

- number of episodes
- seed
- learning rate
- batch size
- model path

You can modify this file to change the training setup.

---
