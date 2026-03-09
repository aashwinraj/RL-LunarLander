# RL-LunarLander



https://github.com/user-attachments/assets/485277a0-e7e4-49f2-a561-8c3d937f37f7



<img width="1611" height="632" alt="image" src="https://github.com/user-attachments/assets/4c9e4a59-f8e6-4231-aba7-c451e6cedf40" />

This project implements Proximal Policy Optimization (PPO) from scratch using PyTorch to solve the LunarLander-v3 environment from OpenAI Gymnasium.

The objective of the agent is to learn a policy that safely lands the spacecraft between the landing flags using reinforcement learning.

The implementation includes:

Actor-Critic architecture

Clipped PPO objective

Advantage estimation

Training and evaluation scripts

Reward and loss visualization

The model was trained for approximately 1 million environment steps.

Environment

Environment: LunarLander-v3

Framework: PyTorch

RL Algorithm: Proximal Policy Optimization (PPO)

Observation Space: 8 continuous state variables

Action Space: 4 discrete actions

State variables include:

Lander position (x, y)

Velocity (x, y)

Angle and angular velocity

Left leg contact

Right leg contact

Available actions:

Do nothing

Fire left orientation engine

Fire main engine

Fire right orientation engine
