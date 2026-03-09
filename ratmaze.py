import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
maze = np.array([
    [0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    [1, 1, 1, 0, 1, 0, 1, 1, 0, 1],
    [1, 0, 0, 0, 0, 0, 1, 0, 0, 1],
    [1, 0, 1, 1, 1, 1, 1, 0, 1, 1],
    [1, 0, 1, 0, 0, 0, 0, 0, 1, 1],
    [1, 0, 1, 0, 1, 1, 1, 0, 1, 1],
    [1, 0, 1, 0, 1, 0, 0, 0, 1, 1],
    [1, 0, 1, 0, 1, 0, 1, 0, 0, 1],
    [1, 1, 1, 0, 1, 1, 1, 1, 0, 0]
])

start = (0, 0)
goal = (9, 9)
num_episodes = 5000
alpha = 0.1
gamma = 0.9
epsilon = 0.5

reward_fire = -10
reward_goal = 50
reward_step = -1

actions = [(0, -1), (0, 1), (-1, 0), (1, 0)]

Q = np.zeros(maze.shape + (len(actions),))
def is_valid(pos):
    r, c = pos
    if r < 0 or r >= maze.shape[0]:
        return False
    if c < 0 or c >= maze.shape[1]:
        return False
    if maze[r, c] == 1:
        return False
    return True
def choose_action(state):
    if np.random.random()<epsilon:
        return np.random.randint(len(actions))
    else:
        return np.argmax(Q[state])
rewards_all_episodes=[]
wins=0
for epi in range(num_episodes):
    state=start
    total_rewards=0
    done=False
    while not done:
        action_idx=choose_action(state)
        action=actions[action_idx]
        next_state=(state[0]+action[0],state[1]+action[1])
        if not is_valid(next_state):
            reward=reward_fire
            done=True
        elif next_state==goal:
            wins+=1
            reward=reward_goal
            done=True
        else:
            reward=reward_step
        qsa = Q[state[0]][state[1]][action_idx]
        next_max=np.max(Q[next_state])if is_valid(next_state) else 0
        qsa=qsa+alpha*(reward+(gamma*next_max)-qsa)
        Q[state][action_idx]=qsa
        state=next_state
        total_rewards+=reward
    global epsilon
    epsilon = max(0.01, epsilon * 0.995)
    rewards_all_episodes.append(total_rewards)
def optimal_path():
    path=[start]
    limit=200
    visited=set()
    state=start
    for _ in range(limit):
        if state==goal:
            break
        visited.add(state)
        best_action=None
        best_value=-float('inf')
        for idx,move in enumerate(actions):
            next_state=(state[0]+move[0],state[1]+move[1])
            if is_valid(next_state) and next_state not in visited:
                if Q[state][idx]>best_value:
                    best_value=Q[state][idx]
                    best_action=idx
        
        if best_action==None:
            break
        move=actions[best_action]
        state=(state[0]+move[0],state[1]+move[1])
        path.append(state)
    return path
x=optimal_path()
def plot_maze_with_path(path):
    cmap = ListedColormap(['#eef8ea', '#a8c79c'])

    plt.figure(figsize=(8, 8))
    plt.imshow(maze, cmap=cmap)

    plt.scatter(start[1], start[0], marker='o', color='#81c784', edgecolors='black',
                s=200, label='Start (Robot)', zorder=5)
    plt.scatter(goal[1], goal[0], marker='*', color='#388e3c', edgecolors='black',
                s=300, label='Goal (Diamond)', zorder=5)

    rows, cols = zip(*path)
    plt.plot(cols, rows, color='#60b37a', linewidth=4,
             label='Learned Path', zorder=4)

    plt.title('Reinforcement Learning: Rat Navigation')
    plt.gca().invert_yaxis()
    plt.xticks(range(maze.shape[1]))
    plt.yticks(range(maze.shape[0]))
    plt.grid(True, alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.show()


plot_maze_with_path(x)