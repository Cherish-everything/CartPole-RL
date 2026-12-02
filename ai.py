import gymnasium as gym
import os
import random
import pygame
import numpy as np
import pickle

class CatchGameEnv(gym.Env):
    def __init__(self):
        self.action_space = gym.spaces.Discrete(3)
        self.observation_space = gym.spaces.Box(low=0, high=400, shape=(3,), dtype=np.float32)
        self.width = 400
        self.height = 400
        pygame.init()

        self.screen = pygame.display.set_mode((self.width, self.height))
        self.clock = pygame.time.Clock()

    def render(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()

        self.screen.fill((0, 0, 0))
        
        pygame.draw.rect(self.screen, (0, 0, 255), (self.player_x - 20, self.player_y, 40, 15))
        pygame.draw.circle(self.screen, (255, 0, 0), (int(self.object_x), int(self.object_y)), 10)

        pygame.display.flip()
        self.clock.tick(60)

    def reset(self, seed=None, options=None):
        self.player_x = self.width // 2
        self.player_y = self.height - 20
        self.object_x = random.randint(20, self.width - 20)
        self.object_y = 0
        
        observation = np.array([self.player_x, self.object_x, self.object_y], dtype=np.float32)
        return observation, {}

    def step(self, action):
        self.speed = 10
        self.gravity = 5
        
        # Player move logic
        if action == 0:
            self.player_x -= self.speed
        elif action == 2:
            self.player_x += self.speed
            
        # Clamping player inside window
        self.player_x = max(20, min(self.width - 20, self.player_x))

        # Object move logic
        self.object_y += self.gravity

        reward = 0.0
        terminated = False
        truncated = False

        # Object hits ground (Miss)
        if self.object_y >= self.height:
            reward = -1.0
            terminated = True

        # Object hits player (Catch)
        elif self.object_y >= self.player_y and abs(self.object_x - self.player_x) < 25:
            reward = 1.0
            terminated = True

        # Return all 3 values in observation
        observation = np.array([self.player_x, self.object_x, self.object_y], dtype=np.float32)
        return observation, reward, terminated, truncated, {}


# ==========================================================================================
# Training Script
# ==========================================================================================

env = CatchGameEnv()

# Load or initialize Q-table
if os.path.exists("catch_game_table.pkl"):
    with open("catch_game_table.pkl", "rb") as f:
        table = pickle.load(f)
    print("Loaded existing Q-table from file!")
else:
    table = {}
    print("Starting with a brand new Q-table!")

gamma = 0.95
alpha = 0.1
epsilon = 0.01

total_reward = 0.0

for episode in range(300):
    observation, info = env.reset()

    player_bin = round(observation[0], -1)
    obj_x_bin = round(observation[1], -1)
    obj_y_bin = round(observation[2], -2)

    terminated, truncated = False, False
    current_state_key = (player_bin, obj_x_bin, obj_y_bin)

    while not (terminated or truncated):
        env.render()
        
        if current_state_key not in table:
            table[current_state_key] = [0.0, 0.0, 0.0] 

        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            max_q = max(table[current_state_key])
            best_actions = [i for i, q in enumerate(table[current_state_key]) if q == max_q]
            action = random.choice(best_actions)

        observation, reward, terminated, truncated, info = env.step(action)
        
        # Bin next state values
        next_player_bin = round(observation[0], -1)
        next_obj_x_bin = round(observation[1], -1)
        next_obj_y_bin = round(observation[2], -2)
        next_state_key = (next_player_bin, next_obj_x_bin, next_obj_y_bin)

        if next_state_key not in table:
            table[next_state_key] = [0.0, 0.0, 0.0]

        # Q-learning update equation
        old_q = table[current_state_key][action]
        next_max_q = max(table[next_state_key])
        target = reward + (gamma * next_max_q)
        new_q = old_q + alpha * (target - old_q)
        
        table[current_state_key][action] = new_q
        current_state_key = next_state_key

    total_reward += reward
    print(f"Episode {episode + 1} finished, Score: {total_reward}")

with open("catch_game_table.pkl", "wb") as f:
    pickle.dump(table, f)
print("Q-table saved successfully to catch_game_table.pkl")

env.close()
print("Finished all episodes")