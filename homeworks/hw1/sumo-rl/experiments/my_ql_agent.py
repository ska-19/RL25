import numpy as np


class MyQLAgent:
    def __init__(self, starting_state, state_space, action_space, alpha=0.1, gamma=0.99, epsilon=0.5, epsilon_decay=0.9999, min_epsilon=0.01):
        self.state = starting_state
        self.action_space = action_space
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.q_table = {}
        self.action = None

    def act(self):
        if self.state not in self.q_table:
            self.q_table[self.state] = np.zeros(self.action_space.n)

        if np.random.rand() < self.epsilon:
            self.action = self.action_space.sample()
        else:
            self.action = np.argmax(self.q_table[self.state])

        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
        return self.action

    def learn(self, next_state, reward, done):
        if next_state not in self.q_table:
            self.q_table[next_state] = np.zeros(self.action_space.n)

        td_target = reward + (0 if done else self.gamma * np.max(self.q_table[next_state]))
        self.q_table[self.state][self.action] += self.alpha * (td_target - self.q_table[self.state][self.action])
        self.state = next_state
