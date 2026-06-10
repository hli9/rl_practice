import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.distributions as distributions
import numpy as np
import gymnasium as gym

env = gym.make("CartPole-v1", render_mode="human") # Creating an instance of the environment.
SEED = 1111 
env.reset(seed=SEED) # Initializing the same environment from run.
np.random.seed(SEED)
torch.manual_seed(SEED)

np.random.seed(SEED)
torch.manual_seed(SEED)

class PolicyNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout):
        """Constructor method of the policy network for CartPole-v1."""
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)  # Transforms input data from input_dim to hidden_dim.
        self.layer2 = nn.Linear(hidden_dim, output_dim) # Transforms input data from hidden_dim to output_dim.
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        """Defines forward pass of a network; input data flowing through the layers to produce an output."""
        x = self.layer1(x)  # Passes the input x through the first layer.
        x = self.dropout(x) # Applies dropout to the output of the first layer. Prevents overfitting.
        x = F.relu(x)       # Non-linearity; negative values become 0, postive values remain.
        x = self.layer2(x)  # Passes the result to hte second layer to produce final output.
        return x
    
def calculate_stepwise_returns(rewards, discount_factor):
    """
    Evaluates how good each individual action taken was, if given the rewards.

    Args:
        rewards: [1, 1, 1, 1, 0] means CartPole survived 4 steps then fell.
        discount factor: 0 means immediate reward is more important, 1 means future rewards are just as important as immediate ones.

    Returns: Standardized discounted returns.
    """
    returns = []
    R = 0
    for r in reversed(rewards):
        R = r + R * discount_factor # Monte-Carlo recusive return calculation.
        returns.insert(0, R) # Stores rewards. e.g. [3.9404, 2.9701, 1.99, 1.0, 0].
    returns = torch.tensor(returns)
    normalized_returns = (returns - returns.mean()) / returns.std() # Normalization centers returns at 0. Positive = better than average, negative = worse than average.
    return normalized_returns

def forward_pass(env, policy, discount_factor):
    """
    Runs the agent based on the current policy until it reaches a terminal state, and then collects the stepwise rewards and action probabilities.

    Args:
        env: the environment.
        policy: the policy.
        discount factor: 0 means immediate reward is more important, 1 means future rewards are just as important as immediate ones.

    Returns: 
    """
    log_prob_actions = []
    rewards = []
    done = False
    episode_return = 0
    policy.train() # Sets the policy network to training mode, which enables dropout and other training-specific behaviors.
    observation, info = env.reset() # Starts a new episode and returns the initial observation and info.
    while not done:
        observation = torch.FloatTensor(observation).unsqueeze(0) # Converts the observation to a PyTorch tensor and adds a batch dimension (unsqueeze(0)).
        action_pred = policy(observation) # Predicts the action probabilities using the policy network.
        action_prob = F.softmax(action_pred, dim = -1) # Converts the predicted action values into probabilities using the softmax function. 
        dist = distributions.Categorical(action_prob)
        action = dist.sample()
        log_prob_action = dist.log_prob(action)
        observation, reward, terminated, truncated, info = env.step(action.item())
        done = terminated or truncated
        log_prob_actions.append(log_prob_action)
        rewards.append(reward)
        episode_return += reward
    log_prob_actions = torch.cat(log_prob_actions)
    stepwise_returns = calculate_stepwise_returns(rewards, discount_factor)
    return episode_return, stepwise_returns, log_prob_actions

def calculate_loss(stepwise_returns, log_prob_actions):
    loss = -(stepwise_returns * log_prob_actions).sum()
    return loss

def update_policy(stepwise_returns, log_prob_actions, optimizer):
    stepwise_returns = stepwise_returns.detach()
    loss = calculate_loss(stepwise_returns, log_prob_actions)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()

def main(): 
    MAX_EPOCHS = 500
    DISCOUNT_FACTOR = 0.99
    N_TRIALS = 25
    REWARD_THRESHOLD = 475
    PRINT_INTERVAL = 10
    INPUT_DIM = env.observation_space.shape[0]
    HIDDEN_DIM = 128
    OUTPUT_DIM = env.action_space.n
    DROPOUT = 0.5
    episode_returns = []
    policy = PolicyNetwork(INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM, DROPOUT)
    LEARNING_RATE = 0.01
    optimizer = optim.Adam(policy.parameters(), lr = LEARNING_RATE)
    for episode in range(1, MAX_EPOCHS+1):
        episode_return, stepwise_returns, log_prob_actions = forward_pass(env, policy, DISCOUNT_FACTOR)
        _ = update_policy(stepwise_returns, log_prob_actions, optimizer)
        episode_returns.append(episode_return)
        mean_episode_return = np.mean(episode_returns[-N_TRIALS:])
        if episode % PRINT_INTERVAL == 0:
            print(f'| Episode: {episode:3} | Mean Rewards: {mean_episode_return:5.1f} |')
        if mean_episode_return >= REWARD_THRESHOLD:
            print(f'Reached reward threshold in {episode} episodes')
            break

main()


