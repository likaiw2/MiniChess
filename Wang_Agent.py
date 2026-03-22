"""
PPO (Proximal Policy Optimization) Agent for MiniChess
Author: Likai Wang
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import os

# Check device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def preprocess_state(board, player, as_tensor=True):
    """
    Preprocess board state - create symmetric representation
    """
    state = board.flatten().astype(np.float32)
    processed = np.zeros_like(state)

    for i, piece in enumerate(state):
        if piece == 0:
            processed[i] = 0
        elif piece <= 6:  # Silver pieces (1-6)
            if player == -1:
                processed[i] = piece / 6.0
            else:
                processed[i] = -piece / 6.0
        else:  # Gold pieces (7-12)
            if player == 1:
                processed[i] = (piece - 6) / 6.0
            else:
                processed[i] = -(piece - 6) / 6.0

    if as_tensor:
        return torch.FloatTensor(processed).unsqueeze(0).to(device)
    else:
        return processed


class ActorCritic(nn.Module):
    """
    Actor-Critic Network for PPO
    Actor: outputs action probability distribution
    Critic: outputs state value V(s)
    """
    def __init__(self, input_size=25, hidden_size=256, output_size=625):
        super(ActorCritic, self).__init__()
        
        # Shared feature extraction layers
        self.shared = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

        # Actor head - outputs action probabilities
        self.actor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
        )

        # Critic head - outputs state value
        self.critic = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )
        
    def forward(self, x):
        shared_features = self.shared(x)
        return self.actor(shared_features), self.critic(shared_features)
    
    def get_action_probs(self, x, legal_mask):
        """Get probability distribution over legal actions"""
        shared_features = self.shared(x)
        logits = self.actor(shared_features)

        # Set logits of illegal actions to negative infinity
        masked_logits = logits + legal_mask
        probs = torch.softmax(masked_logits, dim=-1)
        return probs

    def get_value(self, x):
        """Get state value"""
        shared_features = self.shared(x)
        return self.critic(shared_features)


class RolloutBuffer:
    """
    PPO Experience Buffer
    Stores trajectory data for one episode
    """
    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []
        self.legal_masks = []
        
    def push(self, state, action, reward, done, log_prob, value, legal_mask):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.legal_masks.append(legal_mask)
        
    def clear(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []
        self.legal_masks = []
        
    def __len__(self):
        return len(self.states)


class PPOTrainer:
    """PPO Trainer"""
    def __init__(self, lr=3e-4, gamma=0.99, gae_lambda=0.95, 
                 clip_epsilon=0.2, entropy_coef=0.01, value_coef=0.5,
                 max_grad_norm=0.5, ppo_epochs=4, mini_batch_size=64):
        
        self.model = ActorCritic().to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.ppo_epochs = ppo_epochs
        self.mini_batch_size = mini_batch_size
        
        self.buffer = RolloutBuffer()
        
    def get_legal_mask(self, legal_moves, batch_size=1):
        """Create legal action mask"""
        mask = torch.full((batch_size, 625), float('-inf'), device=device)
        for move in legal_moves:
            mask[0, move] = 0
        return mask

    def select_action(self, board, legal_moves, player):
        """Select action"""
        state = preprocess_state(board, player)
        legal_mask = self.get_legal_mask(legal_moves)

        with torch.no_grad():
            probs = self.model.get_action_probs(state, legal_mask)
            value = self.model.get_value(state)

            dist = Categorical(probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)

        return action.item(), log_prob.item(), value.item(), legal_mask

    def compute_gae(self, rewards, values, dones, next_value):
        """Compute Generalized Advantage Estimation (GAE)"""
        advantages = []
        gae = 0

        values = values + [next_value]

        for t in reversed(range(len(rewards))):
            if dones[t]:
                delta = rewards[t] - values[t]
                gae = delta
            else:
                delta = rewards[t] + self.gamma * values[t + 1] - values[t]
                gae = delta + self.gamma * self.gae_lambda * gae
            advantages.insert(0, gae)

        returns = [adv + val for adv, val in zip(advantages, values[:-1])]
        return advantages, returns

    def train_step(self):
        """Execute one PPO training step"""
        if len(self.buffer) < self.mini_batch_size:
            return {}

        # Prepare data
        states = torch.FloatTensor(np.array(self.buffer.states)).to(device)
        actions = torch.LongTensor(self.buffer.actions).to(device)
        old_log_probs = torch.FloatTensor(self.buffer.log_probs).to(device)

        # Compute GAE
        advantages, returns = self.compute_gae(
            self.buffer.rewards,
            self.buffer.values,
            self.buffer.dones,
            0  # next_value is 0 (episode ended)
        )

        advantages = torch.FloatTensor(advantages).to(device)
        returns = torch.FloatTensor(returns).to(device)

        # Normalize advantage
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Rebuild legal_masks
        legal_masks = torch.stack(self.buffer.legal_masks).squeeze(1).to(device)

        total_loss = 0
        policy_losses = []
        value_losses = []
        entropy_losses = []

        # PPO update
        for _ in range(self.ppo_epochs):
            # Mini-batch training
            indices = np.random.permutation(len(self.buffer))

            for start in range(0, len(self.buffer), self.mini_batch_size):
                end = start + self.mini_batch_size
                batch_indices = indices[start:end]

                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                batch_legal_masks = legal_masks[batch_indices]

                # Get new action probabilities and values
                probs = self.model.get_action_probs(batch_states, batch_legal_masks)
                values = self.model.get_value(batch_states).squeeze()

                dist = Categorical(probs)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()

                # Compute ratio
                ratio = torch.exp(new_log_probs - batch_old_log_probs)

                # PPO clip loss
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = nn.MSELoss()(values, batch_returns)

                # Total loss
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_loss += loss.item()
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropy_losses.append(entropy.item())

        # Clear buffer
        self.buffer.clear()

        return {
            'total_loss': total_loss,
            'policy_loss': np.mean(policy_losses) if policy_losses else 0,
            'value_loss': np.mean(value_losses) if value_losses else 0,
            'entropy': np.mean(entropy_losses) if entropy_losses else 0
        }

    def save(self, path="ppo_model.pth"):
        torch.save({
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }, path)
        print(f"PPO Model saved to {path}")

    def load(self, path="ppo_model.pth"):
        if os.path.exists(path):
            checkpoint = torch.load(path, map_location=device, weights_only=True)
            self.model.load_state_dict(checkpoint['model'])
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            print(f"PPO Model loaded from {path}")


class Agent:
    """
    PPO Agent class for competition
    """
    def __init__(self, model_path="Wang_model.pth"):
        self.model = ActorCritic().to(device)
        self.model.eval()

        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=device, weights_only=True)
            self.model.load_state_dict(checkpoint['model'])
            print(f"PPO model loaded from {model_path}")
        else:
            print("Warning: No trained model found, using random initialization")

    def get_action(self, board, player):
        """Select action based on current board state"""
        legal_moves = self.get_legal_moves(board, player)

        if not legal_moves:
            return 0

        state = preprocess_state(board, player)
        legal_mask = torch.full((1, 625), float('-inf'), device=device)
        for move in legal_moves:
            legal_mask[0, move] = 0

        with torch.no_grad():
            probs = self.model.get_action_probs(state, legal_mask)
            action = probs.argmax().item()

        return action

    def get_legal_moves(self, board, player):
        """Get all legal moves"""
        from minichess_env import MiniChessEnv
        env = MiniChessEnv()
        env.board = board.copy()
        env.current_player = player
        return env.get_legal_moves()

