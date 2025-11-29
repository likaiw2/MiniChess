# Deep Q-Network (DQN) Agent for MiniChess
import numpy as np
import random
import pickle
import os
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


class DQNNetwork(nn.Module):
    """
    Deep Q-Network for MiniChess
    Input: 5x5x13 board representation (one-hot encoded)
    Output: Q-values for all 625 possible actions
    """
    def __init__(self):
        super(DQNNetwork, self).__init__()

        # Convolutional layers (不用BatchNorm，DQN中BN会导致不稳定)
        self.conv1 = nn.Conv2d(13, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 128, kernel_size=3, padding=1)

        # Fully connected layers (不用Dropout，会影响Q值估计)
        self.fc1 = nn.Linear(128 * 5 * 5, 512)
        self.fc2 = nn.Linear(512, 256)

        # Output layer: Q-value for each action
        self.fc3 = nn.Linear(256, 625)

        # 权重初始化
        self._init_weights()

    def _init_weights(self):
        """使用正交初始化，有助于稳定训练"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Forward pass
        Args:
            x: (batch_size, 13, 5, 5) tensor
        Returns:
            Q-values: (batch_size, 625) tensor
        """
        # Convolutional layers with ReLU
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        # Flatten
        x = x.view(x.size(0), -1)

        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))

        # Output Q-values
        q_values = self.fc3(x)

        return q_values


class ReplayBuffer:
    """Experience Replay Buffer"""
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """Add experience to buffer"""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        """Sample a batch of experiences"""
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return states, actions, rewards, next_states, dones
    
    def __len__(self):
        return len(self.buffer)


class Agent:
    def __init__(self,
                 learning_rate=0.0001,
                 gamma=0.99,
                 epsilon=1.0,
                 epsilon_decay=0.995,
                 epsilon_min=0.01,
                 batch_size=64,
                 buffer_size=10000,
                 target_update_freq=100,
                 model_path="dqn_model.pth"):
        """
        DQN Agent for MiniChess
        
        Args:
            learning_rate: Learning rate for optimizer
            gamma: Discount factor
            epsilon: Initial exploration rate
            epsilon_decay: Epsilon decay rate
            epsilon_min: Minimum epsilon
            batch_size: Batch size for training
            buffer_size: Replay buffer size
            target_update_freq: Frequency to update target network
            model_path: Path to save/load model
        """
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.model_path = model_path
        
        # Device configuration
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Networks
        self.policy_net = DQNNetwork().to(self.device)
        self.target_net = DQNNetwork().to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # Optimizer - Adam通常更稳定
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)

        # 软更新参数
        self.tau = 0.005
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(buffer_size)
        
        # Training mode
        self.training = True
        self.steps = 0

        # Load existing model if available
        self.load_model()

    def board_to_tensor(self, board, player):
        """
        Convert board to one-hot encoded tensor

        Args:
            board: 5x5 numpy array
            player: 1 (gold) or -1 (silver)

        Returns:
            tensor: (13, 5, 5) tensor
        """
        # Normalize board from player's perspective
        if player == -1:
            # Flip board and swap piece colors
            board = np.flip(board, axis=0).copy()
            for i in range(5):
                for j in range(5):
                    piece = board[i, j]
                    if 1 <= piece <= 6:
                        board[i, j] = piece + 6
                    elif 7 <= piece <= 12:
                        board[i, j] = piece - 6

        # One-hot encode: 13 channels (empty + 12 pieces)
        one_hot = np.zeros((13, 5, 5), dtype=np.float32)
        for i in range(5):
            for j in range(5):
                piece = int(board[i, j])
                one_hot[piece, i, j] = 1.0

        return torch.FloatTensor(one_hot).to(self.device)

    def get_action(self, board, player):
        """
        Select action using epsilon-greedy policy

        Args:
            board: 5x5 numpy array
            player: 1 (gold) or -1 (silver)

        Returns:
            action: int in [0, 624]
        """
        legal_moves = self.get_legal_moves(board, player)

        if not legal_moves:
            raise ValueError("No legal moves available")

        # Epsilon-greedy
        if self.training and random.random() < self.epsilon:
            # Explore: random action
            return random.choice(legal_moves)
        else:
            # Exploit: choose best action from network
            state = self.board_to_tensor(board, player).unsqueeze(0)

            with torch.no_grad():
                q_values = self.policy_net(state).cpu().numpy()[0]

            # Mask illegal moves
            legal_q_values = [(action, q_values[action]) for action in legal_moves]
            best_action = max(legal_q_values, key=lambda x: x[1])[0]

            return best_action

    def get_legal_moves(self, board, player):
        """Get list of legal moves for current board state"""
        from minichess_env import MiniChessEnv
        env = MiniChessEnv()
        env.board = board.copy()
        env.current_player = player
        return env.get_legal_moves()

    def store_transition(self, state, action, reward, next_state, done):
        """Store transition in replay buffer"""
        self.replay_buffer.push(state, action, reward, next_state, done)

    def train_step(self):
        """
        Perform one training step (sample batch and update network)

        Returns:
            loss: Training loss (None if buffer too small)
        """
        if len(self.replay_buffer) < self.batch_size:
            return None

        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        # Convert to tensors
        states = torch.stack(states)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        # Create mask for non-final states (before filtering)
        non_final_mask = torch.tensor([s is not None for s in next_states],
                                     device=self.device, dtype=torch.bool)
        non_final_next_states = torch.stack([s for s in next_states if s is not None])

        # Current Q-values
        current_q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Next Q-values using Double DQN (policy选动作，target评估)
        with torch.no_grad():
            next_q_values = torch.zeros(self.batch_size, device=self.device)
            if len(non_final_next_states) > 0:
                # Double DQN: 用policy网络选最佳动作
                self.policy_net.eval()  # 临时切换到eval模式保持一致性
                next_actions = self.policy_net(non_final_next_states).argmax(1)
                self.policy_net.train()
                # 用target网络评估该动作的Q值
                next_q_values[non_final_mask] = self.target_net(non_final_next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)

        # Expected Q-values (目标值裁剪，但不影响梯度)
        expected_q_values = rewards + (self.gamma * next_q_values * (1 - dones))
        expected_q_values = torch.clamp(expected_q_values, -10, 10)

        # 使用Huber Loss (Smooth L1)，对异常值更鲁棒
        loss = F.smooth_l1_loss(current_q_values, expected_q_values)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)  # 正常的梯度裁剪
        self.optimizer.step()

        # 软更新target network (每步都小幅更新，更稳定)
        self.steps += 1
        for target_param, policy_param in zip(self.target_net.parameters(), self.policy_net.parameters()):
            target_param.data.copy_(self.tau * policy_param.data + (1 - self.tau) * target_param.data)

        return loss.item()

    def decay_epsilon(self):
        """Decay exploration rate"""
        if self.training:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def set_training_mode(self, training=True):
        """Set training mode"""
        self.training = training
        if training:
            self.policy_net.train()
        else:
            self.policy_net.eval()
            self.epsilon = 0  # No exploration during evaluation

    def save_model(self, path=None):
        """Save model to file"""
        if path is None:
            path = self.model_path

        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps': self.steps,
        }, path)
        print(f"Model saved to {path}")

    def load_model(self, path=None):
        """Load model from file"""
        if path is None:
            path = self.model_path

        if os.path.exists(path):
            checkpoint = torch.load(path, map_location=self.device)
            self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
            self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.steps = checkpoint.get('steps', 0)
            # Optionally restore epsilon
            # self.epsilon = checkpoint.get('epsilon', self.epsilon)
            print(f"Model loaded from {path}")
        else:
            print(f"No model found at {path}, starting fresh")

    def get_stats(self):
        """Get statistics about the agent"""
        return {
            'epsilon': self.epsilon,
            'steps': self.steps,
            'buffer_size': len(self.replay_buffer),
            'device': str(self.device),
            'parameters': sum(p.numel() for p in self.policy_net.parameters())
        }

