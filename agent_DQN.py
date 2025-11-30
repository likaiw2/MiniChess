"""
DQN Agent for MiniChess
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import os

# 检查设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def preprocess_state(board, player, as_tensor=True):
    """
    预处理棋盘状态 - 共用函数
    创建对称表示：己方为正，敌方为负

    Input:
        board: 5x5 NumPy 数组，表示棋盘状态
        player: 1 (Gold) 或 -1 (Silver)
        as_tensor: 是否返回 PyTorch 张量（默认 True）
    Output:
        as_tensor=True: 1x25 的 PyTorch 张量
        as_tensor=False: 25 的 NumPy 数组
    """
    state = board.flatten().astype(np.float32)
    processed = np.zeros_like(state)

    for i, piece in enumerate(state):
        if piece == 0:
            processed[i] = 0  # 空格
        elif piece <= 6:  # Silver 棋子 (1-6)
            if player == -1:  # Silver 视角：己方
                processed[i] = piece / 6.0
            else:  # Gold 视角：敌方
                processed[i] = -piece / 6.0
        else:  # Gold 棋子 (7-12)
            if player == 1:  # Gold 视角：己方
                processed[i] = (piece - 6) / 6.0
            else:  # Silver 视角：敌方
                processed[i] = -(piece - 6) / 6.0

    if as_tensor:
        return torch.FloatTensor(processed).unsqueeze(0).to(device)
    else:
        return processed


class DQN(nn.Module):
    """
        Deep Q-Network for MiniChess
        Three hidden layers, each with 256 units and ReLU activation    
    """
    def __init__(self, input_size=25, hidden_size=256, output_size=625):
        super(DQN, self).__init__()
        # 输入: 5x5 棋盘展平 = 25
        # 输出: 625 个可能的动作
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )
    
    def forward(self, x):
        return self.network(x)


class ReplayBuffer:
    '''
        经验回放池
        使用 deque 实现， maxlen=capacity
        push: 添加经验
        sample: 随机采样 batch_size 个经验
        __len__: 返回当前经验数量
    '''
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states), np.array(actions), np.array(rewards),
                np.array(next_states), np.array(dones))
    
    def __len__(self):
        return len(self.buffer)


class DQNTrainer:
    """DQN 训练器 - 使用 Double DQN 和 Huber Loss"""
    def __init__(self, lr=5e-5, gamma=0.99, epsilon_start=1.0,
                 epsilon_end=0.05, epsilon_decay=0.9999, batch_size=128):
        self.policy_net = DQN().to(device)
        self.target_net = DQN().to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.memory = ReplayBuffer()

        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.update_target_every = 2000  # 增加更新间隔
        self.steps = 0

        # 使用 Huber Loss (Smooth L1) 更稳定
        self.loss_fn = nn.SmoothL1Loss()
    
    def select_action(self, board, legal_moves, player):
        '''
            Select an action using epsilon-greedy policy
            Input:
                board: 5x5 NumPy 数组，表示棋盘状态
                legal_moves: list of int, 合法动作
                player: 1 (Gold) 或 -1 (Silver)
            Output:
                action: int, 表示选择的动作
        '''
        # if explore, randomly select an action
        if random.random() < self.epsilon:
            return random.choice(legal_moves)
        
        # else, select the action with the highest Q value
        with torch.no_grad():
            state_tensor = preprocess_state(board, player)  # 调用共用函数
            q_values = self.policy_net(state_tensor)

            # 仅考虑合法动作
            mask = torch.full((625,), float('-inf'), device=device)
            for move in legal_moves:
                mask[move] = 0
            masked_q = q_values + mask
            return masked_q.argmax().item()

    def train_step(self):
        """执行一步训练 - 使用 Double DQN"""
        if len(self.memory) < self.batch_size:
            return 0

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        states = torch.FloatTensor(states).to(device)
        actions = torch.LongTensor(actions).to(device)
        rewards = torch.FloatTensor(rewards).to(device)
        next_states = torch.FloatTensor(next_states).to(device)
        dones = torch.FloatTensor(dones).to(device)

        # Reward clipping 防止 Q 值爆炸
        rewards = torch.clamp(rewards, -1.0, 1.0)

        # 计算当前 Q 值
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1))

        # Double DQN: 用 policy_net 选动作，用 target_net 估值
        with torch.no_grad():
            # 用 policy_net 选择最佳动作
            next_actions = self.policy_net(next_states).argmax(1, keepdim=True)
            # 用 target_net 计算该动作的 Q 值
            next_q = self.target_net(next_states).gather(1, next_actions).squeeze()
            target_q = rewards + (1 - dones) * self.gamma * next_q

        # 使用 Huber Loss
        loss = self.loss_fn(current_q.squeeze(), target_q)

        # 优化
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        # 更新 epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        # 定期更新目标网络
        self.steps += 1
        if self.steps % self.update_target_every == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        # Soft update
        τ = 0.005
        for target_param, policy_param in zip(
            self.target_net.parameters(), 
            self.policy_net.parameters()
        ):
            target_param.data.copy_(
                τ * policy_param.data + (1 - τ) * target_param.data
            )

        return loss.item()
    
    def save(self, path="dqn_model.pth"):
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps': self.steps
        }, path)
        print(f"Model saved to {path}")
    
    def load(self, path="dqn_model.pth"):
        if os.path.exists(path):
            checkpoint = torch.load(path, map_location=device)
            self.policy_net.load_state_dict(checkpoint['policy_net'])
            self.target_net.load_state_dict(checkpoint['target_net'])
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            self.epsilon = checkpoint['epsilon']
            self.steps = checkpoint['steps']
            print(f"Model loaded from {path}")


class Agent:
    """
    比赛用 Agent 类
    符合项目要求的接口
    """
    def __init__(self, model_path="dqn_model.pth"):
        self.model = DQN().to(device)
        self.model.eval()

        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=device)
            self.model.load_state_dict(checkpoint['policy_net'])
            print(f"DQN model loaded from {model_path}")
        else:
            print("Warning: No trained model found, using random initialization")

    def get_action(self, board, player):
        """
        根据当前棋盘状态选择动作

        Args:
            board: 5x5 NumPy 数组，表示棋盘状态
            player: 1 (Gold) 或 -1 (Silver)

        Returns:
            int: 合法动作 (0-624)
        """
        legal_moves = self.get_legal_moves(board, player)

        if not legal_moves:
            return 0  # 如果没有合法动作，返回0（会被判负）

        with torch.no_grad():
            # 预处理状态 - 调用共用函数
            state_tensor = preprocess_state(board, player)

            # 获取 Q 值
            q_values = self.model(state_tensor).squeeze()

            # 仅考虑合法动作
            mask = torch.full((625,), float('-inf'), device=device)
            for move in legal_moves:
                mask[move] = 0
            masked_q = q_values + mask

            return masked_q.argmax().item()

    def get_legal_moves(self, board, player):
        """获取所有合法动作"""
        from template.minichess_env import MiniChessEnv
        env = MiniChessEnv()
        env.board = board.copy()
        env.current_player = player
        return env.get_legal_moves()

