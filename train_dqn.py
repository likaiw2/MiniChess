"""
Training script for DQN Agent
Trains the agent through Self-Play (和自己对弈)
"""

import numpy as np
import torch
import copy
from minichess_env import MiniChessEnv
from agent_DQN import Agent as DQNAgent
from MiniChessRandomAgent import Agent as RandomAgent
import matplotlib.pyplot as plt
from tqdm import tqdm


def evaluate_piece_value(board):
    """
    Evaluate board position based on piece values
    Pawn=1, Knight=3, Bishop=3, Rook=5, Queen=9, King=0 (不计入材料)
    """
    piece_values = {
        1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0,  # Black pieces
        7: 1, 8: 3, 9: 3, 10: 5, 11: 9, 12: 0  # White pieces
    }

    score = 0
    for r in range(5):
        for c in range(5):
            piece = board[r, c]
            if piece != 0:
                value = piece_values[piece]
                if piece >= 7:  # White piece
                    score += value
                else:  # Black piece
                    score -= value
    return score


def train_episode(dqn_agent, opponent, env, dqn_player=1):
    """
    Train DQN agent for one episode
    
    Args:
        dqn_agent: DQN agent to train
        opponent: Opponent agent (e.g., random agent)
        env: MiniChess environment
        dqn_player: Which player is the DQN agent (1 or -1)
    
    Returns:
        winner: 1, -1, or 0 (draw)
        num_moves: Number of moves in the game
        total_loss: Total training loss
    """
    obs, _ = env.reset()
    agents = {dqn_player: dqn_agent, -dqn_player: opponent}
    player = 1
    max_turns = 100

    # Store experience for DQN agent
    prev_state = None
    prev_action = None
    prev_board_value = evaluate_piece_value(env.board)

    total_loss = 0
    loss_count = 0

    # 用于存储整局游戏的经验，之后根据结果调整reward
    episode_transitions = []

    for turn in range(max_turns):
        legal_moves = env.get_legal_moves()

        # Check if game is over
        if not legal_moves:
            winner = -player
            # 终局奖励要大！这是最重要的信号
            final_reward = 10.0 if winner == dqn_player else -10.0
            if prev_state is not None:
                dqn_agent.store_transition(prev_state, prev_action, final_reward, None, True)
            return winner, turn, total_loss / max(loss_count, 1)

        # Get action from current player
        try:
            action = agents[player].get_action(env.board.copy(), player)
        except Exception as e:
            winner = -player
            if prev_state is not None:
                dqn_agent.store_transition(prev_state, prev_action, -10.0, None, True)
            return winner, turn, total_loss / max(loss_count, 1)

        # Check if action is legal
        if action not in legal_moves:
            winner = -player
            if prev_state is not None:
                dqn_agent.store_transition(prev_state, prev_action, -10.0, None, True)
            return winner, turn, total_loss / max(loss_count, 1)

        # If DQN agent is acting, save state before move
        if player == dqn_player:
            current_state = dqn_agent.board_to_tensor(env.board, player)
            current_action = action

        # Execute move
        old_board = env.board.copy()
        env.step(action)

        # Calculate reward and store transition
        if prev_state is not None and player != dqn_player:
            # DQN agent just moved, now opponent moved
            current_board_value = evaluate_piece_value(env.board)

            # Reward based on material change (更大的scale)
            material_change = (current_board_value - prev_board_value) * dqn_player
            reward = material_change * 0.1  # 吃子奖励更明显

            next_state = dqn_agent.board_to_tensor(env.board, dqn_player)
            dqn_agent.store_transition(prev_state, prev_action, reward, next_state, False)

            # Train the network
            loss = dqn_agent.train_step()
            if loss is not None:
                total_loss += loss
                loss_count += 1

        # Update tracking variables
        if player == dqn_player:
            prev_state = current_state
            prev_action = current_action
            prev_board_value = evaluate_piece_value(env.board)

        player *= -1

    # Draw - max turns reached (平局给小惩罚，鼓励尽快赢)
    if prev_state is not None:
        dqn_agent.store_transition(prev_state, prev_action, -1.0, None, True)

    return 0, max_turns, total_loss / max(loss_count, 1)


def train(num_episodes=1000, save_interval=100, model_path="dqn_model.pth"):
    """
    Train DQN agent
    
    Args:
        num_episodes: Number of training episodes
        save_interval: Save model every N episodes
        model_path: Path to save model
    """
    print("=" * 60)
    print("Training DQN Agent for MiniChess")
    print("=" * 60)

    # Initialize agents
    dqn_agent = DQNAgent(
        learning_rate=0.0005,   # 提高学习率，加快学习
        gamma=0.99,
        epsilon=1.0,
        epsilon_decay=0.998,    # 更慢的decay，保持探索
        epsilon_min=0.05,       # 保持一些探索
        batch_size=64,          # 更大的batch更稳定
        buffer_size=50000,      # 更大的buffer
        target_update_freq=100,
        model_path=model_path
    )
    dqn_agent.set_training_mode(True)

    random_agent = RandomAgent()
    env = MiniChessEnv()

    # Training statistics
    wins = 0
    losses = 0
    draws = 0
    win_history = []
    loss_history = []
    epsilon_history = []

    print(f"\nAgent Statistics:")
    stats = dqn_agent.get_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    print()

    # Training loop with progress bar
    for episode in tqdm(range(1, num_episodes + 1), desc="Training"):
        # Alternate which player DQN agent plays as
        dqn_player = 1 if episode % 2 == 0 else -1

        winner, num_moves, avg_loss = train_episode(dqn_agent, random_agent, env, dqn_player)

        # Track results
        if winner == dqn_player:
            wins += 1
        elif winner == -dqn_player:
            losses += 1
        else:
            draws += 1

        # Decay exploration rate
        dqn_agent.decay_epsilon()

        # Record statistics
        if episode % 10 == 0:
            win_rate = wins / episode * 100
            win_history.append(win_rate)
            loss_history.append(avg_loss)
            epsilon_history.append(dqn_agent.epsilon)

        # Print progress
        if episode % 50 == 0:
            win_rate = wins / episode * 100
            print(f"\nEpisode {episode}/{num_episodes}")
            print(f"  W: {wins} L: {losses} D: {draws} | Win Rate: {win_rate:.1f}%")
            print(f"  Epsilon: {dqn_agent.epsilon:.4f} | Avg Loss: {avg_loss:.4f}")
            print(f"  Buffer: {len(dqn_agent.replay_buffer)} | Steps: {dqn_agent.steps}")

        # Save model periodically
        if episode % save_interval == 0:
            dqn_agent.save_model()
            print(f"  -> Model saved at episode {episode}")

    # Final save
    dqn_agent.save_model()

    # Print final statistics
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Total Episodes: {num_episodes}")
    print(f"Wins: {wins} ({wins/num_episodes*100:.1f}%)")
    print(f"Losses: {losses} ({losses/num_episodes*100:.1f}%)")
    print(f"Draws: {draws} ({draws/num_episodes*100:.1f}%)")
    print(f"Final Epsilon: {dqn_agent.epsilon:.4f}")
    print(f"Buffer Size: {len(dqn_agent.replay_buffer)}")
    print(f"Training Steps: {dqn_agent.steps}")

    # Plot training progress
    if win_history:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Win rate
        axes[0, 0].plot(range(10, num_episodes + 1, 10), win_history)
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Win Rate (%)')
        axes[0, 0].set_title('Win Rate Over Time')
        axes[0, 0].grid(True)

        # Loss
        axes[0, 1].plot(range(10, num_episodes + 1, 10), loss_history)
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Average Loss')
        axes[0, 1].set_title('Training Loss Over Time')
        axes[0, 1].grid(True)

        # Epsilon
        axes[1, 0].plot(range(10, num_episodes + 1, 10), epsilon_history)
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Epsilon')
        axes[1, 0].set_title('Exploration Rate Over Time')
        axes[1, 0].grid(True)

        # Cumulative wins
        cumulative_wins = [sum([1 for i in range(1, e+1) if (i <= wins * num_episodes / episode)])
                          for e in range(10, num_episodes + 1, 10)]
        axes[1, 1].plot(range(10, num_episodes + 1, 10), cumulative_wins)
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Cumulative Wins')
        axes[1, 1].set_title('Cumulative Wins Over Time')
        axes[1, 1].grid(True)

        plt.tight_layout()
        plt.savefig('dqn_training_progress.png', dpi=150)
        print(f"\nTraining progress plots saved to 'dqn_training_progress.png'")
        plt.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Train DQN agent for MiniChess')
    parser.add_argument('--episodes', type=int, default=1000,
                        help='Number of training episodes (default: 1000)')
    parser.add_argument('--save-interval', type=int, default=100,
                        help='Save model every N episodes (default: 100)')
    parser.add_argument('--model', type=str, default='dqn_model.pth',
                        help='Path to model file (default: dqn_model.pth)')

    args = parser.parse_args()

    train(num_episodes=args.episodes,
          save_interval=args.save_interval,
          model_path=args.model)

