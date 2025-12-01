"""
PPO Training Script for MiniChess
"""
import numpy as np
import random
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'template'))

from template.minichess_env import MiniChessEnv
from agent_PPO import PPOTrainer, device, preprocess_state
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def get_piece_value(piece):
    """获取棋子的价值"""
    piece_values = {
        1: 1, 7: 1,      # Pawn
        2: 3, 8: 3,      # Knight
        3: 3, 9: 3,      # Bishop
        4: 5, 10: 5,     # Rook
        5: 9, 11: 9,     # Queen
        6: 100, 12: 100  # King
    }
    return piece_values.get(piece, 0)


def evaluate_board(board, player):
    """评估棋盘局面"""
    my_value = 0
    enemy_value = 0

    for piece in board.flatten():
        if piece == 0:
            continue
        value = get_piece_value(piece)

        if piece <= 6:  # Silver 棋子
            if player == -1:
                my_value += value
            else:
                enemy_value += value
        else:  # Gold 棋子
            if player == 1:
                my_value += value
            else:
                enemy_value += value

    max_value = 121
    score = (my_value - enemy_value) / max_value
    return score


def get_reward(env, done, winner, player, prev_board=None, curr_board=None):
    """计算奖励"""
    if done:
        if winner == player:
            return 1.0
        elif winner == -player:
            return -1.0
        else:
            return 0.0

    if prev_board is not None and curr_board is not None:
        prev_score = evaluate_board(prev_board, player)
        curr_score = evaluate_board(curr_board, player)
        delta = (curr_score - prev_score) * 0.05
        return max(-0.05, min(0.05, delta))

    return 0.0


def check_game_over(env):
    """检查游戏是否结束"""
    legal_moves = env.get_legal_moves()
    if not legal_moves:
        return True, -env.current_player
    
    gold_king = np.any(env.board == 12)
    silver_king = np.any(env.board == 6)
    
    if not gold_king:
        return True, -1
    if not silver_king:
        return True, 1
    
    return False, 0


def evaluate_vs_random(trainer, num_games=50, verbose=True):
    """评估 PPO vs Random 的胜率"""
    env = MiniChessEnv()
    wins = 0
    losses = 0
    draws = 0

    for game in range(num_games):
        board, _ = env.reset()
        ppo_player = random.choice([1, -1])
        game_ended = False

        for _ in range(100):
            player = env.current_player
            legal_moves = env.get_legal_moves()

            if not legal_moves:
                break

            if player == ppo_player:
                action, _, _, _ = trainer.select_action(board, legal_moves, player)
            else:
                action = random.choice(legal_moves)

            board, _, _, _, _ = env.step(action)

            done, winner = check_game_over(env)
            if done:
                game_ended = True
                if winner == ppo_player:
                    wins += 1
                elif winner == -ppo_player:
                    losses += 1
                else:
                    draws += 1
                break

        if not game_ended:
            draws += 1

    win_rate = wins / num_games

    if verbose:
        print(f"  [Eval] Games: {num_games} | Win: {wins} | Loss: {losses} | Draw: {draws} | Win Rate: {win_rate*100:.1f}%")

    return win_rate


def train_ppo(num_episodes=10000, save_every=500, model_path="ppo_model.pth",
              update_every=2048, lr=3e-4):
    """训练 PPO Agent"""
    env = MiniChessEnv()
    trainer = PPOTrainer(
        lr=lr,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        entropy_coef=0.01,
        value_coef=0.5,
        ppo_epochs=4,
        mini_batch_size=64
    )

    # 尝试加载已有模型
    if os.path.exists(model_path):
        trainer.load(model_path)
        print("Continuing training from existing model...")

    # 训练统计
    episode_rewards = []
    episode_lengths = []
    win_rates = []
    all_losses = []

    gold_wins = 0
    silver_wins = 0
    draws = 0
    best_win_rate = 0.0
    total_steps = 0

    print(f"Training on {device}")
    print(f"Starting PPO training for {num_episodes} episodes...")

    for episode in range(num_episodes):
        board, _ = env.reset()
        total_reward = 0
        steps = 0
        max_steps = 100

        # 随机选择 PPO 扮演哪一方
        ppo_player = random.choice([1, -1])

        while steps < max_steps:
            player = env.current_player
            legal_moves = env.get_legal_moves()

            if not legal_moves:
                break

            is_ppo_turn = (player == ppo_player)

            if is_ppo_turn:
                # PPO 选择动作
                state = preprocess_state(board, player, as_tensor=False)
                action, log_prob, value, legal_mask = trainer.select_action(board, legal_moves, player)
                prev_board = board.copy()

                # 执行动作
                next_board, _, _, _, _ = env.step(action)
                done, winner = check_game_over(env)

                # 计算奖励
                reward = get_reward(env, done, winner, player, prev_board, next_board)
                total_reward += reward

                # 存储经验
                trainer.buffer.push(
                    state, action, reward, float(done),
                    log_prob, value, legal_mask
                )

                total_steps += 1
            else:
                # 对手（Random）的回合
                action = random.choice(legal_moves)
                next_board, _, _, _, _ = env.step(action)
                done, winner = check_game_over(env)

            board = next_board
            steps += 1

            if done:
                if winner == 1:
                    gold_wins += 1
                elif winner == -1:
                    silver_wins += 1
                else:
                    draws += 1
                break

        # 每 update_every 步或 episode 结束时进行训练
        if total_steps >= update_every or done:
            loss_info = trainer.train_step()
            if loss_info and 'total_loss' in loss_info:
                all_losses.append(loss_info['total_loss'])
            total_steps = 0

        episode_rewards.append(total_reward)
        episode_lengths.append(steps)

        # 每100个episode评估并打印统计
        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_length = np.mean(episode_lengths[-100:])

            print(f"\n{'='*50}")
            print(f"Episode {episode + 1}/{num_episodes}")
            print(f"{'='*50}")
            print(f"  Avg Reward: {avg_reward:.2f}, Avg Length: {avg_length:.1f}")
            if all_losses:
                print(f"  Avg Loss: {np.mean(all_losses[-100:]):.4f}")

            eval_win_rate = evaluate_vs_random(trainer, num_games=50)
            win_rates.append(eval_win_rate)
            print(f"  Best Win Rate: {best_win_rate*100:.1f}%")

            if eval_win_rate > best_win_rate:
                best_win_rate = eval_win_rate
                trainer.save(model_path)
                print(f"  >>> New best model saved! <<<")
            print()

        # 定期保存训练曲线
        if (episode + 1) % save_every == 0:
            plt.figure(figsize=(15, 4))

            plt.subplot(1, 4, 1)
            plt.plot(episode_rewards)
            plt.title('Episode Rewards')
            plt.xlabel('Episode')
            plt.ylabel('Reward')

            plt.subplot(1, 4, 2)
            plt.plot(episode_lengths)
            plt.title('Episode Lengths')
            plt.xlabel('Episode')
            plt.ylabel('Steps')

            plt.subplot(1, 4, 3)
            if all_losses:
                plt.plot(all_losses[-1000:])
            plt.title('Training Loss')
            plt.xlabel('Step')
            plt.ylabel('Loss')

            plt.subplot(1, 4, 4)
            if win_rates:
                plt.plot(range(100, (len(win_rates)+1)*100, 100), win_rates)
                plt.axhline(y=0.5, color='r', linestyle='--', label='50%')
            plt.title('VS Random Win Rate')
            plt.xlabel('Episode')
            plt.ylabel('Win Rate')
            plt.legend()

            plt.tight_layout()
            plt.savefig('ppo_training_curves.png')
            plt.close()

    # 最终保存
    trainer.save(model_path.replace('.pth', '_final.pth'))
    print("\nTraining completed!")
    print(f"Best Win Rate: {best_win_rate*100:.1f}%")
    print(f"Final model saved to {model_path.replace('.pth', '_final.pth')}")
    print(f"Best model saved to {model_path}")

    return trainer


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Train PPO for MiniChess')
    parser.add_argument('--episodes', type=int, default=10000, help='Number of episodes')
    parser.add_argument('--save_every', type=int, default=500, help='Save curves every N episodes')
    parser.add_argument('--model_path', type=str, default='ppo_model.pth', help='Path to save model')
    parser.add_argument('--update_every', type=int, default=2048, help='Update policy every N steps')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')

    args = parser.parse_args()

    train_ppo(
        num_episodes=args.episodes,
        save_every=args.save_every,
        model_path=args.model_path,
        update_every=args.update_every,
        lr=args.lr
    )

