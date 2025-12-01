"""
DQN Training Script for MiniChess
"""
import numpy as np
import random
import sys
import os

# 添加 template 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'template'))

from template.minichess_env import MiniChessEnv
from agent_DQN import DQNTrainer, device, preprocess_state  # 导入共用函数
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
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
    """
    评估棋盘局面 - 计算己方与敌方棋子价值差

    Input:
        board: 5x5 棋盘
        player: 1 (Gold) 或 -1 (Silver)
    Output:
        normalized_score: 归一化的价值差 [-1, 1]
    """
    my_value = 0
    enemy_value = 0

    for piece in board.flatten():
        if piece == 0:
            continue
        value = get_piece_value(piece)

        if piece <= 6:  # Silver 棋子
            if player == -1:  # 我是 Silver
                my_value += value
            else:  # 我是 Gold
                enemy_value += value
        else:  # Gold 棋子
            if player == 1:  # 我是 Gold
                my_value += value
            else:  # 我是 Silver
                enemy_value += value

    # 归一化到 [-1, 1]
    # 最大可能差值约为 121 (一方全部棋子 vs 0)
    max_value = 121
    score = (my_value - enemy_value) / max_value
    return score


def get_reward(env, done, winner, player, prev_board=None, curr_board=None):
    """
    计算奖励 - 输赢为主 + 小的中间奖励
    """
    if done:
        if winner == player:
            return 1.0    # 赢了
        elif winner == -player:
            return -1.0   # 输了
        else:
            return 0.0    # 平局

    # 中间奖励：很小的棋子价值变化
    if prev_board is not None and curr_board is not None:
        prev_score = evaluate_board(prev_board, player)
        curr_score = evaluate_board(curr_board, player)
        delta = (curr_score - prev_score) * 0.05  # 系数更小
        return max(-0.05, min(0.05, delta))  # 限制更严格

    return 0.0


def check_game_over(env):
    """检查游戏是否结束"""
    legal_moves = env.get_legal_moves()
    if not legal_moves:
        return True, -env.current_player  # 当前玩家无法移动，对手获胜
    
    # 检查是否有 King
    gold_king = np.any(env.board == 12)
    silver_king = np.any(env.board == 6)
    
    if not gold_king:
        return True, -1  # Silver 赢
    if not silver_king:
        return True, 1   # Gold 赢
    
    return False, 0


def evaluate_vs_random(trainer, num_games=50, verbose=True):
    """
    评估 DQN vs Random 的胜率

    Returns:
        win_rate: DQN 的胜率 (0-1)
    """
    env = MiniChessEnv()
    wins = 0
    losses = 0
    draws = 0

    for game in range(num_games):
        board, _ = env.reset()
        # DQN 随机扮演 Gold 或 Silver
        dqn_player = random.choice([1, -1])
        game_ended = False

        for _ in range(100):  # 最多 100 步
            player = env.current_player
            legal_moves = env.get_legal_moves()

            if not legal_moves:
                break

            if player == dqn_player:
                # DQN 选择动作（不探索，纯贪婪）
                action = trainer.select_action(board, legal_moves, player)
            else:
                # Random 选择动作
                action = random.choice(legal_moves)

            board, _, _, _, _ = env.step(action)

            done, winner = check_game_over(env)
            if done:
                game_ended = True
                if winner == dqn_player:
                    wins += 1
                elif winner == -dqn_player:
                    losses += 1
                else:
                    draws += 1
                break

        # 如果100步内没结束，算平局
        if not game_ended:
            draws += 1

    win_rate = wins / num_games

    if verbose:
        print(f"  [Eval] Games: {num_games} | Win: {wins} | Loss: {losses} | Draw: {draws} | Win Rate: {win_rate*100:.1f}%")

    return win_rate


def train_dqn(num_episodes=10000, save_every=500, model_path="dqn_model.pth"):
    """
    训练 DQN Agent
    """
    env = MiniChessEnv()
    trainer = DQNTrainer(
        lr_start=5e-4,     # 降低学习率，更稳定
        lr_end=1e-5,
        gamma=0.95,        # 降低 gamma，更关注短期奖励
        epsilon_start=1.0,
        epsilon_end=0.1,   # 提高最小探索率
        decay_episodes=num_episodes * 0.7,  # 更慢的衰减
        batch_size=64      # 减小 batch size，更频繁更新
    )
    
    # 尝试加载已有模型
    if os.path.exists(model_path):
        trainer.load(model_path)
        print("Continuing training from existing model...")
    
    # 训练统计
    episode_rewards = []
    episode_lengths = []
    win_rates = []
    losses = []
    
    gold_wins = 0
    silver_wins = 0
    draws = 0
    best_win_rate = 0.0  # 跟踪最佳胜率

    print(f"Training on {device}")
    print(f"Starting training for {num_episodes} episodes...")

    for episode in range(num_episodes):
        board, _ = env.reset()
        total_reward = 0
        steps = 0
        max_steps = 100

        # 课程学习：计算 self-play 概率
        # 早期 (episode=0): self_play_prob = 0 (全部 vs random)
        # 后期: 最多 50% self-play，保证一半时间和 random 对战
        # 暂时完全禁用 Self-Play，只和 Random 对战
        use_self_play = False
        self_play_prob = 0.0

        # 随机选择 DQN 扮演哪一方（避免只学一方）
        dqn_player = random.choice([1, -1])

        # 用于延迟存储经验
        pending_experience = None

        while steps < max_steps:
            player = env.current_player
            legal_moves = env.get_legal_moves()

            if not legal_moves:
                # 存储最后一个待处理的经验
                if pending_experience is not None:
                    s, a, r, ns, d = pending_experience
                    trainer.memory.push(s, a, r, ns, d)
                    pending_experience = None
                break

            # 判断是否是 DQN 的回合
            is_dqn_turn = use_self_play or (player == dqn_player)

            if is_dqn_turn:
                # 如果有待处理的经验，现在可以存储了（因为对手已经走完）
                if pending_experience is not None:
                    s, a, r, _, _ = pending_experience
                    # 🔑 关键：next_state 是对手走完后的真实状态！
                    real_next_state = preprocess_state(board, dqn_player, as_tensor=False)
                    trainer.memory.push(s, a, r, real_next_state, 0.0)  # done=False
                    pending_experience = None

                # DQN 选择动作
                state = preprocess_state(board, player, as_tensor=False)
                action = trainer.select_action(board, legal_moves, player)
                prev_board = board.copy()

                # 执行动作
                next_board, _, _, _, _ = env.step(action)
                done, winner = check_game_over(env)

                # 计算奖励
                reward = get_reward(env, done, winner, player, prev_board, next_board)
                total_reward += reward

                if done:
                    # 游戏结束，直接存储
                    next_state = preprocess_state(next_board, player, as_tensor=False)
                    trainer.memory.push(state, action, reward, next_state, 1.0)
                else:
                    # 游戏未结束，等对手走完后再存储
                    pending_experience = (state, action, reward, None, None)
            else:
                # 对手（Random）的回合
                action = random.choice(legal_moves)
                prev_board = board.copy()
                next_board, _, _, _, _ = env.step(action)
                done, winner = check_game_over(env)

                # 如果对手走完后游戏结束，存储 DQN 的最后一个经验
                if done and pending_experience is not None:
                    s, a, r, _, _ = pending_experience
                    # 对手赢了 = DQN 输了
                    final_reward = r + get_reward(env, done, winner, dqn_player, prev_board, next_board)
                    final_state = preprocess_state(next_board, dqn_player, as_tensor=False)
                    trainer.memory.push(s, a, final_reward, final_state, 1.0)
                    pending_experience = None

            board = next_board
            steps += 1

            # 训练
            loss = trainer.train_step()
            if loss > 0:
                losses.append(loss)

            if done:
                if winner == 1:
                    gold_wins += 1
                elif winner == -1:
                    silver_wins += 1
                else:
                    draws += 1
                break

        episode_rewards.append(total_reward)
        episode_lengths.append(steps)

        # 更新 epsilon 和学习率（基于 episode 线性衰减）
        trainer.update_epsilon_and_lr(episode)

        # 每100个episode评估并打印统计
        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_length = np.mean(episode_lengths[-100:])

            print(f"\n{'='*50}")
            print(f"Episode {episode + 1}/{num_episodes}")
            print(f"{'='*50}")
            print(f"  Avg Reward: {avg_reward:.2f}, Avg Length: {avg_length:.1f}")
            print(f"  Epsilon: {trainer.epsilon:.4f}, LR: {trainer.get_lr():.2e}")
            print(f"  Self-Play Prob: {min(1.0, episode / (num_episodes * 0.5)):.2f}")
            if losses:
                print(f"  Avg Loss: {np.mean(losses[-100:]):.4f}")

            # 评估 vs Random 胜率（函数内部会打印详细信息）
            eval_win_rate = evaluate_vs_random(trainer, num_games=50)
            win_rates.append(eval_win_rate)
            print(f"  Best Win Rate: {best_win_rate*100:.1f}%")

            # 如果胜率提高，保存模型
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
            if losses:
                plt.plot(losses[-1000:])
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
            plt.savefig('training_curves.png')
            plt.close()

    # 最终保存（如果最后一次不是最佳，也保存一份）
    trainer.save(model_path.replace('.pth', '_final.pth'))
    print("\nTraining completed!")
    print(f"Best Win Rate: {best_win_rate*100:.1f}%")
    print(f"Final model saved to {model_path.replace('.pth', '_final.pth')}")
    print(f"Best model saved to {model_path}")

    return trainer


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Train DQN for MiniChess')
    parser.add_argument('--episodes', type=int, default=10000, help='Number of episodes')
    parser.add_argument('--save_every', type=int, default=500, help='Save model every N episodes')
    parser.add_argument('--model_path', type=str, default='dqn_model.pth', help='Path to save model')

    args = parser.parse_args()

    train_dqn(
        num_episodes=args.episodes,
        save_every=args.save_every,
        model_path=args.model_path
    )

