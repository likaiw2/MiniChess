"""
PPO Testing Script for MiniChess
评估训练好的 PPO Agent 的表现
"""
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'template'))

from template.minichess_env import MiniChessEnv
from agent_PPO import Agent as PPOAgent
import random


class RandomAgent:
    """随机 Agent 作为基准"""
    def __init__(self):
        pass
    
    def get_action(self, board, player):
        legal_moves = self.get_legal_moves(board, player)
        if legal_moves:
            return random.choice(legal_moves)
        return 0
    
    def get_legal_moves(self, board, player):
        from template.minichess_env import MiniChessEnv
        env = MiniChessEnv()
        env.board = board.copy()
        env.current_player = player
        return env.get_legal_moves()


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


def play_game(agent1, agent2, max_steps=100, verbose=False):
    """
    让两个 agent 对弈一局
    
    Args:
        agent1: Gold 玩家 (player=1)
        agent2: Silver 玩家 (player=-1)
        max_steps: 最大步数
        verbose: 是否打印详细信息
    
    Returns:
        winner: 1 (Gold), -1 (Silver), 0 (Draw)
        reason: 结束原因
    """
    env = MiniChessEnv()
    board, _ = env.reset()
    
    agents = {1: agent1, -1: agent2}
    
    for step in range(max_steps):
        player = env.current_player
        legal_moves = env.get_legal_moves()
        
        if not legal_moves:
            winner = -player
            reason = f"{'Gold' if player == 1 else 'Silver'} has no legal moves"
            return winner, reason
        
        try:
            action = agents[player].get_action(env.board.copy(), player)
        except Exception as e:
            winner = -player
            reason = f"{'Gold' if player == 1 else 'Silver'} crashed: {str(e)}"
            return winner, reason
        
        if action not in legal_moves:
            winner = -player
            reason = f"{'Gold' if player == 1 else 'Silver'} made illegal move"
            return winner, reason
        
        env.step(action)
        
        done, winner = check_game_over(env)
        if done:
            if winner == 1:
                reason = "Gold captured Silver's King"
            elif winner == -1:
                reason = "Silver captured Gold's King"
            else:
                reason = "Draw"
            return winner, reason
        
        if verbose:
            print(f"Step {step + 1}: Player {player} -> Action {action}")
    
    return 0, "Draw: Max steps reached"


def evaluate_agents(agent1, agent2, num_games=100, agent1_name="Agent1", agent2_name="Agent2"):
    """评估两个 agent 的对战表现"""
    results = {"agent1_wins": 0, "agent2_wins": 0, "draws": 0}
    
    print(f"\n{'='*60}")
    print(f"Evaluating: {agent1_name} vs {agent2_name}")
    print(f"Playing {num_games} games...")
    print(f"{'='*60}\n")
    
    for game in range(num_games):
        # 交替先手
        if game % 2 == 0:
            winner, reason = play_game(agent1, agent2)
            if winner == 1:
                results["agent1_wins"] += 1
            elif winner == -1:
                results["agent2_wins"] += 1
            else:
                results["draws"] += 1
        else:
            winner, reason = play_game(agent2, agent1)
            if winner == 1:
                results["agent2_wins"] += 1
            elif winner == -1:
                results["agent1_wins"] += 1
            else:
                results["draws"] += 1
        
        if (game + 1) % 10 == 0:
            print(f"Games: {game + 1}/{num_games} | "
                  f"{agent1_name}: {results['agent1_wins']} | "
                  f"{agent2_name}: {results['agent2_wins']} | "
                  f"Draws: {results['draws']}")
    
    print(f"\n{'='*60}")
    print(f"FINAL RESULTS ({num_games} games)")
    print(f"{'='*60}")
    print(f"{agent1_name}: {results['agent1_wins']} wins ({results['agent1_wins']/num_games*100:.1f}%)")
    print(f"{agent2_name}: {results['agent2_wins']} wins ({results['agent2_wins']/num_games*100:.1f}%)")
    print(f"Draws: {results['draws']} ({results['draws']/num_games*100:.1f}%)")

    return results


def self_play_evaluation(agent, num_games=10):
    """自我对弈评估"""
    print(f"\n{'='*60}")
    print(f"Self-Play Evaluation ({num_games} games)")
    print(f"{'='*60}\n")

    results = {"gold_wins": 0, "silver_wins": 0, "draws": 0}
    illegal_moves = 0
    crashes = 0

    for game in range(num_games):
        winner, reason = play_game(agent, agent)

        if winner == 1:
            results["gold_wins"] += 1
        elif winner == -1:
            results["silver_wins"] += 1
        else:
            results["draws"] += 1

        if "illegal" in reason.lower():
            illegal_moves += 1
        if "crashed" in reason.lower():
            crashes += 1

        print(f"Game {game + 1}: Winner = {'Gold' if winner == 1 else 'Silver' if winner == -1 else 'Draw'} | {reason}")

    print(f"\n{'='*60}")
    print(f"SELF-PLAY RESULTS")
    print(f"{'='*60}")
    print(f"Gold wins: {results['gold_wins']}")
    print(f"Silver wins: {results['silver_wins']}")
    print(f"Draws: {results['draws']}")
    print(f"Illegal moves: {illegal_moves}")
    print(f"Crashes: {crashes}")

    decisive_games = results["gold_wins"] + results["silver_wins"]
    draw_ratio = results["draws"] / num_games
    print(f"\nDecisive games: {decisive_games}/{num_games} ({decisive_games/num_games*100:.1f}%)")
    print(f"Draw ratio: {draw_ratio*100:.1f}% (lower is better)")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Test PPO Agent for MiniChess')
    parser.add_argument('--num_games', type=int, default=100, help='Number of games to play')
    parser.add_argument('--self_play', action='store_true', help='Run self-play evaluation')
    parser.add_argument('--vs_random', action='store_true', help='Play against random agent')
    parser.add_argument('--vs_dqn', action='store_true', help='Play against DQN agent')
    parser.add_argument('--model_path', type=str, default='ppo_model.pth', help='Path to PPO model')
    parser.add_argument('--dqn_model_path', type=str, default='dqn_model.pth', help='Path to DQN model')

    args = parser.parse_args()

    # 加载 PPO Agent
    print("Loading PPO Agent...")
    ppo_agent = PPOAgent(model_path=args.model_path)

    if args.self_play:
        self_play_evaluation(ppo_agent, num_games=args.num_games)

    if args.vs_random or (not args.self_play and not args.vs_dqn):
        random_agent = RandomAgent()
        evaluate_agents(ppo_agent, random_agent, num_games=args.num_games,
                       agent1_name="PPO", agent2_name="Random")

    if args.vs_dqn:
        try:
            from agent_DQN import Agent as DQNAgent
            print("Loading DQN Agent...")
            dqn_agent = DQNAgent(model_path=args.dqn_model_path)
            evaluate_agents(ppo_agent, dqn_agent, num_games=args.num_games,
                           agent1_name="PPO", agent2_name="DQN")
        except Exception as e:
            print(f"Failed to load DQN agent: {e}")

    print("\nDone!")

