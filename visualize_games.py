"""
Visualize PPO Agent Games
- Self-play visualization
- PPO vs Random visualization
- Save screenshots and GIF for report
"""
import numpy as np
import random
import sys
import os
import argparse
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'template'))

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving images
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import torch
from PIL import Image
from minichess_env import MiniChessEnv
from agent_PPO import Agent, preprocess_state

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def render_board(env, ax, title="", move_num=0):
    """Render the board to a matplotlib axis"""
    ax.clear()
    
    # Draw 5x5 board
    square_colors = ['#EEEED2', '#769656']
    ax.set_xlim(0, 7)
    ax.set_ylim(0, 5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal')
    
    for r in range(5):
        for c in range(5):
            color = square_colors[(r + c) % 2]
            ax.add_patch(plt.Rectangle((c, 4-r), 1, 1, color=color))
    
    # Highlight last move
    if env.move_log:
        _, _, to_row, to_col = env.move_log[-1]
        ax.add_patch(plt.Rectangle((to_col, 4-to_row), 1, 1, color='yellow', alpha=0.4))
    
    # Piece mapping
    piece_map = {
        1: 'p_sil_tr.png', 2: 'n_sil_tr.png', 3: 'b_sil_tr.png', 
        4: 'r_sil_tr.png', 5: 'q_sil_tr.png', 6: 'k_sil_tr.png',
        7: 'p_gld_tr.png', 8: 'n_gld_tr.png', 9: 'b_gld_tr.png', 
        10: 'r_gld_tr.png', 11: 'q_gld_tr.png', 12: 'k_gld_tr.png'
    }
    
    # Draw pieces
    for r in range(5):
        for c in range(5):
            piece = env.board[r, c]
            if piece != 0:
                file = piece_map[piece]
                # Try multiple possible paths
                possible_paths = [
                    os.path.join("minichess_assets", file),
                    os.path.join("template", "minichess_assets", file),
                ]
                for path in possible_paths:
                    if os.path.exists(path):
                        img = mpimg.imread(path)
                        ax.imshow(img, extent=(c, c+1, 4-r, 5-r), zorder=10)
                        break
    
    # Move log
    log_x = 5.5
    ax.text(log_x, 4.9, "Move Log:", fontsize=10, fontweight='bold')
    for i, move in enumerate(reversed(env.move_log[-5:])):
        fr, fc, tr, tc = move
        move_str = f"{5-fr}{chr(fc+97)} → {5-tr}{chr(tc+97)}"
        ax.text(log_x, 4.5 - i*0.4, move_str, fontsize=9)
    
    # Title
    player_str = "Gold" if env.current_player == 1 else "Silver"
    ax.set_title(f"{title}\nMove {move_num} | {player_str}'s turn", fontsize=12)

def check_game_over(env):
    """Check if game is over"""
    gold_king = np.any(env.board == 12)
    silver_king = np.any(env.board == 6)
    
    if not silver_king:
        return True, 1, "Gold wins! (captured Silver King)"
    if not gold_king:
        return True, -1, "Silver wins! (captured Gold King)"
    if not env.get_legal_moves():
        return True, 0, "Draw! (no legal moves)"
    return False, 0, ""

def save_gif(image_files, output_path, duration=500):
    """Save images as GIF"""
    if not image_files:
        return

    images = [Image.open(f) for f in image_files]
    images[0].save(
        output_path,
        save_all=True,
        append_images=images[1:],
        duration=duration,
        loop=0
    )
    print(f"GIF saved to {output_path}")

def play_game(agent1, agent2, env, title="Game", save_dir="screenshots", game_id=1, save_gif_flag=True):
    """Play a game between two agents and save all frames"""
    board, _ = env.reset()

    fig, ax = plt.subplots(figsize=(8, 6))

    frame_files = []
    move_num = 0
    max_moves = 100

    # Create save directory
    os.makedirs(save_dir, exist_ok=True)

    # Initial position
    render_board(env, ax, title, move_num)
    filename = f"{save_dir}/game{game_id}_move{move_num:03d}.png"
    fig.savefig(filename, dpi=120, bbox_inches='tight')
    frame_files.append(filename)
    print(f"  Move {move_num}: Initial position")

    while move_num < max_moves:
        legal_moves = env.get_legal_moves()
        if not legal_moves:
            break

        player = env.current_player

        # Select action based on current player
        if player == 1:  # Gold
            action = agent1(board, legal_moves, player)
        else:  # Silver
            action = agent2(board, legal_moves, player)

        # Decode action for logging
        from_sq = action // 25
        to_sq = action % 25
        from_pos = f"{chr(from_sq % 5 + ord('a'))}{5 - from_sq // 5}"
        to_pos = f"{chr(to_sq % 5 + ord('a'))}{5 - to_sq // 5}"
        player_name = "Gold" if player == 1 else "Silver"

        board, _, _, _, _ = env.step(action)
        move_num += 1

        # Render and save every frame
        render_board(env, ax, title, move_num)
        filename = f"{save_dir}/game{game_id}_move{move_num:03d}.png"
        fig.savefig(filename, dpi=120, bbox_inches='tight')
        frame_files.append(filename)
        print(f"  Move {move_num}: {player_name} {from_pos} → {to_pos}")

        # Check game over
        done, winner, result_msg = check_game_over(env)
        if done:
            ax.set_title(f"{title}\n{result_msg}", fontsize=12, color='red')
            filename = f"{save_dir}/game{game_id}_final.png"
            fig.savefig(filename, dpi=120, bbox_inches='tight')
            frame_files.append(filename)
            print(f"  Result: {result_msg}")
            break

    plt.close(fig)

    # Create GIF
    if save_gif_flag and frame_files:
        gif_path = f"{save_dir}/game{game_id}.gif"
        save_gif(frame_files, gif_path, duration=700)

    return winner, move_num, frame_files

def random_agent(board, legal_moves, player):
    """Random agent"""
    return random.choice(legal_moves)

def create_ppo_agent(model_path, stochastic=False, temperature=1.0):
    """
    Create PPO agent from saved model

    Args:
        model_path: Path to saved model
        stochastic: If True, sample actions from probability distribution
                    If False, always pick the highest probability action (deterministic)
        temperature: Temperature for softmax (higher = more random, only used if stochastic=True)
    """
    agent = Agent(model_path)

    def ppo_action(board, legal_moves, player):
        state = preprocess_state(board, player)
        legal_mask = torch.full((1, 625), float('-inf'), device=device)
        for move in legal_moves:
            legal_mask[0, move] = 0

        with torch.no_grad():
            probs = agent.model.get_action_probs(state, legal_mask)

            if stochastic:
                # Apply temperature and sample
                if temperature != 1.0:
                    logits = torch.log(probs + 1e-10) / temperature
                    probs = torch.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                action = dist.sample().item()
            else:
                # Deterministic: always pick best action
                action = probs.argmax().item()
        return action
    return ppo_action

def main():
    parser = argparse.ArgumentParser(description='Visualize PPO Agent Games')
    parser.add_argument('--mode', type=str, default='self_play',
                        choices=['self_play', 'vs_random', 'random_vs_ppo'],
                        help='Game mode')
    parser.add_argument('--model', type=str, default='ppo_model.pth',
                        help='Path to PPO model')
    parser.add_argument('--num_games', type=int, default=1,
                        help='Number of games to play')
    parser.add_argument('--stochastic', action='store_true',
                        help='Use stochastic policy (sample from distribution) instead of deterministic (argmax)')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='Temperature for stochastic sampling (higher = more random)')
    args = parser.parse_args()

    env = MiniChessEnv()

    # Check if model exists
    if not os.path.exists(args.model):
        print(f"Warning: Model {args.model} not found. Using random agent instead.")
        ppo_agent = random_agent
    else:
        ppo_agent = create_ppo_agent(args.model, stochastic=args.stochastic, temperature=args.temperature)
        policy_type = "Stochastic" if args.stochastic else "Deterministic"
        print(f"Loaded PPO model from {args.model} ({policy_type})")

    # Create output directory based on timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode_suffix = f"{args.mode}_stochastic" if args.stochastic else args.mode
    save_dir = f"screenshots/{timestamp}_{mode_suffix}"
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n{'='*50}")
    print(f"Mode: {args.mode}")
    print(f"Policy: {'Stochastic (sampling)' if args.stochastic else 'Deterministic (argmax)'}")
    print(f"Games: {args.num_games}")
    print(f"Output: {save_dir}/")
    print(f"{'='*50}\n")

    results = {"Gold": 0, "Silver": 0, "Draw": 0}
    all_gifs = []

    for game_id in range(1, args.num_games + 1):
        print(f"\n--- Game {game_id}/{args.num_games} ---")

        if args.mode == 'self_play':
            title = f"Self-Play: PPO (Gold) vs PPO (Silver)"
            agent1 = ppo_agent  # Gold
            agent2 = ppo_agent  # Silver
        elif args.mode == 'vs_random':
            title = f"PPO (Gold) vs Random (Silver)"
            agent1 = ppo_agent  # Gold = PPO
            agent2 = random_agent  # Silver = Random
        else:  # random_vs_ppo
            title = f"Random (Gold) vs PPO (Silver)"
            agent1 = random_agent  # Gold = Random
            agent2 = ppo_agent  # Silver = PPO

        winner, moves, frame_files = play_game(
            agent1, agent2, env,
            title=title,
            save_dir=save_dir,
            game_id=game_id,
            save_gif_flag=True
        )

        all_gifs.append(f"{save_dir}/game{game_id}.gif")

        if winner == 1:
            results["Gold"] += 1
        elif winner == -1:
            results["Silver"] += 1
        else:
            results["Draw"] += 1

    # Summary
    print(f"\n{'='*50}")
    print("SUMMARY")
    print(f"{'='*50}")
    print(f"Gold wins:   {results['Gold']}")
    print(f"Silver wins: {results['Silver']}")
    print(f"Draws:       {results['Draw']}")

    if args.mode == 'self_play':
        print("\n(In self-play, both players are PPO)")
    elif args.mode == 'vs_random':
        print(f"\nPPO (Gold) win rate: {results['Gold']/args.num_games*100:.1f}%")
    else:
        print(f"\nPPO (Silver) win rate: {results['Silver']/args.num_games*100:.1f}%")

    print(f"\n📁 Output files saved to: {save_dir}/")
    print("GIF files generated:")
    for gif in all_gifs:
        print(f"  - {gif}")

if __name__ == "__main__":
    main()

