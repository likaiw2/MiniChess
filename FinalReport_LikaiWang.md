# PPO-Based Reinforcement Learning Agent for MiniChess

## Abstract

This report presents the design, implementation, and evaluation of a Proximal Policy Optimization (PPO) agent for playing MiniChess, a simplified 5×5 chess variant. We have tried Q-learning, DQN, Actor-critic methods, but they can't reach a high win rate. Finally we choose PPO to implement our Agent. Our PPO agent achieves a win rate of over 90% against random opponents and demonstrates strategic gameplay including piece development, tactical captures, and king attacks. We detail the mathematical foundations of RL models, our training methodology, and provide case studies of self-play games to analyze agent behavior.



## 1. Introduction

### 1.1 Background

MiniChess is a simplified chess variant played on a 5×5 board with reduced piece sets. Each player controls: 1 King, 1 Queen, 1 Rook, 1 Bishop, 1 Knight, and 5 Pawns. The game follows standard chess rules with the objective of capturing the opponent's King or prevent the opponent from being able to take any legal action in the next step.

<img src="template/board.jpeg" alt="MiniChess Board" width="200">

*Figure 1: MiniChess board with piece symbols. The handwritten numbers represent the state numbers of each grid.*

### 1.2 Motivation

Traditional game-playing AI relies on search algorithms like Minimax with alpha-beta pruning. However, these approaches require handcrafted evaluation functions and struggle with the exponential growth of the game tree. Reinforcement Learning (RL) offers an alternative paradigm where agents learn optimal strategies through self-play and environmental feedback.

### 1.3 Objectives

- Implement a DQN-based agent capable of playing legal MiniChess moves
- Implement a PPO-based agent with Actor-Critic architecture
- Train both agents and compare their performance against random opponents
- Analyze the learned strategies through self-play evaluation



## 2. Related Work

### 2.1 Markov Chains and Markov Decision Processes

**Markov Chains** provide the mathematical foundation for modeling sequential decision problems. A Markov chain is a stochastic process where the future state depends only on the current state, not on the history of past states—a property known as the Markov property (Bellman, 1957).

**Markov Decision Processes (MDPs)** extend Markov chains by introducing actions and rewards (Puterman, 1994). In an MDP, an agent interacts with an environment by observing states, taking actions, and receiving rewards. The goal is to find an optimal policy that maximizes cumulative discounted reward. The Bellman equations provide the theoretical foundation for computing optimal value functions.

**Dynamic Programming** methods, including Value Iteration and Policy Iteration, can solve MDPs exactly when the environment model is known. However, for most practical problems, the model is unknown and must be learned through interaction.

### 2.2 Classical Reinforcement Learning Algorithms

When the environment model is unknown, agents must learn optimal behavior through trial and error:

**Temporal Difference (TD) Learning** (Sutton, 1988) bridges Monte Carlo methods and dynamic programming by bootstrapping value estimates from subsequent states without waiting for episode completion.

**Q-Learning** (Watkins & Dayan, 1992) is a foundational off-policy algorithm that learns action-value functions. It updates Q-values using the maximum future value, regardless of the policy being followed. While theoretically guaranteed to converge, tabular Q-learning struggles with large state spaces due to memory and generalization limitations.

**SARSA** (Rummery & Niranjan, 1994) is an on-policy alternative that updates values based on actions actually taken, leading to more conservative learned policies.

**Policy Gradient Methods** (Williams, 1992) take a different approach by directly parameterizing and optimizing the policy. The REINFORCE algorithm uses sampled returns to estimate policy gradients, though it suffers from high variance.

**Actor-Critic Methods** (Konda & Tsitsiklis, 2000) combine the benefits of both approaches: an actor learns the policy while a critic estimates value functions to reduce gradient variance.

### 2.3 Deep Reinforcement Learning

The integration of deep neural networks with RL enabled handling high-dimensional state spaces:

**Deep Q-Network (DQN)** (Mnih et al., 2015) achieved human-level performance on Atari games by combining Q-learning with convolutional neural networks, experience replay buffers, and target networks for training stability.

**Double DQN** (Van Hasselt et al., 2016) addresses Q-learning's overestimation bias by decoupling action selection from value estimation.

**Dueling DQN** (Wang et al., 2016) improves generalization by separately estimating state values and action advantages.

**A3C** (Mnih et al., 2016) enables stable on-policy learning through parallel actor-learners that asynchronously update shared parameters.

**TRPO** (Schulman et al., 2015) addresses policy gradient instability by constraining updates within a trust region defined by KL divergence.

**DDPG** (Lillicrap et al., 2016) extends DQN to continuous action spaces by combining deterministic policy gradients with actor-critic architecture. It uses experience replay and target networks similar to DQN, enabling stable learning in continuous control tasks.

**PPO** (Schulman et al., 2017) simplifies TRPO using a clipped surrogate objective that prevents destructively large policy updates while maintaining implementation simplicity. It has become the default choice for many applications due to its robustness.

### 2.4 Reinforcement Learning in Games

Games have served as crucial benchmarks for RL research:

**TD-Gammon** (Tesauro, 1995) demonstrated that TD learning with neural networks could achieve expert-level Backgammon play through self-play training.

**AlphaGo** (Silver et al., 2016) combined deep neural networks with Monte Carlo Tree Search (MCTS) to defeat the world Go champion, a landmark AI achievement.

**AlphaZero** (Silver et al., 2017) generalized this approach to Chess, Shogi, and Go using pure self-play without human knowledge beyond game rules.

**OpenAI Five** (Berner et al., 2019) applied PPO with large-scale distributed training to master Dota 2, demonstrating RL's capability in complex multi-agent environments.

**MuZero** (Schrittwieser et al., 2020) further advanced the field by learning environment models alongside policy and value functions.

Traditional chess engines like **Stockfish** rely on alpha-beta search with handcrafted evaluation functions. **Leela Chess Zero** demonstrated that pure neural network approaches trained via self-play can match traditional engines, validating deep RL for perfect-information games.



## 3. Reinforcement Learning Model

### 3.1 Algorithm Evolution: From Q-Learning to PPO

Our development followed an iterative process, experimenting with progressively more sophisticated algorithms:

#### 3.1.1 Initial Attempt: Tabular Q-Learning

We first attempted tabular Q-Learning with the update rule:

$$Q(s,a) \leftarrow Q(s,a) + \alpha \left[ r + \gamma \max_{a'} Q(s',a') - Q(s,a) \right]$$

**Results**: Win rate against random opponent: **< 40%**

**Problems Identified**:
- **State space explosion**: The 5×5 board with 13 possible values per cell creates $13^{25} \approx 10^{28}$ possible states
- **Sparse visitation**: Most states are never visited during training
- **No generalization**: Q-table cannot generalize between similar board positions
- **Memory constraints**: Impossible to store Q-values for all state-action pairs

#### 3.1.2 Second Attempt: Deep Q-Network (DQN)

To address Q-Learning's limitations, we implemented DQN with experience replay and target networks:

$$L(\theta) = \mathbb{E}_{(s,a,r,s') \sim \mathcal{D}} \left[ \left( r + \gamma \max_{a'} Q_{\theta^-}(s',a') - Q_\theta(s,a) \right)^2 \right]$$

**Improvements**:
- Neural network approximates Q-function, enabling generalization
- Experience replay breaks correlation between consecutive samples
- Target network stabilizes training

**Results**: Win rate improved to **< 60%** against random opponent, clearly outperforming tabular Q-Learning but still significantly weaker than our final PPO agent.

**Remaining Issues**:
- Value-based method requires $\max$ operation over all actions
- Deterministic policy after training (always picks highest Q-value)
- Cannot naturally handle stochastic policies for exploration

#### 3.1.3 Final Approach: Proximal Policy Optimization (PPO)

We selected PPO as our final algorithm for several advantages:

| Aspect | DQN | PPO |
|--|--|--|
| Policy Type | Implicit (derived from Q) | Explicit (direct output) |
| Action Selection | Deterministic (argmax Q) | Stochastic (sample from π) |
| Training Stability | Moderate (needs target net) | High (clipped objective) |
| Sample Efficiency | Higher (replay buffer) | Lower (on-policy) |
| Exploration | ε-greedy (external) | Entropy bonus (built-in) |

**Why PPO for MiniChess**:
1. Direct policy output naturally handles action masking
2. Stochastic policy enables diverse gameplay
3. Actor-Critic provides both policy and value estimates
4. Stable training without complex replay mechanisms

### 3.2 Markov Decision Process Formulation

We formulate MiniChess as a Markov Decision Process (MDP) defined by the tuple $(S, A, P, R, \gamma)$:

- **State Space $S$**: The 5×5 board configuration, represented as a 25-dimensional vector where each cell encodes the piece type (0-12).

- **Action Space $A$**: 625 possible moves (25 source squares × 25 destination squares). Invalid moves are masked during action selection.

- **Transition Function $P$**: Deterministic transitions defined by chess rules.

- **Reward Function $R$**: 
  - Win: $+1.0$
  - Loss: $-1.0$
  - Draw: $0.0$
  - Intermediate: Small shaping reward based on material advantage change (clipped to $[-0.05, 0.05]$)

- **Discount Factor $\gamma$**: 0.99

### 3.3 State Representation

We use a symmetric state representation to enable the agent to play both colors:

$$s_i = \begin{cases}
\frac{p_i}{6} & \text{if } p_i \text{ is own piece} \\
-\frac{p_i}{6} & \text{if } p_i \text{ is opponent piece} \\
0 & \text{if empty}
\end{cases}$$

where $p_i \in \{1,\dots,6\}$ is the piece-type index (e.g., Pawn=1, Knight=2, Bishop=3, Rook=4, Queen=5, King=6) at position $i$, normalized by 6 to keep the input features in the range $[-1, 1]$. Note that this piece-type encoding is distinct from the material values used later for reward shaping in Section 4.5.

### 3.4 PPO Algorithm

PPO optimizes a clipped surrogate objective to ensure stable policy updates:

$$L^{CLIP}(\theta) = \mathbb{E}_t \left[ \min \left( r_t(\theta) \hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_t \right) \right]$$

where:
- $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$ is the probability ratio
- $\hat{A}_t$ is the estimated advantage
- $\epsilon = 0.2$ is the clipping parameter

### 3.5 Generalized Advantage Estimation (GAE)

We use GAE (Schulman et al., 2016) to estimate advantages:

$$\hat{A}_t = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}$$

where $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ is the TD residual and $\lambda = 0.95$.

### 3.6 Combined Objective

We optimize the following PPO surrogate objective, which combines policy, value, and entropy terms (we maximize $L(\theta)$ during training):

$$L(\theta) = L^{CLIP}(\theta) - c_1 L^{VF}(\theta) + c_2 H[\pi_\theta]$$

where:
- $L^{VF}(\theta) = (V_\theta(s_t) - V_t^{target})^2$ is the value function loss
- $H[\pi_\theta]$ is the entropy bonus for exploration
- $c_1 = 0.5$ (value coefficient)
- $c_2 = 0.01$ (entropy coefficient)



## 4. Training Methodology

### 4.1 Network Architecture

We employ an Actor-Critic architecture with shared feature extraction:

- Input Layer (25 units) - Flattened board state
- Shared Hidden Layer 1 (256 units, ReLU)
- Shared Hidden Layer 2 (256 units, ReLU)
  - Actor Head: Hidden (256, ReLU) → Output (625 logits)
  - Critic Head: Hidden (256, ReLU) → Output (1 value)


### 4.2 Training Configuration

| Hyperparameter | Value | Description |
|-|-|-|
| Learning Rate | 3×10⁻⁴ | Adam optimizer |
| Discount Factor (γ) | 0.99 | Future reward weighting |
| GAE Lambda (λ) | 0.95 | Advantage estimation |
| Clip Epsilon (ε) | 0.2 | PPO clipping range |
| Entropy Coefficient | 0.01 | Exploration bonus |
| Value Coefficient | 0.5 | Value loss weight |
| Mini-batch Size | 64 | Samples per update |
| PPO Epochs | 4 | Updates per rollout |
| Max Gradient Norm | 0.5 | Gradient clipping |

### 4.3 Training Procedure

1. **Environment Setup**: MiniChess environment with 5×5 board
2. **Opponent Strategy**: Random agent for curriculum learning
3. **Role Randomization**: Agent plays as Gold (first) or Silver (second) with 50% probability each episode
4. **Rollout Collection**: Collect trajectories until buffer reaches threshold
5. **Policy Update**: Perform multiple epochs of mini-batch updates
6. **Evaluation**: Test against random opponent every 100 episodes

### 4.4 Action Masking

To ensure legal move generation, we apply action masking:

$$\pi(a|s) = \frac{\exp(\text{logit}_a) \cdot \mathbb{1}_{a \in \mathcal{A}_{legal}}}{\sum_{a' \in \mathcal{A}_{legal}} \exp(\text{logit}_{a'})}$$

Illegal actions receive $-\infty$ logits before softmax normalization.

### 4.5 Reward Shaping

We use a sparse reward structure with minimal shaping:

| Event | Reward |
|-|--|
| Win (capture King) | +1.0 |
| Loss | -1.0 |
| Draw (max steps) | 0.0 |
| Material gain | +0.05 × Δvalue |
| Material loss | -0.05 × Δvalue |

Material values: Pawn=1, Knight=3, Bishop=3, Rook=5, Queen=9, King=100

### 4.6 Training Curves

![Training Curves](ppo_training_curves.png)

*Figure 2: Training progress over 10,000 episodes showing (a) episode rewards, (b) episode lengths, (c) training loss, and (d) win rate against random opponent.*

Key observations:
- **Win Rate**: Rapidly increases from ~50% to >90% within first 2,000 episodes
- **Episode Length**: Decreases as agent learns to win faster
- **Reward**: Stabilizes around 0.9, indicating consistent wins



## 5. Challenges and Lessons Learned

### 5.1 Challenge: Algorithm Selection

**Problem**: Choosing the right RL algorithm for the MiniChess domain.

**Journey**:

| Algorithm | Win Rate | Key Issue |
|--|-|--|
| Q-Learning | < 40% | State space too large for tabular method |
| DQN | < 60% | Works well, but value-based limitations |
| PPO | > 90% | Best stability and policy flexibility |

**Key Insight**: The massive state space ($\sim 10^{28}$) makes tabular methods infeasible. Function approximation (neural networks) is essential for generalization across similar board positions.

### 5.2 Challenge: Opponent Selection for Training

**Problem**: Choosing the right training opponent significantly impacts learning quality.

**Experiments with DQN**:

| Opponent | Observation |
|-|-|
| Random Agent | Stable learning, consistent improvement |
| Self-Play | Model tends to "slack off"—finds degenerate equilibria, win rate drops |
| MiniMax | Too strong initially, agent struggles to get positive rewards |

**Analysis**: When training with self-play, both agents can converge to suboptimal strategies that exploit each other's weaknesses rather than learning robust play. For example, if one agent learns a specific flawed pattern, the opponent learns to exploit only that pattern, creating a fragile equilibrium that fails against other opponents.

**Solution**: We adopted a curriculum approach—starting with random opponents to establish basic competence before considering stronger opponents. This provides a stable learning signal and ensures the agent learns fundamental chess principles.

### 5.3 Challenge: Credit Assignment in Long Games

**Problem**: Chess games can last many moves, making it difficult to assign credit to individual actions.

**Solution**:
- Used GAE with λ=0.95 to balance bias-variance tradeoff
- Applied reward shaping with material advantage to provide intermediate feedback
- Kept shaping rewards small (±0.05) to not overshadow win/loss signals

### 5.4 Challenge: Training Stability

**Problem**: Policy gradient methods can exhibit high variance and unstable training.

**Solution**:
- PPO's clipped objective prevents destructive large updates
- Advantage normalization reduces variance
- Gradient clipping (max norm 0.5) prevents exploding gradients
- Entropy bonus encourages exploration and prevents premature convergence

### 5.5 Lessons Learned

1. **Start Simple**: Training against random opponents before self-play provides a stable learning signal
2. **Sparse Rewards Work**: Heavy reward shaping can lead to unintended behaviors; win/loss rewards are sufficient
3. **Action Masking is Essential**: Without masking, the agent wastes capacity learning which moves are illegal
4. **PPO is Robust**: Default hyperparameters work well without extensive tuning
5. **Opponent Matters**: Self-play can lead to degenerate strategies; curriculum learning with progressively stronger opponents is more reliable



## 6. Case Studies of Selected Self-Play Games

This section analyzes representative games where the trained PPO agent plays against itself (self-play with stochastic policy sampling) to demonstrate the learned strategies and decision-making patterns.

<img src="screenshots/20251130_220002_self_play_stochastic/game1_move030.png" alt="MiniChess Board" width="400">

Figure 3: Example of Game 1 at move 30

### 6.1 Game 1: Extended Tactical Battle (31 moves)

**Initial Position**:
```
  a b c d e
5 r n b q k    (Silver - PPO)
4 p p p p p
3 . . . . .
2 P P P P P
1 R N B Q K    (Gold - PPO)
```

**Game Progression** (PPO Gold vs PPO Silver):
```
Move 0: Initial position
Move 1: Gold c2 → c3
Move 2: Silver d4 → d3
Move 3: Gold d1 → c2
Move 4: Silver d5 → d4
Move 5: Gold c2 → d3
Move 6: Silver d4 → e3
Move 7: Gold d3 → d4
Move 8: Silver e3 → d2
Move 9: Gold d4 → d2
Move 10: Silver a4 → a3
Move 11: Gold d2 → e3
Move 12: Silver a5 → a4
Move 13: Gold b2 → b3
Move 14: Silver a4 → a5
Move 15: Gold e3 → d2
Move 16: Silver a5 → a4
Move 17: Gold c1 → a3
Move 18: Silver a4 → a3
Move 19: Gold d2 → c1
Move 20: Silver a3 → a2
Move 21: Gold c1 → d2
Move 22: Silver e4 → e3
Move 23: Gold d2 → e3
Move 24: Silver a2 → d2
Move 25: Gold e3 → d2
Move 26: Silver e5 → e4
Move 27: Gold a1 → a4
Move 28: Silver e4 → d3
Move 29: Gold a4 → a3
Move 30: Silver d3 → d4
Move 31: Gold c3 → d4
Result: Gold wins! (captured Silver King)
```

**Analysis**: This game demonstrates the agent's ability to play extended tactical sequences. Gold successfully defended against Silver's deep pawn invasion, then activated the Rook to create threats. The final King capture came from a humble pawn, showing the agent learned that any piece can deliver the winning blow.

### 6.2 Game 2: Quick Tactical Victory (7 moves)

**Game Progression**:
```
Move 1:  Gold c2→c3    (Standard center opening)
Move 2:  Silver d4→d3  (Aggressive counter)
Move 3:  Gold d1→c2    (Queen development)
Move 4:  Silver d5→d4  (Pawn chain advance)
Move 5:  Gold c3→d4    (Pawn captures, opens lines)
Move 6:  Silver e4→e3  (Pawn advance, but leaves King exposed)
Move 7:  Gold d4→e5    (Pawn captures Silver King!)
```

**Analysis**: A rapid tactical finish. Gold's pawn on d4 found an immediate path to the Silver King after Silver's e4→e3 left the King undefended. This demonstrates the agent's learned ability to recognize and exploit tactical opportunities immediately.

### 6.3 Game 3: Piece Coordination Victory (11 moves)

**Game Progression**:
```
Move 1:  Gold c2→c3    (Center control)
Move 2:  Silver a4→a3  (Flank pawn advance - suboptimal)
Move 3:  Gold c3→d4    (Captures center)
Move 4:  Silver d5→d4  (Recaptures)
Move 5:  Gold d1→c2    (Queen to active square)
Move 6:  Silver d4→e3  (Pawn pushes forward)
Move 7:  Gold d2→e3    (Pawn captures)
Move 8:  Silver a5→a4  (Continues flank play)
Move 9:  Gold c2→c3    (Queen repositions)
Move 10: Silver a3→b2  (Pawn threatens but too slow)
Move 11: Gold c3→e5    (Queen captures Silver King!)
```

**Analysis**: Gold demonstrated superior piece coordination, keeping the Queen active and mobile while Silver's flank pawn advances (a4→a3, a5→a4) failed to create meaningful threats. The Queen's final move to e5 captured the King directly, showcasing the agent's understanding that active pieces beat passive pawn pushes.

### 6.4 Behavioral Patterns Identified

| Pattern | Frequency | Description |
|--|--|-|
| Center Pawn Opening | Very High | c2→c3 is the most common first move |
| Queen Development | High | Early Queen activation (d1→c2) for central control |
| King Hunting | High | Actively seeks paths to capture opponent's King |
| Tactical Exploitation | High | Recognizes when opponent's King is exposed |
| Pawn Captures | Medium | Uses pawns for captures and King attacks |
| Material Awareness | Medium | Trades advantageously when possible |

### 6.5 Key Strategic Insights

1. **First-Mover Advantage**: Gold (first player) won all three analyzed games, suggesting the agent learned to leverage tempo effectively.

2. **Direct King Attacks**: Rather than accumulating material, the agent prioritizes direct attacks on the King—consistent with the reward function emphasizing King capture.

3. **Flexible Piece Usage**: Winning moves came from different pieces (pawn in Games 1 & 2, Queen in Game 3), showing the agent doesn't rely on a single winning pattern.

4. **Punishing Passive Play**: When Silver made suboptimal moves (like flank pawn advances), Gold quickly exploited the tempo loss.



## 7. Conclusion and Future Work

### 7.1 Summary

We successfully implemented a PPO-based reinforcement learning agent for MiniChess that:
- Achieves **>90% win rate** against random opponents
- Makes **100% legal moves** through action masking
- Demonstrates **strategic gameplay** including tactical captures and King attacks
- Learns **symmetric play** for both Gold and Silver roles

### 7.2 Key Contributions

1. **Effective State Representation**: Symmetric encoding enables single model for both colors
2. **Robust Training Pipeline**: PPO with GAE provides stable learning
3. **Action Masking**: Ensures legal move generation without post-hoc filtering

### 7.3 Limitations

- Trained primarily against random opponents (limited strategic depth)
- No explicit search or planning (pure policy network)
- Small network may limit representational capacity

### 7.4 Future Work

1. **Self-Play Training**: Train against copies of itself to develop deeper strategies
2. **MCTS Integration**: Combine PPO policy with Monte Carlo Tree Search for lookahead
3. **Curriculum Learning**: Progressive difficulty from random → weak → strong opponents
4. **Transfer Learning**: Apply learned features to full-size chess



## References

### Foundational Work

1. Bellman, R. (1957). Dynamic Programming. Princeton University Press.

2. Puterman, M. L. (1994). Markov Decision Processes: Discrete Stochastic Dynamic Programming. Wiley.

3. Sutton, R. S. (1988). Learning to Predict by the Methods of Temporal Differences. *Machine Learning*, 3(1), 9-44.

4. Watkins, C. J., & Dayan, P. (1992). Q-Learning. *Machine Learning*, 8(3-4), 279-292.

5. Williams, R. J. (1992). Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning. *Machine Learning*, 8(3-4), 229-256.

6. Konda, V. R., & Tsitsiklis, J. N. (2000). Actor-Critic Algorithms. *NeurIPS*.

7. Mnih, V., et al. (2015). Human-Level Control Through Deep Reinforcement Learning. *Nature*, 518(7540), 529-533.

8. Van Hasselt, H., Guez, A., & Silver, D. (2016). Deep Reinforcement Learning with Double Q-Learning. *AAAI*.

9. Wang, Z., et al. (2016). Dueling Network Architectures for Deep Reinforcement Learning. *ICML*.

10. Mnih, V., et al. (2016). Asynchronous Methods for Deep Reinforcement Learning. *ICML*.

11. Schulman, J., et al. (2015). Trust Region Policy Optimization. *ICML*.

12. Lillicrap, T. P., et al. (2016). Continuous Control with Deep Reinforcement Learning. *ICLR*.

13. Schulman, J., et al. (2016). High-Dimensional Continuous Control Using Generalized Advantage Estimation. *ICLR*.

14. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal Policy Optimization Algorithms. *arXiv preprint arXiv:1707.06347*.

15. Tesauro, G. (1995). Temporal Difference Learning and TD-Gammon. *Communications of the ACM*, 38(3), 58-68.

16. Silver, D., et al. (2016). Mastering the Game of Go with Deep Neural Networks and Tree Search. *Nature*, 529(7587), 484-489.

17. Silver, D., et al. (2017). Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm. *arXiv preprint arXiv:1712.01815*.

18. Berner, C., et al. (2019). Dota 2 with Large Scale Deep Reinforcement Learning. *arXiv preprint arXiv:1912.06680*.

19. Schrittwieser, J., et al. (2020). Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model. *Nature*, 588(7839), 604-609.



## Appendix A: Hyperparameter Sensitivity

| Parameter | Tested Range | Best Value | Impact |
|--|--|--|--|
| Learning Rate | 1e-4 to 1e-3 | 3e-4 | High |
| Clip Epsilon | 0.1 to 0.3 | 0.2 | Medium |
| GAE Lambda | 0.9 to 0.99 | 0.95 | Medium |
| Entropy Coef | 0.001 to 0.1 | 0.01 | Low |

## Appendix B: How to Run the Code

Put `minichess_env.py`, `agent_likai.py` and `model_likai.pth` under the same path.