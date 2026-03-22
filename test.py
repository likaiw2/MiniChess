import MiniChessRandomAgent as RandomAgent
import match_runner as match_runner
import Wang_Agent

if __name__ == "__main__":
    agent1 = Wang_Agent.Agent(model_path="/Users/wanglikai/Files/Study/Lehigh/ECE-440/HW/440-final/Wang_model.pth")
    # agent2 = LikaiWang_Agent.Agent()
    agent2 = RandomAgent.Agent()
    winner, reason = match_runner.play_game(agent1, agent2)
