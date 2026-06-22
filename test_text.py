import torch
from agent_text import Agent
from game_text import SnakeGameAI

def test():
    total_games = 5
    games = 0
    scores = 0
    agent = Agent()
    
    # Try to load a saved model, if it exists
    try:
        agent.model.load_state_dict(torch.load('model/model3.pth'))
        agent.model.eval()
        print("Loaded saved model")
    except FileNotFoundError:
        print("No saved model found, using untrained agent")
    
    game = SnakeGameAI()

    print(f"Testing agent for {total_games} games...")
    print("Watch the agent play in the terminal!\n")
    
    while games < total_games:
        state = agent.get_state(game)
        agent.epsilon = 0  # No random moves during testing
        final_move = agent.get_action(state, False)
        reward, done, score = game.play_step(final_move)

        if done:
            print(f"Game {games + 1} - Score: {score}")
            games += 1
            scores += score
            game.reset()
            
            if games < total_games:
                input("Press Enter to continue to next game...")
    
    print(f"\nTest Results:")
    print(f"Average Score: {scores/(games):.2f}")
    print(f"Best Score: {max(scores, score)}")

if __name__ == "__main__":
    test()
