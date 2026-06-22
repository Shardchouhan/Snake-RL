import torch
import random
import numpy as np
from collections import deque
from game_gui import SnakeGameGUI, Direction, Point
from model import Linear_QNet, QTrainer
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk

MAX_MEMORY = 100_000
BATCH_SIZE = 1000
LR = 0.0008

class ProgressWindow:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("RL Snake - Training Progress")
        self.root.geometry("1000x700")
        
        # Create main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Statistics frame
        stats_frame = ttk.LabelFrame(main_frame, text="Training Statistics", padding="10")
        stats_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        self.current_game_label = ttk.Label(stats_frame, text="Current Game: 0", font=("Arial", 12, "bold"))
        self.current_game_label.grid(row=0, column=0, padx=10)
        
        self.current_score_label = ttk.Label(stats_frame, text="Current Score: 0", font=("Arial", 12))
        self.current_score_label.grid(row=0, column=1, padx=10)
        
        self.best_score_label = ttk.Label(stats_frame, text="Best Score: 0", font=("Arial", 12, "bold"))
        self.best_score_label.grid(row=0, column=2, padx=10)
        
        self.avg_score_label = ttk.Label(stats_frame, text="Average Score: 0.00", font=("Arial", 12))
        self.avg_score_label.grid(row=0, column=3, padx=10)
        
        self.epsilon_label = ttk.Label(stats_frame, text="Epsilon: 80", font=("Arial", 12))
        self.epsilon_label.grid(row=1, column=0, padx=10)
        
        self.memory_label = ttk.Label(stats_frame, text="Memory Size: 0", font=("Arial", 12))
        self.memory_label.grid(row=1, column=1, padx=10)
        
        self.recent_scores_label = ttk.Label(stats_frame, text="Recent 5 Games: [0, 0, 0, 0, 0]", font=("Arial", 12))
        self.recent_scores_label.grid(row=1, column=2, columnspan=2, padx=10)
        
        # Progress frame
        progress_frame = ttk.LabelFrame(main_frame, text="Training Progress", padding="10")
        progress_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)
        
        # Create matplotlib figure
        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(12, 4))
        self.fig.patch.set_facecolor('#f0f0f0')
        
        # Score progression plot
        self.ax1.set_title('Score Progression')
        self.ax1.set_xlabel('Game Number')
        self.ax1.set_ylabel('Score')
        self.ax1.grid(True, alpha=0.3)
        
        # Moving average plot
        self.ax2.set_title('Moving Average (Last 10 Games)')
        self.ax2.set_xlabel('Game Number')
        self.ax2.set_ylabel('Average Score')
        self.ax2.grid(True, alpha=0.3)
        
        # Embed matplotlib in tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, master=progress_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Control frame
        control_frame = ttk.Frame(main_frame)
        control_frame.grid(row=2, column=0, columnspan=2, pady=10)
        
        self.start_button = ttk.Button(control_frame, text="Start Training", command=self.start_training)
        self.start_button.grid(row=0, column=0, padx=5)
        
        self.pause_button = ttk.Button(control_frame, text="Pause", command=self.pause_training, state="disabled")
        self.pause_button.grid(row=0, column=1, padx=5)
        
        self.quit_button = ttk.Button(control_frame, text="Quit", command=self.quit_training)
        self.quit_button.grid(row=0, column=2, padx=5)
        
        # Data storage
        self.scores = []
        self.moving_averages = []
        self.recent_scores = deque(maxlen=5)
        self.training = False
        self.agent = None
        self.game = None
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(1, weight=1)
    
    def update_display(self, game_num, score, best_score, avg_score, epsilon, memory_size):
        self.current_game_label.config(text=f"Current Game: {game_num}")
        self.current_score_label.config(text=f"Current Score: {score}")
        self.best_score_label.config(text=f"Best Score: {best_score}")
        self.avg_score_label.config(text=f"Average Score: {avg_score:.2f}")
        self.epsilon_label.config(text=f"Epsilon: {epsilon}")
        self.memory_label.config(text=f"Memory Size: {memory_size}")
        self.recent_scores_label.config(text=f"Recent 5 Games: {list(self.recent_scores)}")
        
        # Update plots
        self.scores.append(score)
        
        # Calculate moving average
        if len(self.scores) >= 10:
            moving_avg = np.mean(self.scores[-10:])
            self.moving_averages.append(moving_avg)
        elif len(self.scores) > 0:
            moving_avg = np.mean(self.scores)
            self.moving_averages.append(moving_avg)
        
        # Update score progression plot
        self.ax1.clear()
        self.ax1.plot(range(1, len(self.scores) + 1), self.scores, 'b-', alpha=0.7, label='Score')
        self.ax1.axhline(y=best_score, color='r', linestyle='--', alpha=0.7, label=f'Best: {best_score}')
        self.ax1.set_title('Score Progression')
        self.ax1.set_xlabel('Game Number')
        self.ax1.set_ylabel('Score')
        self.ax1.legend()
        self.ax1.grid(True, alpha=0.3)
        
        # Update moving average plot
        self.ax2.clear()
        if len(self.moving_averages) > 0:
            x_range = range(10, len(self.moving_averages) * 10 + 1, 10) if len(self.moving_averages) > 1 else [10]
            self.ax2.plot(x_range, self.moving_averages, 'g-', linewidth=2, label='10-Game Moving Average')
        self.ax2.set_title('Moving Average (Last 10 Games)')
        self.ax2.set_xlabel('Game Number')
        self.ax2.set_ylabel('Average Score')
        self.ax2.legend()
        self.ax2.grid(True, alpha=0.3)
        
        self.canvas.draw()
        self.root.update()
    
    def start_training(self):
        if not self.training:
            self.training = True
            self.start_button.config(state="disabled")
            self.pause_button.config(state="normal")
            
            # Initialize agent and game
            self.agent = Agent()
            self.game = SnakeGameGUI()
            
            # Start training
            self.train_agent()
    
    def pause_training(self):
        self.training = False
        self.start_button.config(state="normal")
        self.pause_button.config(state="disabled")
    
    def quit_training(self):
        self.training = False
        if self.game:
            try:
                self.game.close()
            except:
                pass
        self.root.quit()
    
    def train_agent(self):
        plot_scores = []
        total_score = 0
        record = 0
        
        try:
            while self.training:
                # get old state
                state_old = self.agent.get_state(self.game)

                # get move
                final_move = self.agent.get_action(state_old)

                # perform move and get new state
                reward, done, score = self.game.play_step(final_move)
                state_new = self.agent.get_state(self.game)

                # train short memory
                self.agent.train_short_memory(state_old, final_move, reward, state_new, done)

                # remember
                self.agent.remember(state_old, final_move, reward, state_new, done)

                if done:
                    # train long memory
                    self.game.reset()
                    self.agent.n_games += 1
                    self.agent.train_long_memory()

                    if score > record:
                        record = score
                        self.agent.model.save()

                    # Update statistics
                    plot_scores.append(score)
                    total_score += score
                    mean_score = total_score / self.agent.n_games
                    self.recent_scores.append(score)
                    
                    # Update display
                    self.update_display(
                        self.agent.n_games, 
                        score, 
                        record, 
                        mean_score,
                        self.agent.epsilon,
                        len(self.agent.memory)
                    )
                    
                    print(f'Game {self.agent.n_games} - Score: {score} - Record: {record} - Avg: {mean_score:.2f}')
                    
        except Exception as e:
            print(f"Training error: {e}")
        finally:
            if self.game:
                try:
                    self.game.close()
                except:
                    pass
            self.training = False
            self.start_button.config(state="normal")
            self.pause_button.config(state="disabled")


class Agent:

    def __init__(self):
        self.n_games = 0
        self.epsilon = 0 # randomness
        self.gamma = 0.86 # discount rate
        self.memory = deque(maxlen=MAX_MEMORY) # popleft()
        self.model = Linear_QNet(11, 256, 3)
        self.trainer = QTrainer(self.model, lr=LR, gamma=self.gamma)

    def get_state(self, game):
        head = game.snake[0]
        point_l = Point(head.x - 20, head.y)
        point_r = Point(head.x + 20, head.y)
        point_u = Point(head.x, head.y - 20)
        point_d = Point(head.x, head.y + 20)
        
        dir_l = game.direction == Direction.LEFT
        dir_r = game.direction == Direction.RIGHT
        dir_u = game.direction == Direction.UP
        dir_d = game.direction == Direction.DOWN

        state = [
            # Danger straight
            (dir_r and game.is_collision(point_r)) or 
            (dir_l and game.is_collision(point_l)) or 
            (dir_u and game.is_collision(point_u)) or 
            (dir_d and game.is_collision(point_d)),

            # Danger right
            (dir_u and game.is_collision(point_r)) or 
            (dir_d and game.is_collision(point_l)) or 
            (dir_l and game.is_collision(point_u)) or 
            (dir_r and game.is_collision(point_d)),

            # Danger left
            (dir_d and game.is_collision(point_r)) or 
            (dir_u and game.is_collision(point_l)) or 
            (dir_r and game.is_collision(point_u)) or 
            (dir_l and game.is_collision(point_d)),
            
            # Move direction
            dir_l,
            dir_r,
            dir_u,
            dir_d,
            
            # Food location 
            game.food.x < game.head.x,  # food left
            game.food.x > game.head.x,  # food right
            game.food.y < game.head.y,  # food up
            game.food.y > game.head.y  # food down
            ]

        return np.array(state, dtype=int)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(self.memory, BATCH_SIZE)
        else:
            mini_sample = self.memory

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state, train_mode = True):
        # random moves: tradeoff exploration / exploitation
        
        self.epsilon = 80 - self.n_games if train_mode else 0
        
        final_move = [0,0,0]
        if random.randint(0, 200) < self.epsilon:
            move = random.randint(0, 2)
            final_move[move] = 1
        else:
            state0 = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state0)
            move = torch.argmax(prediction).item()
            final_move[move] = 1

        return final_move


if __name__ == '__main__':
    try:
        app = ProgressWindow()
        app.root.mainloop()
    except KeyboardInterrupt:
        print("Program interrupted by user")