# RL Snake Game

A Reinforcement Learning implementation of the classic Snake game using Deep Q-Learning with real-time progress tracking and visualization.

## Project Structure

### Core Files
- `agent1.py` - Original agent with pygame GUI (requires pygame)
- `game.py` - Original pygame-based game implementation
- `model.py` - Neural network model and Q-learning trainer
- `test.py` - Original test script (requires pygame)
- `model/` - Directory to save trained models

### Enhanced Versions (Recommended)
- `agent_progress.py` - **🌟 MAIN VERSION** - GUI with real-time progress tracking dashboard
- `game_gui.py` - GUI game implementation using tkinter
- `agent_gui.py` - Simple GUI version without progress tracking
- `agent_text.py` - Text-based version (works without pygame)
- `game_text.py` - Text-based game implementation
- `test_text.py` - Test script for text-based version

## Requirements

- Python 3.8+
- PyTorch
- NumPy
- Matplotlib (for progress tracking)
- Tkinter (usually included with Python)

## Quick Start (Recommended)

### 🚀 Option 1: Progress Tracking Version (Best Experience)

1. Install dependencies:
```bash
pip install torch numpy matplotlib
```

2. Run with progress tracking:
```bash
python agent_progress.py
```

**Features:**
- 📊 Real-time training dashboard
- 📈 Live score graphs and statistics
- 🎮 Separate game window with graphics
- 📉 Moving average tracking
- ⏸️ Pause/resume controls

### 🎮 Option 2: Simple GUI Version

1. Install dependencies:
```bash
pip install torch numpy
```

2. Run simple GUI:
```bash
python agent_gui.py
```

### 💻 Option 3: Terminal Version

1. Install dependencies:
```bash
pip install torch numpy
```

2. Run terminal version:
```bash
python agent_text.py
```

### 🎯 Option 4: Original Pygame Version

1. Install dependencies:
```bash
pip install pygame torch numpy
```

2. Run original version:
```bash
python agent1.py
```

## How It Works

### Q-Learning Algorithm
The agent uses Deep Q-Learning to learn optimal snake movements:

- **State Representation**: 11 boolean values representing:
  - Danger straight ahead
  - Danger to the right
  - Danger to the left
  - Current movement direction (4 values)
  - Food location relative to head (4 values)

- **Actions**: 3 possible moves:
  - [1, 0, 0] - Go straight
  - [0, 1, 0] - Turn right
  - [0, 0, 1] - Turn left

- **Rewards**:
  - +10 for eating food
  - -10 for game over (collision or timeout)
  - 0 for regular moves

### Neural Network Architecture
- Input layer: 11 neurons (state)
- Hidden layer: 256 neurons
- Output layer: 3 neurons (Q-values for each action)

### Training Parameters
- Learning rate: 0.0008
- Discount factor (gamma): 0.86
- Memory size: 100,000 experiences
- Batch size: 1,000
- Epsilon (exploration): Starts at 80, decreases with games

## Game Display

### 🎮 GUI Version (Progress Tracking)
- **Game Window**: Blue snake with light blue body, red food, black background
- **Progress Dashboard**: Real-time statistics and graphs
- **Controls**: Start/Pause/Quit buttons
- **Score Display**: Live score updates in both windows

### 🎮 Simple GUI Version
- Blue snake with darker blue head
- Red food circles
- Black background
- Score displayed at bottom

### 💻 Text-based Version
- `.` = Empty space
- `F` = Food
- `S` = Snake body
- `H` = Snake head

The game displays in the terminal with score and current direction.

### 🎯 Pygame Version
- Blue snake with darker blue head
- Red food
- Black background
- Score displayed in top-left corner

## Training Process

1. **Exploration**: Agent starts with high epsilon (80) for random moves
2. **Learning**: Agent learns from both short-term and long-term memory
3. **Exploitation**: As epsilon decreases, agent relies more on learned Q-values
4. **Model Saving**: Best performing model is saved automatically

## Performance Metrics

### 📊 Progress Tracking Dashboard Shows:
- **Current Game**: Live game counter
- **Current Score**: Real-time score
- **Best Score**: All-time record
- **Average Score**: Running average
- **Epsilon**: Current exploration rate
- **Memory Size**: Experience replay buffer size
- **Recent 5 Games**: Last 5 scores
- **Score Progression Graph**: Individual game scores over time
- **Moving Average Graph**: 10-game moving average trend

### 📈 Console Output:
```
Game 1 - Score: 0 - Record: 0 - Avg: 0.00
Game 2 - Score: 1 - Record: 1 - Avg: 0.50
Game 3 - Score: 0 - Record: 1 - Avg: 0.33
...
```

## 🎯 Performance Results

The agent has demonstrated significant learning:
- **Initial Performance**: 0-1 scores
- **After Training**: Consistent 20-30+ scores
- **Record Achievement**: 46+ points in single game
- **Improvement**: 4600%+ performance increase

## Notes

- **Progress tracking version** is recommended for best experience
- **GUI versions** work without pygame dependency issues
- **Text version** available for terminal-only environments
- **Models** are saved in `model/model3.pth`
- **Training** can be paused/resumed in progress version
- **Python 3.14 compatibility** ensured with tkinter-based versions

## Future Improvements

- ✅ **COMPLETED**: Added visualization of training progress
- ✅ **COMPLETED**: Real-time performance tracking
- 🔄 Add more sophisticated state representation
- 🔄 Implement Double Q-Learning or Dueling DQN
- 🔄 Implement curriculum learning
- 🔄 Add more reward shaping
- 🔄 Add multi-agent training
- 🔄 Export training data for analysis
"# Snake-RL" 
