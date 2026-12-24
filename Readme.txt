# AI Game Bot Project

This project implements an AI bot for a fighting game using machine learning. The bot uses a Multi-Layer Perceptron (MLP) neural network to learn and make decisions during gameplay.

## Project Structure
AI Project/
├── gamebot-competition-master/
│   ├── PythonAPI/           # Python implementation
│   ├── JavaAPI/            # Java implementation
│   ├── single-player/      # Single player mode
│   └── two-players/        # Two players mode
└── bizhawk_prereqs.exe     # Required emulator prerequisites

## Prerequisites

1. Python 3.7 or higher
2. BizHawk Emulator (prerequisites included in `bizhawk_prereqs.exe`)
3. Git (for cloning the repository)

## Installation

1. **Install Python Dependencies**
   ```bash
   cd gamebot-competition-master/PythonAPI
   pip install -r requirements.txt
   ```

2. **Install BizHawk Emulator**
   - Run `bizhawk_prereqs.exe` from the root directory
   - Follow the installation wizard instructions

## Required Python Packages

The project requires the following Python packages:
- pandas >= 1.3.0
- numpy >= 1.19.0
- scikit-learn >= 0.24.0
- joblib >= 1.0.0
- tensorflow (latest version)
- logging (built-in)

## Running the Bot

1. **Training Mode**
   ```bash
   cd gamebot-competition-master/PythonAPI
   python mlp_bot.py
   ```
   This will:
   - Load existing training data from `game_moves.csv`
   - Train the MLP model if no existing model is found
   - Save the trained model as `mlp_model.h5`
   - Save the scaler as `mlp_scaler.joblib`

2. **Playing Mode**
   - Launch BizHawk Emulator
   - Load your game ROM
   - The bot will automatically connect and start playing

## Model Architecture

The bot uses a neural network with the following architecture:
- Input Layer: Game state features
- Hidden Layer 1: 128 neurons (ReLU activation)
- Dropout (0.3)
- Hidden Layer 2: 256 neurons (ReLU activation)
- Dropout (0.3)
- Hidden Layer 3: 128 neurons (ReLU activation)
- Dropout (0.3)
- Output Layer: Action probabilities (Softmax activation)

## Data Collection

The bot automatically collects training data during gameplay:
- Game state information
- Player positions
- Health values
- Actions taken
- Distance between players

Data is saved in `game_moves.csv` for future training.

## Troubleshooting

1. **TensorFlow Issues**
   - If you encounter TensorFlow-related errors, ensure you have the correct CUDA version installed
   - Set environment variable: `TF_ENABLE_ONEDNN_OPTS=0`

2. **Emulator Connection Issues**
   - Ensure BizHawk is properly installed
   - Check if the game ROM is loaded correctly
   - Verify the controller settings in BizHawk

