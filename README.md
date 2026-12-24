<div align="center">

# 🥊 Street Fighter II AI Bot

**A neural-network player that predicts its next move from the game state.**

[![Python](https://img.shields.io/badge/Python-3.7%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/ML-TensorFlow%20%2F%20Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![scikit-learn](https://img.shields.io/badge/Features-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

</div>

The project contains an MLP-based bot, its training data, and saved model artifacts. The bot turns a 13-value player/game-state feature vector into one of eight actions.

## ✨ Project files

| File | Description |
| --- | --- |
| `mlp_bot.py` | Feature processing, model training/loading, and action prediction |
| `game_moves.csv` | Collected examples used to train the model |
| `mlp_model.h5` | Saved Keras model |
| `mlp_scaler.joblib` | Feature scaler paired with the saved model |
| `requirements.txt` | Core Python data and ML dependencies |
| `report.docx` | Project report |

## 🧠 How it works

The model reads player health, positions, movement states, and distance between players. It scales those features and predicts one of these actions:

`move_left` · `move_right` · `r_attack` · `special_move_1` · `special_move_2` · `special_move_3` · `fire_move` · `spinning_move`

Its network uses three fully connected hidden layers (128, 256, and 128 units), ReLU activations, dropout, and an eight-class softmax output.

## 🚀 Getting started

### 1. Clone the repository

```bash
git clone https://github.com/NooranIshtiaq/Street-Fighter-II-AI-Game-Bot.git
cd Street-Fighter-II-AI-Game-Bot
```

### 2. Install dependencies

```bash
python -m venv .venv
```

Activate the environment, then install the listed packages and TensorFlow:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
python -m pip install tensorflow
```

> **Note:** `mlp_bot.py` imports `Command` and `Buttons` from the game runtime. Those modules and the emulator/game integration are not included in this repository; provide them from a compatible runtime to use the bot in gameplay.

## 🎮 Using the bot

`MLPBot` loads `mlp_model.h5` and `mlp_scaler.joblib` when available. If loading fails, it attempts to train from `game_moves.csv` and save a model and scaler. The class is designed to be called by the game runtime; `mlp_bot.py` is not a standalone launcher.

From the compatible runtime, create the bot and pass the current game state and player identifier to `fight`:

```python
bot = MLPBot()
command = bot.fight(current_game_state, player="1")
```

The returned command contains the predicted button states for the requested player.

## 📚 Training data

The CSV is expected to include these columns:

`p1_health`, `p2_health`, `p1_x`, `p1_y`, `p2_x`, `p2_y`, `p1_jumping`, `p1_crouching`, `p2_jumping`, `p2_crouching`, `p1_in_move`, `p2_in_move`, `distance`, and `action_taken`.

Training uses an 80/20 training/validation split, a maximum of 50 epochs, and early stopping based on validation accuracy. The best validation model is saved as `mlp_model.h5`; the fitted feature scaler is saved as `mlp_scaler.joblib`.

## ⚠️ Notes

- Keep the model and scaler together: predictions use the scaler fitted during training.
- If TensorFlow reports oneDNN-related issues, the bot sets `TF_ENABLE_ONEDNN_OPTS=0` before importing TensorFlow.
- The repository does not include a game ROM, emulator prerequisites, or the external game API modules.
