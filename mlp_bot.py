import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os
# Set environment variable before importing tensorflow
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import joblib
from command import Command
from buttons import Buttons
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress TensorFlow warnings
tf.get_logger().setLevel('ERROR')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

class MLPBot:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.my_command = Command()
        self.buttn = Buttons()
        logger.info("Initializing MLP Bot...")
        self.load_model()
        
    def load_model(self):
        try:
            logger.info("Attempting to load existing model...")
            self.model = tf.keras.models.load_model('mlp_model.h5')
            self.scaler = joblib.load('mlp_scaler.joblib')
            logger.info("Successfully loaded existing model and scaler!")
        except:
            logger.info("No existing model found. Will train new model...")
            self.train_model()
    
    def train_model(self):
        logger.info("Starting model training...")
        # Load the collected game data
        df = pd.read_csv('game_moves.csv')
        logger.info(f"Loaded {len(df)} training examples")
        
        # Extract features and labels
        X = self.extract_features(df)
        y = self.extract_actions(df)
        logger.info(f"Extracted {X.shape[1]} features and {len(np.unique(y))} unique actions")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Create and compile the MLP model
        self.model = Sequential([
            Dense(128, activation='relu', input_shape=(X.shape[1],)),
            Dropout(0.3),
            Dense(256, activation='relu'),
            Dropout(0.3),
            Dense(128, activation='relu'),
            Dropout(0.3),
            Dense(len(np.unique(y)), activation='softmax')
        ])
        
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        logger.info("Model architecture created. Starting training...")
        
        # Set up callbacks
        early_stopping = EarlyStopping(
            monitor='val_accuracy',
            patience=10,  # Stop if no improvement for 10 epochs
            restore_best_weights=True,
            verbose=1
        )
        
        model_checkpoint = ModelCheckpoint(
            'mlp_model.h5',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
        
        # Train the model with early stopping
        history = self.model.fit(
            X_scaled, y,
            epochs=50,  # Maximum epochs, but will stop early if no improvement
            batch_size=32,
            validation_split=0.2,
            callbacks=[early_stopping, model_checkpoint],
            verbose=1
        )
        
        # Save scaler
        joblib.dump(self.scaler, 'mlp_scaler.joblib')
        
        # Log training results
        best_epoch = np.argmax(history.history['val_accuracy']) + 1
        best_accuracy = max(history.history['val_accuracy'])
        logger.info(f"Training completed!")
        logger.info(f"Best model found at epoch {best_epoch}")
        logger.info(f"Best validation accuracy: {best_accuracy:.4f}")
        logger.info(f"Final training accuracy: {history.history['accuracy'][-1]:.4f}")
    
    def extract_features(self, df):
        # Extract relevant features from game state
        features = []
        for _, row in df.iterrows():
            feature_vector = [
                row['p1_health'],
                row['p2_health'],
                row['p1_x'],
                row['p1_y'],
                row['p2_x'],
                row['p2_y'],
                row['p1_jumping'],
                row['p1_crouching'],
                row['p2_jumping'],
                row['p2_crouching'],
                row['p1_in_move'],
                row['p2_in_move'],
                row['distance']  # Adding distance as a feature
            ]
            features.append(feature_vector)
        return np.array(features)
    
    def extract_actions(self, df):
        # Convert action names to numerical indices
        action_map = {
            'move_left': 0,
            'move_right': 1,
            'r_attack': 2,
            'special_move_1': 3,
            'special_move_2': 4,
            'special_move_3': 5,
            'fire_move': 6,
            'spinning_move': 7
        }
        return df['action_taken'].map(action_map).values
    
    def action_to_button_states(self, action):
        # Reset buttons
        self.buttn = Buttons()
        
        # Map action index to button states
        if action == 0:  # move_left
            self.buttn.left = True
        elif action == 1:  # move_right
            self.buttn.right = True
        elif action == 2:  # r_attack
            self.buttn.down = True
            self.buttn.R = True
        elif action == 3:  # special_move_1
            self.buttn.right = True
            self.buttn.up = True
            self.buttn.Y = True
        elif action == 4:  # special_move_2
            self.buttn.right = True
            self.buttn.up = True
            self.buttn.B = True
        elif action == 5:  # special_move_3
            self.buttn.left = True
            self.buttn.up = True
            self.buttn.B = True
        elif action == 6:  # fire_move
            self.buttn.right = True
            self.buttn.Y = True
        elif action == 7:  # spinning_move
            self.buttn.left = True
            self.buttn.Y = True
    
    def fight(self, current_game_state, player):
        # Extract features from current game state
        features = self.extract_current_features(current_game_state, player)
        
        # Scale features
        features_scaled = self.scaler.transform([features])
        
        # Predict action
        action_probs = self.model.predict(features_scaled)[0]
        action = np.argmax(action_probs)
        
        # Log the prediction
        action_names = ['move_left', 'move_right', 'r_attack', 'special_move_1', 
                       'special_move_2', 'special_move_3', 'fire_move', 'spinning_move']
        logger.info(f"Player {player} predicted action: {action_names[action]} with confidence: {action_probs[action]:.4f}")
        
        # Convert action to button states
        self.action_to_button_states(action)
        
        # Set command based on player
        if player == "1":
            self.my_command.player_buttons = self.buttn
        else:
            self.my_command.player2_buttons = self.buttn
            
        return self.my_command
    
    def extract_current_features(self, game_state, player):
        if player == "1":
            p1 = game_state.player1
            p2 = game_state.player2
        else:
            p1 = game_state.player2
            p2 = game_state.player1
            
        # Calculate distance between players
        distance = abs(p1.x_coord - p2.x_coord)
            
        return [
            p1.health,
            p2.health,
            p1.x_coord,
            p1.y_coord,
            p2.x_coord,
            p2.y_coord,
            p1.is_jumping,
            p1.is_crouching,
            p2.is_jumping,
            p2.is_crouching,
            p1.is_player_in_move,
            p2.is_player_in_move,
            distance
        ] 