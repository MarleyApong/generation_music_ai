import tensorflow as tf
from tensorflow.keras import layers, Model
import numpy as np
from pathlib import Path

class AfricanRhythmGenerator(Model):
    def __init__(self, num_instruments=3, seq_length=64, latent_dim=128):
        super().__init__()
        self.num_instruments = num_instruments
        self.seq_length = seq_length
        self.latent_dim = latent_dim
        
        # Architecture du modèle - Beaucoup plus simple et adaptée
        self.model = tf.keras.Sequential([
            layers.LSTM(256, return_sequences=True, 
                       input_shape=(seq_length, num_instruments)),
            layers.Dropout(0.3),
            layers.LSTM(128, return_sequences=True),
            layers.Dropout(0.3),
            layers.LSTM(64),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(num_instruments * seq_length, activation='sigmoid'),
            layers.Reshape((seq_length, num_instruments))
        ])
    
    def call(self, inputs):
        return self.model(inputs)
    
    def train(self, dataset_path, epochs=100, batch_size=32):
        """Entraîne le modèle sur le dataset multi-instruments"""
        # Chargement des données
        data_dict = np.load(dataset_path, allow_pickle=True).item()
        X = data_dict['X']
        y = data_dict['y']
        
        print(f"🎵 Début de l'entraînement sur {len(X)} séquences")
        print(f"📊 Forme des données : {X.shape}")
        
        if len(X) == 0:
            print("❌ Aucune donnée d'entraînement!")
            return None
        
        # Ajuster dynamiquement l'architecture du modèle en fonction des données
        seq_length = X.shape[1]
        num_instruments = X.shape[2]
        
        print(f"🔧 Ajustement du modèle: seq_length={seq_length}, num_instruments={num_instruments}")
        
        # Recréer le modèle avec la bonne forme d'entrée
        self.model = tf.keras.Sequential([
            layers.LSTM(256, return_sequences=True, 
                    input_shape=(seq_length, num_instruments)),
            layers.Dropout(0.3),
            layers.LSTM(128, return_sequences=True),
            layers.Dropout(0.3),
            layers.LSTM(64),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(num_instruments * seq_length, activation='sigmoid'),
            layers.Reshape((seq_length, num_instruments))
        ])
        
        # Compilation du modèle
        self.model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        # Ajuster validation_split en fonction de la quantité de données
        validation_split = 0.2 if len(X) > 5 else 0.0
        
        # Entraînement
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=min(batch_size, len(X)),
            validation_split=validation_split,
            verbose=1
        )
        
        return history
    
    def generate(self, seed_sequence, length=64, creativity=0.6):
        """
        Génère une nouvelle séquence à partir d'une seed
        seed_sequence: forme [seq_length, num_instruments]
        """
        generated = seed_sequence.copy()
        
        for i in range(length):
            # Prédire le prochain step
            last_sequence = generated[-self.seq_length:]
            if len(last_sequence) < self.seq_length:
                # Padding si nécessaire
                padding = np.zeros((self.seq_length - len(last_sequence), 
                                  self.num_instruments))
                last_sequence = np.vstack([padding, last_sequence])
            
            prediction = self.model.predict(last_sequence[np.newaxis, :, :], 
                                          verbose=0)[0]
            
            # Ajouter de la créativité (aléatoire)
            if creativity > 0:
                noise = np.random.normal(0, creativity, prediction.shape)
                prediction = np.clip(prediction + noise, 0, 1)
            
            generated = np.vstack([generated, prediction])
        
        return generated
    
    def save_model(self, path):
        """Sauvegarde le modèle entier"""
        self.model.save(path)
        print(f"✅ Modèle sauvegardé : {path}")
    
    def load_model(self, path):
        """Charge un modèle existant"""
        self.model = tf.keras.models.load_model(path)
        print(f"✅ Modèle chargé : {path}")

# Fonction pour créer un seed à partir des patterns existants
def create_seed_from_patterns(dataset_path, seq_length=64):
    """Crée une séquence initiale pour la génération"""
    data_dict = np.load(dataset_path, allow_pickle=True).item()
    X = data_dict['X']
    
    # Prendre une séquence au hasard dans le dataset
    random_idx = np.random.randint(0, len(X))
    return X[random_idx]