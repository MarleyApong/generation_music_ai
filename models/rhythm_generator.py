import tensorflow as tf
from tensorflow.keras import layers, Model
import numpy as np
from pathlib import Path

class AfricanRhythmGenerator:
    def __init__(self):
        self.model = None
        self.seq_length = None
        self.num_instruments = None
        self.instrument_names = []
    
    def build_model(self, seq_length, num_instruments):
        self.seq_length = seq_length
        self.num_instruments = num_instruments
        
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
        
        self.model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        return self.model
    
    def train(self, dataset_path, epochs=100, batch_size=32):
        data_dict = np.load(dataset_path, allow_pickle=True).item()
        X = data_dict['X']
        y = data_dict['y']
        self.instrument_names = data_dict.get('instruments', [])
        
        print(f"🎵 Début de l'entraînement sur {len(X)} séquences")
        print(f"📊 Forme des données : {X.shape}")
        print(f"🎸 Instruments détectés: {self.instrument_names}")
        
        if len(X) == 0:
            print("❌ Aucune donnée d'entraînement!")
            return None
        
        seq_length = X.shape[1]
        num_instruments = X.shape[2]
        
        print(f"🔧 Construction du modèle: seq_length={seq_length}, num_instruments={num_instruments}")
        self.build_model(seq_length, num_instruments)
        
        validation_split = 0.2 if len(X) > 5 else 0.0
        
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=min(batch_size, len(X)),
            validation_split=validation_split,
            verbose=1
        )
        
        return history
    
    def generate(self, seed_sequence, length=64, creativity=0.6):
        if self.model is None:
            print("❌ Modèle non initialisé. Veuillez d'abord entraîner le modèle.")
            return None
        
        generated = seed_sequence.copy()
        
        for i in range(length):
            last_sequence = generated[-self.seq_length:]
            if len(last_sequence) < self.seq_length:
                padding = np.zeros((self.seq_length - len(last_sequence), self.num_instruments))
                last_sequence = np.vstack([padding, last_sequence])
            
            prediction = self.model.predict(last_sequence[np.newaxis, :, :], verbose=0)[0]
            
            if creativity > 0:
                noise = np.random.normal(0, creativity, prediction.shape)
                prediction = np.clip(prediction + noise, 0, 1)
            
            generated = np.vstack([generated, prediction])
        
        return generated
    
    def save_model(self, path):
        """Sauvegarde le modèle entier"""
        if self.model is not None:
            # Sauvegarder le modèle TensorFlow
            self.model.save(path)
            
            # Sauvegarder les métadonnées séparément
            metadata = {
                'instrument_names': self.instrument_names,
                'seq_length': self.seq_length,
                'num_instruments': self.num_instruments
            }
            metadata_path = path + '.metadata.npy'
            np.save(metadata_path, metadata)
            
            print(f"✅ Modèle sauvegardé : {path}")
        else:
            print("❌ Aucun modèle à sauvegarder")

    def load_model(self, path):
        """Charge un modèle existant"""
        # Charger le modèle TensorFlow
        self.model = tf.keras.models.load_model(path)
        
        # Charger les métadonnées
        metadata_path = path + '.metadata.npy'
        if Path(metadata_path).exists():
            metadata = np.load(metadata_path, allow_pickle=True).item()
            self.instrument_names = metadata['instrument_names']
            self.seq_length = metadata['seq_length']
            self.num_instruments = metadata['num_instruments']
        else:
            # Valeurs par défaut si les métadonnées n'existent pas
            input_shape = self.model.layers[0].input_shape
            if isinstance(input_shape, list):
                input_shape = input_shape[0]
            
            self.seq_length = input_shape[1]
            self.num_instruments = input_shape[2]
            self.instrument_names = [f"instrument_{i}" for i in range(self.num_instruments)]
        
        print(f"✅ Modèle chargé : {path}")
        print(f"🎸 Instruments: {self.instrument_names}")
        
def create_seed_from_patterns(dataset_path, seq_length=64):
    data_dict = np.load(dataset_path, allow_pickle=True).item()
    X = data_dict['X']
    
    if len(X) > 0:
        random_idx = np.random.randint(0, len(X))
        return X[random_idx]
    else:
        print("❌ Aucune donnée dans le dataset")
        return None