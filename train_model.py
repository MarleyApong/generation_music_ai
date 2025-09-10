import tensorflow as tf
from tensorflow.keras import layers, Model
import numpy as np
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')  # Utiliser le backend non interactif
import matplotlib.pyplot as plt
import json

def train_multi_instrument_model(epochs=100):
    """Entraîne le modèle multi-instruments"""
    # Initialisation
    from models.rhythm_generator import AfricanRhythmGenerator
    rhythm_gen = AfricanRhythmGenerator()

    # Chemin vers le dataset
    dataset_path = "datasets/multi_training_data.npy"
    
    if not Path(dataset_path).exists():
        print(f"❌ Dataset non trouvé: {dataset_path}")
        print("Veuillez d'abord exécuter: python main.py --mode preprocess")
        return None
    
    # Étape 2 : Entraînement du modèle
    print("🔥 Début de l'entraînement du modèle multi-instruments...")
    history = rhythm_gen.train(dataset_path, epochs=epochs)
    
    # Étape 3 : Sauvegarde du modèle
    model_path = 'models/african_rhythm_model.h5'
    rhythm_gen.save_model(model_path)
    
    # Sauvegarder l'historique d'entraînement
    if history is not None:
        save_training_history(history, epochs)
    
    print("✅ Entraînement terminé avec succès!")
    return history

def save_training_history(history, epochs):
    """Sauvegarde l'historique d'entraînement et génère un graphique"""
    # Convertir l'historique en format sérialisable
    history_dict = {}
    for key, values in history.history.items():
        history_dict[key] = [float(value) for value in values]
    
    # Sauvegarder en JSON
    history_path = 'models/training_history.json'
    with open(history_path, 'w') as f:
        json.dump({
            'history': history_dict,
            'epochs': epochs,
            'timestamp': np.datetime64('now').astype(str)
        }, f)
    
    # Générer et sauvegarder le graphique
    plot_training_history(history_dict, epochs)
    
    print(f"✅ Historique d'entraînement sauvegardé: {history_path}")

def plot_training_history(history, epochs):
    """Génère un graphique des courbes d'apprentissage avec Matplotlib"""
    plt.figure(figsize=(12, 5))
    
    # Tracer la perte (loss)
    plt.subplot(1, 2, 1)
    if 'loss' in history:
        plt.plot(range(1, epochs + 1), history['loss'], 'b-', label='Perte entraînement', linewidth=2)
    if 'val_loss' in history:
        plt.plot(range(1, epochs + 1), history['val_loss'], 'r-', label='Perte validation', linewidth=2)
    plt.title('Courbe de perte')
    plt.xlabel('Epochs')
    plt.ylabel('Perte')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Tracer l'accuracy (mae)
    plt.subplot(1, 2, 2)
    if 'mae' in history:
        plt.plot(range(1, epochs + 1), history['mae'], 'b-', label='MAE entraînement', linewidth=2)
    if 'val_mae' in history:
        plt.plot(range(1, epochs + 1), history['val_mae'], 'r-', label='MAE validation', linewidth=2)
    plt.title('Courbe de MAE')
    plt.xlabel('Epochs')
    plt.ylabel('MAE')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('static/images/training_history.png', dpi=100, bbox_inches='tight')
    plt.close()
    
    print("✅ Graphique d'entraînement généré: static/images/training_history.png")

def get_latest_training_history():
    """Récupère le dernier historique d'entraînement"""
    history_path = 'models/training_history.json'
    if Path(history_path).exists():
        try:
            with open(history_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"❌ Erreur lors de la lecture de l'historique: {e}")
            return None
    return None

def evaluate_model(model, dataset_path):
    """Teste le modèle sur des données jamais vues"""
    data = np.load(dataset_path, allow_pickle=True).item()
    
    # Prendre 20% des données pour le test
    X_test = data['X'][-len(data['X'])//5:]  # Derniers 20%
    y_test = data['y'][-len(data['y'])//5:]
    
    # Prédire
    predictions = model.predict(X_test)
    
    # Calculer l'erreur
    error = np.mean(np.abs(predictions - y_test))
    print(f"🎯 Erreur sur le test: {error:.4f}")
    
    return error

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraînement du modèle de rythme africain")
    parser.add_argument('--epochs', type=int, default=100, help="Nombre d'epochs")
    args = parser.parse_args()
    
    train_multi_instrument_model(epochs=args.epochs)