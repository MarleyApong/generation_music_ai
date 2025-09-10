from models.rhythm_generator import AfricanRhythmGenerator

def evaluate_trained_model():
    # Charger le modèle entraîné
    rhythm_gen = AfricanRhythmGenerator()
    rhythm_gen.load_model('models/african_rhythm_model.h5')
    
    # Évaluer sur le dataset complet
    results = rhythm_gen.evaluate('datasets/multi_training_data.npy')
    
    return results

if __name__ == "__main__":
    evaluate_trained_model()