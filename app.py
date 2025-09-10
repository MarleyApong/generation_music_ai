from flask import Flask, render_template, request, send_file, jsonify
import os
from pathlib import Path
import numpy as np
import threading
import json

# Import depuis vos modules
from models.rhythm_generator import AfricanRhythmGenerator, create_seed_from_patterns
from utils.data_preprocessing import AfricanMusicPreprocessor
from utils.music_generation import MusicGenerator
from train_model import train_multi_instrument_model, get_latest_training_history

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'data/raw_audio'
app.config['OUTPUT_FOLDER'] = 'outputs'
app.config['MODEL_FOLDER'] = 'models'

# Initialisation des composants
rhythm_gen = AfricanRhythmGenerator()
music_gen = MusicGenerator()
preprocessor = AfricanMusicPreprocessor()

# État de l'application
app_state = {
    'training_in_progress': False,
    'training_progress': 0,
    'training_epochs': 0,
    'current_epoch': 0
}

def get_available_models():
    """Retourne la liste des modèles disponibles"""
    model_files = list(Path(app.config['MODEL_FOLDER']).glob('*.h5'))
    return [f.name for f in model_files]

def is_model_trained():
    """Vérifie si un modèle est déjà entraîné"""
    model_files = list(Path(app.config['MODEL_FOLDER']).glob('*.h5'))
    return len(model_files) > 0

@app.route('/')
def index():
    # Lister les instruments disponibles
    audio_files = list(Path(app.config['UPLOAD_FOLDER']).glob('*.wav')) + \
                 list(Path(app.config['UPLOAD_FOLDER']).glob('*.mp3'))
    
    instruments = list(set([f.stem.split('_')[0] for f in audio_files]))
    
    # Vérifier si un modèle est déjà entraîné
    model_loaded = is_model_trained()
    available_models = get_available_models()
    
    # Récupérer l'historique d'entraînement
    training_history = get_latest_training_history()
    
    return render_template('index.html', 
                         instruments=instruments,
                         model_loaded=model_loaded,
                         available_models=available_models,
                         training_history=training_history,
                         app_state=app_state)

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'Aucun fichier sélectionné'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Aucun fichier sélectionné'}), 400
    
    if file:
        filename = file.filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        return jsonify({'success': f'Fichier {filename} uploadé avec succès'})

@app.route('/preprocess', methods=['POST'])
def preprocess_data():
    try:
        audio_files = list(Path(app.config['UPLOAD_FOLDER']).glob('*.wav')) + \
                     list(Path(app.config['UPLOAD_FOLDER']).glob('*.mp3'))
        
        if not audio_files:
            return jsonify({'error': 'Aucun fichier audio trouvé. Veuillez uploader des fichiers audio.'}), 400
        
        # Créer le dataset multi-instruments
        dataset = preprocessor.create_multi_instrument_dataset(
            audio_files, 
            output_path='datasets/multi_training_data.npy'
        )
        
        # Extraire les hits individuels pour la génération audio
        for audio_file in audio_files:
            preprocessor.extract_individual_hits(audio_file, 'data/samples')
        
        return jsonify({'success': 'Prétraitement terminé avec succès', 'instruments': dataset.get('instruments', [])})
    
    except Exception as e:
        return jsonify({'error': f'Erreur lors du prétraitement: {str(e)}'}), 500

@app.route('/train', methods=['POST'])
def train_model():
    if app_state['training_in_progress']:
        return jsonify({'error': 'Un entraînement est déjà en cours'}), 400
    
    try:
        epochs = int(request.form.get('epochs', 100))
        app_state['training_in_progress'] = True
        app_state['training_epochs'] = epochs
        app_state['current_epoch'] = 0
        app_state['training_progress'] = 0
        
        # Lancer l'entraînement dans un thread séparé
        def training_thread():
            try:
                # Simuler la progression pour l'interface
                for epoch in range(epochs):
                    if not app_state['training_in_progress']:
                        break
                    
                    app_state['current_epoch'] = epoch + 1
                    app_state['training_progress'] = (epoch + 1) / epochs * 100
                    
                    # Attendre un peu pour simuler l'entraînement
                    import time
                    time.sleep(0.1)
                
                # Appeler la vraie fonction d'entraînement
                history = train_multi_instrument_model(epochs=epochs)
                app_state['training_in_progress'] = False
                
                # Rafraîchir l'historique d'entraînement
                global latest_training_history
                latest_training_history = get_latest_training_history()
                
            except Exception as e:
                app_state['training_in_progress'] = False
                print(f"Erreur lors de l'entraînement: {e}")
                
        thread = threading.Thread(target=training_thread)
        thread.start()
        
        return jsonify({'success': f'Entraînement lancé pour {epochs} epochs'})
    
    except Exception as e:
        app_state['training_in_progress'] = False
        return jsonify({'error': f'Erreur lors du lancement de l\'entraînement: {str(e)}'}), 500

@app.route('/training_progress')
def training_progress():
    return jsonify(app_state)

@app.route('/training_history')
def get_training_history():
    """Retourne l'historique d'entraînement au format JSON"""
    history = get_latest_training_history()
    if history:
        return jsonify(history)
    else:
        return jsonify({'error': 'Aucun historique d\'entraînement trouvé'}), 404

@app.route('/generate', methods=['POST'])
def generate_music():
    try:
        # Paramètres de génération
        length = int(request.form.get('length', 128))
        creativity = float(request.form.get('creativity', 0.7))
        tempo = int(request.form.get('tempo', 120))
        model_name = request.form.get('model_name', 'african_rhythm_model.h5')
        
        print(f"🎵 Paramètres de génération: length={length}, creativity={creativity}, tempo={tempo}, model={model_name}")
        
        # Charger le modèle s'il n'est pas déjà chargé
        model_path = f'models/{model_name}'
        if not Path(model_path).exists():
            print(f"❌ Modèle non trouvé: {model_path}")
            return jsonify({'error': 'Aucun modèle entraîné trouvé. Veuillez d\'abord entraîner un modèle.'}), 400
        
        print("✅ Modèle trouvé, chargement...")
        # Charger le modèle avec la bonne méthode
        rhythm_gen.load_model(model_path)
        print("✅ Modèle chargé avec succès")
        
        # Créer une seed pour la génération
        dataset_path = "datasets/multi_training_data.npy"
        if not Path(dataset_path).exists():
            print(f"❌ Dataset non trouvé: {dataset_path}")
            return jsonify({'error': 'Impossible de créer une seed. Veuillez d\'abord prétraiter des données.'}), 400
        
        seed_sequence = create_seed_from_patterns(dataset_path)
        
        if seed_sequence is None:
            print("❌ Impossible de créer une seed")
            return jsonify({'error': 'Impossible de créer une seed. Veuillez d\'abord prétraiter des données.'}), 400
        
        print("✅ Seed créée, génération des séquences...")
        # Générer de nouvelles séquences
        generated_sequence = rhythm_gen.generate(seed_sequence, length=length, creativity=creativity)
        
        if generated_sequence is None:
            print("❌ Échec de la génération des séquences")
            return jsonify({'error': 'Échec de la génération'}), 500
        
        print("✅ Séquences générées, séparation par instrument...")
        # Séparer la séquence générée par instrument
        patterns_dict = {}
        for i, instrument in enumerate(rhythm_gen.instrument_names):
            instrument_patterns = []
            for time_step in generated_sequence:
                hit = 1 if time_step[i] > 0.3 else 0
                instrument_patterns.append(hit)
            
            patterns_dict[instrument] = instrument_patterns
        
        print(f"✅ Patterns créés pour les instruments: {list(patterns_dict.keys())}")
        
        # Générer l'audio final
        output_filename = f"african_ensemble_generated_{int(np.random.rand()*10000)}.wav"
        output_path = f"{app.config['OUTPUT_FOLDER']}/{output_filename}"
        
        print("✅ Génération de l'audio final...")
        success = music_gen.multi_instrument_mix(
            patterns_dict, 
            tempo=tempo, 
            output_path=output_path
        )
        
        if success:
            print(f"✅ Musique générée avec succès: {output_path}")
            return jsonify({
                'success': 'Musique générée avec succès',
                'audio_file': output_filename
            })
        else:
            print("❌ Échec de la génération audio")
            return jsonify({'error': 'Échec de la génération audio'}), 500
            
    except Exception as e:
        print(f"❌ Exception lors de la génération: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Erreur lors de la génération: {str(e)}'}), 500

@app.route('/download/<filename>')
def download_file(filename):
    return send_file(f"outputs/{filename}", as_attachment=True)

if __name__ == '__main__':
    # Créer les dossiers nécessaires s'ils n'existent pas
    Path(app.config['UPLOAD_FOLDER']).mkdir(parents=True, exist_ok=True)
    Path(app.config['OUTPUT_FOLDER']).mkdir(parents=True, exist_ok=True)
    Path('datasets').mkdir(parents=True, exist_ok=True)
    Path('models').mkdir(parents=True, exist_ok=True)
    Path('data/samples').mkdir(parents=True, exist_ok=True)
    Path('static/images').mkdir(parents=True, exist_ok=True)
    
    app.run(debug=True, port=5001)
