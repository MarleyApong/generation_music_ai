import argparse
from pathlib import Path
import numpy as np
from models.rhythm_generator import AfricanRhythmGenerator, create_seed_from_patterns
from utils.music_generation import MusicGenerator

def main():
    parser = argparse.ArgumentParser(description="Générateur de musique africaine")
    parser.add_argument('--mode', choices=['preprocess', 'train', 'generate'], required=True)
    parser.add_argument('--audio_dir', default='data/raw_audio')
    parser.add_argument('--output_dir', default='outputs/')
    parser.add_argument('--epochs', type=int, default=100, help="Nombre d'epochs pour l'entraînement")
    args = parser.parse_args()
    
    if args.mode == 'preprocess':
        print("=== MODE PRÉTRAITEMENT ===")
        from utils.data_preprocessing import AfricanMusicPreprocessor
        preprocessor = AfricanMusicPreprocessor()
        audio_dir = Path(args.audio_dir)
        audio_files = list(audio_dir.glob('*.wav'))
        
        if not audio_files:
            print(f"Aucun fichier WAV trouvé dans {audio_dir}")
            return
        
        print(f"Found {len(audio_files)} audio files")
        
        # Créer le dataset multi-instruments
        dataset = preprocessor.create_multi_instrument_dataset(
            audio_files, 
            output_path='datasets/multi_training_data.npy'
        )
        
        # Extraire aussi les hits individuels pour la génération audio
        for audio_file in audio_files:
            preprocessor.extract_individual_hits(audio_file, 'data/samples')
    
    elif args.mode == 'train':
        print("=== MODE ENTRAÎNEMENT ===")
        # Cette fonction vient de train_model.py
        from train_model import train_multi_instrument_model
        train_multi_instrument_model(epochs=args.epochs)
        
    elif args.mode == 'generate':
        print("=== MODE GÉNÉRATION ===")
        rhythm_gen = AfricanRhythmGenerator()
        
        # Charger le modèle
        model_path = 'models/african_rhythm_model.npy'
        if Path(model_path).exists():
            rhythm_gen.load_model(model_path)
            instruments = rhythm_gen.instrument_names
            print(f"🎸 Instruments chargés: {instruments}")
        else:
            print("❌ Modèle non trouvé. Veuillez d'abord entraîner le modèle.")
            return
        
        # Créer une seed pour la génération
        dataset_path = "datasets/multi_training_data.npy"
        seed_sequence = create_seed_from_patterns(dataset_path)
        
        if seed_sequence is None:
            print("❌ Impossible de créer une seed, génération annulée")
            return
        
        # Générer de nouvelles séquences
        generated_sequence = rhythm_gen.generate(seed_sequence, length=128, creativity=0.7)
        
        if generated_sequence is None:
            print("❌ Échec de la génération")
            return
        
        # Séparer la séquence générée par instrument
        music_gen = MusicGenerator()
        
        patterns_dict = {}
        for i, instrument in enumerate(instruments):
            instrument_patterns = []
            for time_step in generated_sequence:
                hit = 1 if time_step[i] > 0.3 else 0
                instrument_patterns.append(hit)
            
            patterns_dict[instrument] = instrument_patterns
        
        # Générer l'audio final
        output_path = f"{args.output_dir}/african_ensemble_generated.wav"
        success = music_gen.multi_instrument_mix(
            patterns_dict, 
            tempo=120, 
            output_path=output_path
        )
        
        if success:
            print(f"✅ Musique générée : {output_path}")
        else:
            print("❌ Échec de la génération audio")
        
if __name__ == "__main__":
    main()