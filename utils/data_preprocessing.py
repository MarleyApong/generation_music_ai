# utils/data_preprocessing.py
import librosa
import numpy as np
import pandas as pd
from pathlib import Path
import soundfile as sf
import os

class AfricanMusicPreprocessor:
    def __init__(self, sr=22050, hop_length=512):
        self.sr = sr
        self.hop_length = hop_length
        
    def create_multi_instrument_dataset(self, audio_files, steps_per_measure=16, sequence_length=4, output_path="datasets/multi_training_data.npy"):
        print("🔄 Création du dataset multi-instruments...")
        
        # Détection dynamique des noms d'instruments à partir des fichiers
        instrument_patterns = {}
        all_instruments = []
        
        for audio_file in audio_files:
            # Extraction du nom de l'instrument depuis le nom de fichier
            instrument_name = Path(audio_file).stem.split('_')[0]  # Prendre la première partie du nom
            if instrument_name not in all_instruments:
                all_instruments.append(instrument_name)
            
            print(f"🎵 Extraction des patterns pour {instrument_name}...")
            
            steps_int = int(steps_per_measure)
            patterns, tempo = self.extract_patterns_from_audio(audio_file, steps_int)
            
            if instrument_name in instrument_patterns:
                instrument_patterns[instrument_name].extend(patterns)
            else:
                instrument_patterns[instrument_name] = patterns
            
            print(f"   {len(patterns)} patterns extraits pour {instrument_name}")
        
        # 3. Aligner les patterns pour créer des séquences multi-instruments
        # On trouve le nombre minimum de mesures communes à tous les audios
        min_measures = min(len(patterns) for patterns in instrument_patterns.values())
        print(f"📊 Nombre de mesures alignées : {min_measures}")
        
        # Debug: Afficher le nombre de mesures pour chaque instrument
        for instrument, patterns in instrument_patterns.items():
            print(f"   {instrument}: {len(patterns)} mesures")
        
        # 4. Construire le dataset final : [num_examples, sequence_length, num_instruments]
        num_instruments = len(all_instruments)
        X = []  # Séquences d'entrée
        y = []  # Cibles (le step suivant)
        
        # Conversion en integer pour éviter l'erreur de type
        seq_length_int = int(sequence_length)
        
        print(f"🔢 Longueur de séquence: {seq_length_int}")
        print(f"🔢 Nombre minimum de mesures: {min_measures}")
        
        # Si on n'a pas assez de mesures pour la longueur de séquence demandée,
        # on utilise une approche différente : on crée des séquences qui se chevauchent
        if min_measures < seq_length_int:
            print("⚠️  Attention: nombre de mesures insuffisant, utilisation de séquences chevauchantes")
            seq_length_int = min(4, min_measures)  # Réduire encore plus si nécessaire
        
        # Pour chaque mesure de départ possible
        num_sequences = 0
        for start_idx in range(0, min_measures - seq_length_int + 1):
            # Pour chaque instrument, on prend une séquence de 'sequence_length' mesures
            multi_sequence = []
            for i in range(seq_length_int):
                measure_idx = start_idx + i
                # Pour cette mesure, on crée un vecteur [inst1, inst2, ...]
                measure_vector = []
                for instrument in all_instruments:
                    # On prend le pattern de l'instrument pour cette mesure
                    pattern = instrument_patterns[instrument][measure_idx]
                    # On pourrait aussi utiliser un résumé (ex: somme des hits) pour simplifier
                    measure_vector.append(np.sum(pattern))  # Nombre de hits dans la mesure
                multi_sequence.append(measure_vector)
            
            X.append(multi_sequence[:-1])  # Input: tous les steps sauf le dernier
            y.append(multi_sequence[1:])   # Target: tous les steps sauf le premier
            num_sequences += 1
        
        print(f"📦 Nombre de séquences créées: {num_sequences}")
        
        # Si on n'a toujours pas de séquences, on crée une séquence unique avec tout
        if num_sequences == 0 and min_measures > 0:
            print("🔄 Création d'une séquence unique avec toutes les mesures disponibles")
            multi_sequence = []
            for measure_idx in range(min_measures):
                measure_vector = []
                for instrument in all_instruments:
                    pattern = instrument_patterns[instrument][measure_idx]
                    measure_vector.append(np.sum(pattern))
                multi_sequence.append(measure_vector)
            
            # Pour une séquence unique, on utilise tout sauf le dernier comme input
            # et tout sauf le premier comme target
            X.append(multi_sequence[:-1])
            y.append(multi_sequence[1:])
            num_sequences = 1
        
        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32)
        
        print(f"📦 Forme finale de X: {X.shape}")
        print(f"📦 Forme finale de y: {y.shape}")
        
        # Normalisation
        X = X / steps_per_measure  # Nombre de hits normalisé entre 0 et 1
        y = y / steps_per_measure
        
        # Sauvegarde
        dataset_dict = {
            'X': X,
            'y': y,
            'instruments': all_instruments,
            'sequence_length': X.shape[1] if len(X.shape) > 1 else 0
        }
        
        Path(output_path).parent.mkdir(exist_ok=True)
        np.save(output_path, dataset_dict)
        
        print(f"✅ Dataset multi-instruments sauvegardé : {output_path}")
        
        return dataset_dict
        
    def extract_rhythmic_features(self, audio_path):
        """Extrait les caractéristiques rythmiques de base"""
        try:
            print(f"Traitement de {Path(audio_path).name}...")
            y, sr = librosa.load(audio_path, sr=self.sr)
            
            # Tempo et beats
            tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
            
            # Enveloppe des onsets
            onset_env = librosa.onset.onset_strength(y=y, sr=sr)
            
            # Détection des onsets
            onset_times = librosa.onset.onset_detect(
                y=y, sr=sr, units='time', backtrack=True)
            
            # Features supplémentaires pour la musique africaine
            spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
            rms_energy = librosa.feature.rms(y=y)
            
            return {
                'tempo': tempo,
                'beat_frames': beat_frames,
                'onset_env': onset_env,
                'onset_times': onset_times,
                'spectral_centroid': np.mean(spectral_centroid),
                'rms_energy': np.mean(rms_energy),
                'audio_length': len(y) / sr,
                'num_onsets': len(onset_times),
                'filename': Path(audio_path).name
            }
            
        except Exception as e:
            print(f"Erreur lors du traitement de {audio_path}: {e}")
            return None
    
    def create_training_dataset(self, audio_files, output_path):
        """Crée un dataset pour l'entraînement"""
        print("Début du prétraitement des audios...")
        
        features_list = []
        for audio_file in audio_files:
            features = self.extract_rhythmic_features(audio_file)
            if features:
                features_list.append(features)
        
        # Conversion en DataFrame pour meilleure manipulation
        df = pd.DataFrame(features_list)
        
        # Sauvegarde
        Path(output_path).parent.mkdir(exist_ok=True)
        df.to_csv(output_path.replace('.npy', '.csv'), index=False)
        np.save(output_path, features_list)
        
        print(f"✅ Dataset sauvegardé dans {output_path}")
        print(f"📊 Statistiques: {len(features_list)} fichiers traités")
        
        return df
    
    def extract_individual_hits(self, audio_path, output_dir="data/samples"):
        """Extrait les coups individuels pour chaque instrument"""
        try:
            print(f"Extraction des hits de {Path(audio_path).name}...")
            y, sr = librosa.load(audio_path, sr=self.sr)
            
            # Détection des onsets avec paramètres optimisés
            onset_times = librosa.onset.onset_detect(
                y=y, sr=sr, units='time', 
                backtrack=True,
                pre_max=3, post_max=3,
                pre_avg=3, post_avg=5,
                delta=0.2, wait=2
            )
            
            # Création du dossier de sortie
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            
            hits_extracted = 0
            for i, onset in enumerate(onset_times):
                # Fenêtre autour de l'onset: 50ms avant, 300ms après
                start = max(0, int((onset - 0.05) * sr))
                end = min(len(y), int((onset + 0.3) * sr))
                
                if end - start > 100:  # Évite les samples trop courts
                    sample = y[start:end]
                    
                    # Normalisation du sample
                    if np.max(np.abs(sample)) > 0:
                        sample = sample / np.max(np.abs(sample)) * 0.9
                    
                    output_path = Path(output_dir) / f"{Path(audio_path).stem}_hit_{hits_extracted:02d}.wav"
                    sf.write(output_path, sample, sr)
                    hits_extracted += 1
            
            print(f"✅ {hits_extracted} hits extraits de {Path(audio_path).name}")
            return hits_extracted
            
        except Exception as e:
            print(f"❌ Erreur lors de l'extraction pour {audio_path}: {e}")
            return 0
    
    def analyze_african_patterns(self, audio_path):
        """Analyse spécifique des patterns rythmiques africains"""
        y, sr = librosa.load(audio_path, sr=self.sr)
        
        # Extraction des features rythmiques avancées
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
        
        # Détection des patterns (simplifié)
        onset_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr)
        onset_times = librosa.frames_to_time(onset_frames, sr=sr)
        
        # Calcul de la complexité rythmique (nombre d'onsets par seconde)
        rhythm_complexity = len(onset_times) / (len(y) / sr)
        
        return {
            'tempo': tempo,
            'rhythm_complexity': rhythm_complexity,
            'num_beats': len(beat_frames),
            'num_onsets': len(onset_times),
            'onset_times': onset_times
        }
    
    def create_pattern_dataset(self, audio_files, steps_per_measure=16, output_csv="datasets/pattern_dataset.csv"):
        """Crée un dataset de patterns binaires pour Markov/IA"""
        patterns_data = []
        
        for audio_file in audio_files:
            print(f"Analyse des patterns de {audio_file.name}...")
            y, sr = librosa.load(audio_file, sr=self.sr)
            
            # Estimation du tempo
            tempo = estimate_tempo(y, sr)
            measure_duration = 60.0 / tempo * 4.0  # Durée d'une mesure en secondes
            step_duration = measure_duration / steps_per_measure
            
            # Détection des onsets
            onset_times = librosa.onset.onset_detect(y=y, sr=sr, units='time', backtrack=True)
            
            # Découpage en mesures
            audio_duration = len(y) / sr
            num_measures = int(audio_duration // measure_duration)
            
            for measure_idx in range(num_measures):
                pattern = []
                start_measure = measure_idx * measure_duration
                
                for step_idx in range(steps_per_measure):
                    start_step = start_measure + step_idx * step_duration
                    end_step = start_step + step_duration
                    
                    # Vérifie si un onset se trouve dans cette step
                    hit = any(start_step <= onset < end_step for onset in onset_times)
                    pattern.append(1 if hit else 0)
                
                patterns_data.append({
                    'filename': audio_file.name,
                    'instrument': audio_file.stem,
                    'measure_idx': measure_idx,
                    'pattern': pattern,
                    'tempo': tempo
                })
        
        # Sauvegarde en CSV
        df = pd.DataFrame(patterns_data)
        Path(output_csv).parent.mkdir(exist_ok=True)
        df.to_csv(output_csv, index=False)
        
        print(f"✅ Dataset de patterns sauvegardé: {output_csv}")
        return df
    
    # utils/data_preprocessing.py
    def extract_patterns_from_audio(self, audio_path, steps_per_measure=16):
        """Extrait les patterns rythmiques réels d'un audio - Retourne les patterns BRUTS"""
        y, sr = librosa.load(audio_path, sr=self.sr)
        
        # Détection des onsets (Beaucoup plus robuste comme ça)
        onset_times = librosa.onset.onset_detect(y=y, sr=sr, units='time', 
                                            backtrack=True, delta=0.2, wait=2)
        
        # Si on ne trouve pas de tempo, on utilise une valeur par défaut
        try:
            # Modification ici: utilisation de la nouvelle API et extraction du float
            tempo = float(librosa.feature.rhythm.tempo(y=y, sr=sr)[0])
        except:
            tempo = 120.0
        
        # Assurez-vous que measure_duration est un float
        measure_duration = float(60.0 / tempo * 4.0)
        step_duration = measure_duration / steps_per_measure
        
        # Découpage en mesures
        audio_duration = len(y) / sr
        num_measures = int(audio_duration // measure_duration)
        
        patterns = []
        for measure_idx in range(num_measures):
            pattern = []
            start_measure = measure_idx * measure_duration
            
            for step_idx in range(steps_per_measure):
                start_step = start_measure + step_idx * step_duration
                end_step = start_step + step_duration
                
                # Vérifie si un onset se trouve dans cette step
                hit = any(start_step <= onset < end_step for onset in onset_times)
                pattern.append(1.0 if hit else 0.0)  # Float pour l'IA
            
            patterns.append(pattern)
        
        return patterns, tempo

# Fonction utilitaire pour estimer le tempo
def estimate_tempo(y, sr):
    """Estime le tempo d'un audio"""
    try:
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        tempo = librosa.beat.tempo(onset_envelope=onset_env, sr=sr)[0]
        return float(tempo)
    except Exception:
        return 120.0  # Tempo par défaut

# Exemple d'utilisation
if __name__ == "__main__":
    # Test du preprocessor
    preprocessor = AfricanMusicPreprocessor()
    
    # Test avec un fichier audio
    test_audio = "audio/djembe.wav"
    if Path(test_audio).exists():
        features = preprocessor.extract_rhythmic_features(test_audio)
        print("Features extraites:", features)
        
        # Extraction de hits
        hits_count = preprocessor.extract_individual_hits(test_audio)
        print(f"Hits extraits: {hits_count}")
    else:
        print("Fichier de test non trouvé")