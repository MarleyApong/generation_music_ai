# utils/music_generation.py
import numpy as np
import soundfile as sf
import librosa
from pathlib import Path
from scipy import signal

class MusicGenerator:
    def __init__(self, sample_dir="data/samples"):
        self.sample_dir = sample_dir
    
    def pattern_to_audio(self, pattern, instrument, tempo=120, output_path="outputs/generated.wav"):
        """Convertit un pattern en audio"""
        sr = 22050
        beats_per_minute = tempo
        beat_duration = 60.0 / beats_per_minute  # durée d'un beat en secondes
        
        # Pour un pattern 16 steps (4 mesures de 4 temps)
        step_duration = beat_duration / 4  # chaque step = 1/16 de mesure
        
        total_duration = len(pattern) * step_duration
        total_samples = int(total_duration * sr)
        
        # Buffer audio
        audio_output = np.zeros(total_samples)
        
        # Chercher le sample de l'instrument
        sample_files = list(Path(self.sample_dir).glob(f"*{instrument}*.wav"))
        if not sample_files:
            # Fallback: chercher dans audio/
            sample_files = list(Path("audio").glob(f"*{instrument}*.wav"))
            if not sample_files:
                print(f"❌ Aucun sample trouvé pour {instrument}")
                return None
        
        sample_path = sample_files[0]
        hit_sound, hit_sr = librosa.load(sample_path, sr=sr)
        
        print(f"✅ Utilisation du sample: {sample_path.name}")
        
        # Placer les hits aux bons moments
        for i, hit in enumerate(pattern):
            if hit == 1:
                start_time = i * step_duration
                start_sample = int(start_time * sr)
                end_sample = start_sample + len(hit_sound)
                
                if end_sample < total_samples:
                    audio_output[start_sample:end_sample] += hit_sound
        
        # Normalisation
        if np.max(np.abs(audio_output)) > 0:
            audio_output = audio_output / np.max(np.abs(audio_output)) * 0.8
        
        # Sauvegarde
        Path(output_path).parent.mkdir(exist_ok=True)
        sf.write(output_path, audio_output, sr)
        print(f"✅ Audio généré sauvegardé: {output_path}")
        
        return output_path
    
    def generate_african_rhythm(self, instrument="djembe", style="traditional"):
        """Génère un pattern rythmique africain"""
        # Patterns de base pour différents styles
        patterns = {
            "djembe": {
                "traditional": [1,0,0,1, 0,1,0,0, 1,0,0,1, 0,1,0,1],
                "modern": [1,0,1,0, 0,1,0,1, 1,0,0,1, 0,1,1,0]
            },
            "assiko": {
                "traditional": [1,1,0,1, 0,1,0,1, 1,0,1,0, 1,1,0,0],
                "modern": [1,0,1,1, 0,1,1,0, 1,0,0,1, 1,1,0,1]
            },
            "tamtam": {
                "traditional": [1,0,0,0, 1,0,0,0, 1,0,0,0, 1,0,0,0],
                "modern": [1,0,1,0, 0,1,0,1, 1,0,0,1, 0,1,1,0]
            }
        }
        
        if instrument in patterns and style in patterns[instrument]:
            return patterns[instrument][style]
        
        # Pattern par défaut
        return [1,0,0,1, 0,0,1,0, 1,0,0,1, 0,1,0,0]
    
    def save_to_audio(self, pattern, output_path, instrument="djembe", tempo=120):
        """Alias pour la compatibilité - utilise pattern_to_audio"""
        return self.pattern_to_audio(pattern, instrument, tempo, output_path)
    
    def apply_reverb(self, audio, sr, decay=0.3):
        """Ajoute une reverb légère"""
        # Créer un impulse response simple
        t = np.linspace(0, decay, int(sr * decay))
        impulse_response = np.exp(-5 * t) * np.sin(2 * np.pi * 0.5 * t)
        
        # Appliquer la convolution
        reverb = signal.fftconvolve(audio, impulse_response, mode='same')
        
        # Mixer l'original avec la reverb
        return audio + reverb * 0.3
    
    def apply_envelope(self, audio, sr, attack=0.02, release=0.1):
        """Applique une enveloppe ADSR simple"""
        envelope = np.ones(len(audio))
        
        attack_samples = int(attack * sr)
        release_samples = int(release * sr)
        
        if attack_samples > 0:
            envelope[:attack_samples] = np.linspace(0, 1, attack_samples)
        
        if release_samples > 0:
            envelope[-release_samples:] = np.linspace(1, 0, release_samples)
        
        return audio * envelope
    
    def multi_instrument_mix(self, patterns_dict, tempo=100, duration=30, output_path="outputs/ensemble_mix.wav"):
        """Crée un mix multi-instruments avec une durée spécifique - Retourne True si succès"""
        sr = 44100
        beat_duration = 60.0 / tempo
        step_duration = beat_duration / 4
        
        # Vérifier si nous avons des patterns valides
        if not patterns_dict:
            print("❌ Aucun pattern fourni")
            return False
        
        # Filtrer les patterns vides
        valid_patterns = {}
        for instrument, pattern in patterns_dict.items():
            if pattern and any(hit != 0 for hit in pattern):
                valid_patterns[instrument] = pattern
        
        if not valid_patterns:
            print("❌ Aucun pattern valide (que des zéros)")
            return False
        
        total_steps = int(duration / step_duration)
        print(f"🎚️  Génération de {total_steps} steps pour {duration}s à {tempo}BPM")
        
        # Adapter les patterns à la durée demandée
        adapted_patterns = {}
        for instrument, pattern in valid_patterns.items():
            # Répéter le pattern pour remplir la durée
            repeated_pattern = pattern * (total_steps // len(pattern) + 1)
            adapted_patterns[instrument] = repeated_pattern[:total_steps]
        
        # Si aucun pattern valide, retourner None
        if not adapted_patterns:
            print("❌ Aucun pattern valide pour la génération")
            return None
        
        # Calculer la durée totale en samples
        total_samples = int(duration * sr)
        mix_output = np.zeros(total_samples)
        
        # Volume par instrument (équilibrage dynamique)
        volumes = {"djembe": 0.8, "assiko": 0.6, "tamtam": 0.4, "default": 0.5}
        
        # Générer l'audio pour chaque instrument
        for instrument, pattern in adapted_patterns.items():
            sample_files = list(Path(self.sample_dir).glob(f"*{instrument}*.wav"))
            if not sample_files:
                print(f"⚠️ Aucun sample trouvé pour {instrument}, ignoré")
                continue
            
            sample_path = sample_files[0]
            hit_sound, hit_sr = librosa.load(sample_path, sr=sr)
            
            # Réduire la durée du sample si trop long
            max_sample_length = int(0.2 * sr)  # 200ms max par hit
            if len(hit_sound) > max_sample_length:
                hit_sound = hit_sound[:max_sample_length]
            
            # Appliquer une enveloppe ADSR
            hit_sound = self.apply_envelope(hit_sound, sr)
            
            # Volume (avec valeur par défaut)
            volume = volumes.get(instrument, volumes["default"])
            
            # Placer chaque hit au bon moment
            for step_index, hit in enumerate(pattern):
                if hit == 1:
                    start_time = step_index * step_duration
                    start_sample = int(start_time * sr)
                    end_sample = start_sample + len(hit_sound)
                    
                    # Vérifier que le hit tient dans la piste
                    if end_sample < total_samples:
                        mix_output[start_sample:end_sample] += hit_sound * volume
        
        # Post-processing audio
        if np.max(np.abs(mix_output)) > 0:
            # Normalisation
            mix_output = mix_output / np.max(np.abs(mix_output)) * 0.8
            
            # Réverbération légère
            mix_output = self.apply_reverb(mix_output, sr, decay=0.3)
            
            # Équalisation
            mix_output = self.apply_eq(mix_output, sr)
            
            # Compression légère
            mix_output = np.tanh(mix_output * 1.2) * 0.9
        
        # Sauvegarde
        Path(output_path).parent.mkdir(exist_ok=True)
        sf.write(output_path, mix_output, sr)
        
        print(f"✅ Mix sauvegardé: {output_path}")
        print(f"📊 Durée finale: {len(mix_output)/sr:.1f}s")
        
        return output_path

    def apply_eq(self, audio, sr):
        """Applique un égaliseur simple (boost des basses)"""
        # Filtre passe-bas pour booster les basses
        b, a = signal.butter(2, 200/(sr/2), btype='low')
        bass_boost = signal.filtfilt(b, a, audio) * 0.3
        
        # Filtre passe-haut pour réduire les bruits basse fréquence
        b, a = signal.butter(2, 80/(sr/2), btype='high')
        cleaned_audio = signal.filtfilt(b, a, audio)
        
        return cleaned_audio + bass_boost
    
    def generate_long_pattern(self, instrument="djembe", num_measures=8):
        """Génère un pattern long en répétant des patterns variés"""
        rhythm_gen = AfricanRhythmGenerator()
        
        long_pattern = []
        for i in range(num_measures // 4):  # 4 mesures par pattern
            # Alterner entre traditionnel et moderne
            style = "traditional" if i % 2 == 0 else "modern"
            pattern = rhythm_gen.generate_traditional_pattern(instrument)
            if pattern:
                long_pattern.extend(pattern)
        
        return long_pattern

# Fonction utilitaire pour tester
def test_generation():
    """Teste la génération audio"""
    generator = MusicGenerator()
    
    # Test avec un pattern simple
    test_pattern = [1,0,0,1, 0,1,0,0, 1,0,0,1, 0,1,0,1]
    output_path = generator.pattern_to_audio(
        test_pattern, "djembe", tempo=120,
        output_path="outputs/test_generation.wav"
    )
    
    if output_path:
        print("✅ Test de génération réussi!")
    else:
        print("❌ Échec du test de génération")

if __name__ == "__main__":
    test_generation()