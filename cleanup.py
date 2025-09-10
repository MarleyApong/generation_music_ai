from pathlib import Path
import time

def cleanup_old_files(max_age_hours=24):
    """Supprime les fichiers audio de plus de X heures"""
    audio_dir = Path('static/audio')
    current_time = time.time()
    
    for audio_file in audio_dir.glob('*.wav'):
        file_age = current_time - audio_file.stat().st_mtime
        if file_age > max_age_hours * 3600:  # Convertir en secondes
            audio_file.unlink()
            print(f"🧹 Supprimé: {audio_file.name}")

if __name__ == '__main__':
    cleanup_old_files()