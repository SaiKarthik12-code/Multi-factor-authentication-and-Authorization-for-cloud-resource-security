import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
import os
import time
from python_speech_features import mfcc
from scipy.spatial.distance import euclidean

def record_voice(filename, duration=30, fs=16000):
    print(f'Recording for {duration} seconds...')
    print('Start speaking now!')
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
    for i in range(duration, 0, -1):
        print(f"{i} seconds remaining...", end='\r', flush=True)
        time.sleep(1)
    sd.wait()
    wav.write(filename, fs, audio)
    print('\nRecording saved.')

def register_voice(username, save_dir='voice_data'):
    os.makedirs(save_dir, exist_ok=True)
    filename = os.path.join(save_dir, f'{username}_voice.wav')
    record_voice(filename, duration=30)
    (rate, sig) = wav.read(filename)
    mfcc_feat = mfcc(sig.flatten(), rate)
    np.save(os.path.join(save_dir, f'{username}_voice_mfcc.npy'), mfcc_feat)
    print('Voice registered successfully!')
    return True

def authenticate_voice(username, save_dir='voice_data', threshold=200):
    mfcc_path = os.path.join(save_dir, f'{username}_voice_mfcc.npy')
    if not os.path.exists(mfcc_path):
        print('No registered voice found for this user.')
        return False
    known_mfcc = np.load(mfcc_path)
    temp_file = os.path.join(save_dir, 'temp_voice.wav')
    record_voice(temp_file, duration=30)
    (rate, sig) = wav.read(temp_file)
    mfcc_feat = mfcc(sig.flatten(), rate)
    # Compare using DTW or simple mean distance
    min_len = min(len(known_mfcc), len(mfcc_feat))
    dist = euclidean(known_mfcc[:min_len].mean(axis=0), mfcc_feat[:min_len].mean(axis=0))
    os.remove(temp_file)
    if dist < threshold:
        print('Voice authentication successful!')
        return True
    else:
        print('Voice authentication failed!')
        return False 