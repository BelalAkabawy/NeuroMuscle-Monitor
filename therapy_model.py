import numpy as np

def calculate_therapy_effect(frequency,effectiveness,therapy_status):
    # Arbitrary numerical response, NOT a biological dose or recommendation.
    return float(np.clip(effectiveness,-0.9,1)*np.exp(-0.5*((frequency-100)/45)**2)) if therapy_status else 0.

def virtual_sound(frequency,duration=0.1,fs=4000):
    t=np.arange(int(duration*fs))/fs; return t,np.sin(2*np.pi*frequency*t)
