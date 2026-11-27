import numpy as np
from scipy.signal import butter,sosfilt

def generate_emg(fatigue, load, duration, fs, rng):
    n=int(round(duration*fs)); t=np.arange(n)/fs
    center=145-75*fatigue
    sos=butter(2,[max(25,center-45),min(380,center+65)],fs=fs,btype='bandpass',output='sos')
    x=sosfilt(sos,rng.normal(size=n)); x=x/(np.std(x)+1e-9)
    return (0.35+0.65*fatigue+0.03*load/25)*x+rng.normal(0,0.08,n)+0.12*np.sin(2*np.pi*50*t)
