import numpy as np
from scipy.signal import welch
FEATURES=['rms','mav','mnf','mdf']
def extract_features(signal, fs):
    x=np.asarray(signal); f,p=welch(x,fs,nperseg=min(400,len(x))); total=p.sum()
    return dict(zip(FEATURES,[np.sqrt(np.mean(x*x)),np.mean(abs(x)),np.sum(f*p)/max(total,1e-12),np.interp(total/2,np.cumsum(p),f) if total>0 else 0]))
