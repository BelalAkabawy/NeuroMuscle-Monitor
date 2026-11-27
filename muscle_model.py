import numpy as np

def update_muscle_state(fatigue, load, contraction, therapy_effect, dt, stress=0.7):
    # load is optional secondary simulated load; no physical experiment implied
    tension=np.clip(0.85*stress+0.15*(load/25)*float(contraction),0,1)
    a=0.045*tension
    b=0.035*(1-tension)*(1+therapy_effect)
    return float(np.clip(fatigue+dt*(a*(1-fatigue)-b*fatigue),0,1))

def label_state(f): return int(f>=0.30)+int(f>=0.60)
