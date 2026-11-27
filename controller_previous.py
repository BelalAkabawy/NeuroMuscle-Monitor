import numpy as np,pandas as pd,joblib
from pathlib import Path
from muscle_model import update_muscle_state,label_state
from emg_generator import generate_emg
from signal_processing import filter_emg
from feature_extraction import extract_features,FEATURES
from therapy_model import calculate_therapy_effect
ROOT=Path(__file__).resolve().parent

def predict_fatigue(features,model=None):
    if model is None: model=joblib.load(ROOT/'fatigue_model.pkl')
    return int(model.predict(pd.DataFrame([features])[FEATURES])[0])


class Controller:
    def __init__(self, mode="recovery", max_duration=40):
        self.mode = mode
        self.max_duration = max_duration

        self.active = False
        self.used = 0
        self.high = 0
        self.low = 0
        self.locked = False
        self.stop_reason = None

    def update_controller(self, predicted_state,
                          elapsed_time, time=0):

        if self.active:
            self.used += elapsed_time

        allowed = (
            self.mode == "recovery" and time >= 80
            or self.mode == "stress" and time < 80
        )

        if not allowed:
            self.active = False
            self.high = 0
            self.low = 0
            return False

        self.high = (
            self.high + 1 if predicted_state == 2 else 0
        )

        self.low = (
            self.low + 1 if predicted_state == 0 else 0
        )

        if self.active:
            if self.low >= 4:
                self.active = False
                self.locked = True
                self.stop_reason = "Recovery detected"

            elif self.used >= self.max_duration:
                self.active = False
                self.locked = True
                self.stop_reason = "Maximum duration reached"

        elif not self.locked and self.high >= 4:
            self.active = True

        return self.active


def update_controller(predicted_state,elapsed_time):
    return _default.update_controller(predicted_state,elapsed_time)
_default=Controller()

def simulate_steps(config):
    fs=800; dt=.25; rng=np.random.default_rng(config.get('seed',42)); model=joblib.load(ROOT/'fatigue_model.pkl'); ctl=Controller(mode=config.get("mode", "recovery")); f=base=.05; raw=np.empty(0); load=config.get('load',0); stress=config.get('stress',.9); gain=rng.uniform(.85,1.15); active=False
    for i in range(int((80+config.get('recovery',80))/dt)):
        t=i*dt; s=stress if t<80 else .05; l=load if t<80 else 0
        eff=calculate_therapy_effect(config.get('frequency',100),config.get('effectiveness',.7),active)
        f=update_muscle_state(f,l,t<80,eff,dt,stress=s); base=update_muscle_state(base,l,t<80,0,dt,stress=s)
        raw=np.r_[raw,gain*generate_emg(f,l,dt,fs,rng)][-800:]; filtered=filter_emg(raw,fs)
        if len(raw)<800: continue
        feat=extract_features(filtered,fs); pred=predict_fatigue(feat,model); applied=active; active=ctl.update_controller(pred,dt,t+dt)
        yield dict(time=t+dt,fatigue_level=f,natural=base,predicted=pred,label=label_state(f),therapy_active=active,therapy_applied=applied,**feat),raw.copy(),filtered.copy()

def run_simulation(config): return pd.DataFrame([r for r,_,_ in simulate_steps(config)])
