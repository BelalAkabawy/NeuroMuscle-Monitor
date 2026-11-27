
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from muscle_model import update_muscle_state, label_state
from emg_generator import generate_emg
from signal_processing import filter_emg
from feature_extraction import extract_features, FEATURES
from therapy_model import calculate_therapy_effect

ROOT = Path(__file__).resolve().parent


def predict_fatigue(features, model=None):
    if model is None:
        model = joblib.load(ROOT / "fatigue_model.pkl")

    X = pd.DataFrame([features])[FEATURES]

    return int(model.predict(X)[0])


class Controller:

    def __init__(
        self,
        mode="recovery",
        max_duration=40,
        adaptive=True
    ):
        self.mode = mode
        self.max_duration = max_duration
        self.adaptive = adaptive

        self.active = False
        self.locked = False

        self.used = 0
        self.high = 0
        self.low = 0

        self.history = []
        self.stop_reason = "None"

    def update_controller(
        self,
        predicted_state,
        elapsed_time,
        time=0,
        estimated_score=None
    ):

        allowed = (
            (self.mode == "recovery" and time >= 80)
            or
            (self.mode == "stress" and time < 80)
        )

        if self.active:
            self.used += elapsed_time

        if not allowed:
            if self.active:
                self.stop_reason = "Phase ended"

            self.active = False
            self.high = 0
            self.low = 0
            return False

        self.high = (
            self.high + 1
            if predicted_state == 2 else 0
        )

        self.low = (
            self.low + 1
            if predicted_state == 0 else 0
        )

        if self.active:

            if estimated_score is not None:
                self.history.append(estimated_score)

            if self.low >= 4:
                self.stop("Recovery detected")

            elif self.used >= self.max_duration:
                self.stop("Maximum duration reached")

            elif (
                self.adaptive
                and self.mode == "recovery"
                and self.used >= 12
                and len(self.history) >= 48
            ):
                # Compare two six-second intervals
                previous = np.mean(
                    self.history[-48:-24]
                )

                recent = np.mean(
                    self.history[-24:]
                )

                improvement = previous - recent

                if improvement < 0.05:
                    self.stop(
                        "Insufficient recovery progress"
                    )

        elif not self.locked and self.high >= 4:

            self.active = True
            self.history = []
            self.stop_reason = "None"

        return self.active

    def stop(self, reason):
        self.active = False
        self.locked = True
        self.stop_reason = reason


_default = Controller()


def update_controller(predicted_state, elapsed_time):
    return _default.update_controller(
        predicted_state,
        elapsed_time
    )


def simulate_steps(config):

    fs = 800
    dt = 0.25

    rng = np.random.default_rng(
        config.get("seed", 42)
    )

    model = joblib.load(
        ROOT / "fatigue_model.pkl"
    )

    ctl = Controller(
        mode=config.get("mode", "recovery"),
        adaptive=config.get("adaptive", True)
    )

    f = base = 0.05

    raw = np.empty(0)

    load = config.get("load", 0)
    stress = config.get("stress", 0.9)

    gain = rng.uniform(0.85, 1.15)
    active = False

    total_duration = 80 + config.get("recovery", 80)

    for i in range(int(total_duration / dt)):

        t = i * dt

        s = stress if t < 80 else 0.05
        l = load if t < 80 else 0

        effect = calculate_therapy_effect(
            config.get("frequency", 100),
            config.get("effectiveness", 0.7),
            active
        )

        f = update_muscle_state(
            f, l, t < 80, effect, dt, stress=s
        )

        base = update_muscle_state(
            base, l, t < 80, 0, dt, stress=s
        )

        segment = gain * generate_emg(
            f, l, dt, fs, rng
        )

        raw = np.r_[raw, segment][-800:]

        if len(raw) < 800:
            continue

        filtered = filter_emg(raw, fs)

        feat = extract_features(filtered, fs)

        X = pd.DataFrame([feat])[FEATURES]

        probabilities = model.predict_proba(X)[0]

        pred = int(
            model.classes_[np.argmax(probabilities)]
        )

        score = float(
            np.dot(
                probabilities,
                model.classes_ / 2
            )
        )

        applied = active

        active = ctl.update_controller(
            pred,
            dt,
            t + dt,
            score
        )

        yield dict(
            time=t + dt,
            fatigue_level=f,
            natural=base,
            estimated_score=score,
            predicted=pred,
            label=label_state(f),
            therapy_active=active,
            therapy_applied=applied,
            therapy_duration=ctl.used,
            stop_reason=ctl.stop_reason,
            **feat
        ), raw.copy(), filtered.copy()


def run_simulation(config):

    return pd.DataFrame([
        r for r, _, _ in simulate_steps(config)
    ])
