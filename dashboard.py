
import gradio as gr
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import welch
import numpy as np
import pandas as pd
import tempfile
from pathlib import Path

from controller import simulate_steps

ROOT = Path(__file__).resolve().parent

COLORS = {
    "cyan": "#2DD4BF",
    "blue": "#60A5FA",
    "orange": "#F59E0B",
    "red": "#F87171",
    "purple": "#A78BFA",
    "background": "#101827"
}

CSS = """
.gradio-container {
    max-width: 1500px !important;
    margin: auto !important;
}
.metric {
    background: #172338;
    border: 1px solid #304058;
    border-radius: 14px;
    padding: 18px;
    color: white;
}
.metric h2 {
    color: #2DD4BF !important;
    font-size: 28px;
    margin: 8px 0;
}
.metric p {
    color: #AABBD0;
    margin: 0;
}
.header {
    background: linear-gradient(120deg,#14243A,#123B43);
    border-radius: 16px;
    padding: 24px;
    color: white;
}
"""


def metric(label, value, color="#2DD4BF"):
    return (
        f'<div class="metric">'
        f'<p>{label}</p>'
        f'<h2 style="color:{color}">{value}</h2>'
        f'</div>'
    )


def style_plot(fig, height=400):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=COLORS["background"],
        plot_bgcolor=COLORS["background"],
        height=height,
        margin=dict(l=50, r=25, t=55, b=45),
        font=dict(size=12),
        legend=dict(orientation="h")
    )
    return fig


def signal_plot(raw, filtered):
    fig = go.Figure()
    t = np.arange(len(raw)) / 800

    fig.add_trace(go.Scatter(
        x=t, y=raw,
        name="Raw EMG",
        line=dict(color=COLORS["blue"], width=1)
    ))

    fig.add_trace(go.Scatter(
        x=t, y=filtered,
        name="Filtered EMG",
        line=dict(color=COLORS["cyan"], width=1)
    ))

    fig.update_layout(title="Live sEMG Signal")
    fig.update_xaxes(title="Time (s)")
    fig.update_yaxes(title="Amplitude (a.u.)")

    return style_plot(fig, 320)


def spectrum_plot(filtered):
    f, p = welch(
        filtered, 800,
        nperseg=min(400, len(filtered))
    )

    fig = go.Figure(go.Scatter(
        x=f, y=p,
        fill="tozeroy",
        line=dict(color=COLORS["purple"]),
        name="PSD"
    ))

    fig.add_vline(
        x=50,
        line_dash="dot",
        line_color=COLORS["red"],
        annotation_text="50 Hz"
    )

    fig.update_layout(title="Power Spectral Density")
    fig.update_xaxes(title="Frequency (Hz)")
    fig.update_yaxes(title="Power / Hz (a.u.)")

    return style_plot(fig, 320)


def recovery_plot(df):
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.78, 0.22],
        vertical_spacing=0.08
    )

    for key, name, color, dash in [
        ("fatigue_level", "Simulated fatigue",
         COLORS["cyan"], "solid"),
        ("natural", "Natural baseline",
         COLORS["orange"], "dash"),
        ("estimated_score", "ML severity score",
         COLORS["purple"], "dot")
    ]:
        fig.add_trace(go.Scatter(
            x=df["time"],
            y=df[key],
            name=name,
            line=dict(color=color, dash=dash, width=2)
        ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df["time"],
        y=df["therapy_applied"].astype(int),
        name="Virtual intervention",
        fill="tozeroy",
        line=dict(
            color=COLORS["blue"],
            shape="hv"
        )
    ), row=2, col=1)

    fig.add_vline(
        x=80,
        line_dash="dash",
        line_color="gray"
    )

    fig.add_hline(
        y=0.3,
        line_dash="dot",
        line_color="gray",
        row=1, col=1
    )

    fig.update_layout(
        title="Fatigue, Recovery & Controller Activity"
    )

    fig.update_yaxes(
        title="Fatigue / severity",
        range=[0, 1.05],
        row=1, col=1
    )

    fig.update_yaxes(
        title="Active",
        tickvals=[0, 1],
        ticktext=["OFF", "ON"],
        row=2, col=1
    )

    fig.update_xaxes(
        title="Simulation time (s)",
        row=2, col=1
    )

    return style_plot(fig, 470)


def feature_plot(df):
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            "RMS", "MAV", "Mean Frequency",
            "Median Frequency"
        ]
    )

    for i, key in enumerate(
        ["rms", "mav", "mnf", "mdf"]
    ):
        fig.add_trace(go.Scatter(
            x=df["time"],
            y=df[key],
            name=key.upper(),
            line=dict(color=[
                COLORS["cyan"],
                COLORS["blue"],
                COLORS["orange"],
                COLORS["purple"]
            ][i])
        ), row=i//2+1, col=i%2+1)

    fig.update_layout(
        showlegend=False,
        title="EMG Feature Progression"
    )

    return style_plot(fig, 380)


def start(stress, load, frequency, effectiveness,
          recovery, mode, controller_type):

    config = dict(
        stress=stress,
        load=load,
        frequency=frequency,
        effectiveness=effectiveness,
        recovery=recovery,
        mode=mode,
        adaptive=(controller_type == "Adaptive"),
        seed=42
    )

    rows = []
    logs = ["Simulation initialized"]
    previous_active = False
    previous_reason = "None"
    recovery_logged = False

    for i, (r, raw, filtered) in enumerate(
        simulate_steps(config)
    ):
        rows.append(r)

        if r["time"] >= 80 and not recovery_logged:
            logs.append("80.00 s | Recovery phase started")
            recovery_logged = True

        if r["therapy_active"] != previous_active:
            state = "ACTIVATED" if r["therapy_active"] else "STOPPED"

            logs.append(
                f'{r["time"]:.2f} s | '
                f'Virtual intervention {state}'
            )

            previous_active = r["therapy_active"]

        reason = r["stop_reason"]

        if reason != previous_reason and reason != "None":
            logs.append(
                f'{r["time"]:.2f} s | {reason}'
            )

        previous_reason = reason

        finished = r["time"] >= 80 + recovery

        # Refresh charts every 2 simulated seconds.
        if i % 8 != 0 and not finished:
            continue

        df = pd.DataFrame(rows)

        condition = [
            "Normal", "Moderate", "High"
        ][r["predicted"]]

        condition_color = {
            "Normal": COLORS["cyan"],
            "Moderate": COLORS["orange"],
            "High": COLORS["red"]
        }[condition]

        phase = (
            "Stress phase"
            if r["time"] < 80
            else "Recovery phase"
        )

        if finished:
            phase = "Completed"
            logs.append("Simulation completed")

        activation = (
            "ON" if r["therapy_active"] else "OFF"
        )

        details = {
            "Simulation time (s)": round(r["time"], 2),
            "Estimated severity": round(r["estimated_score"], 4),
            "Natural fatigue": round(r["natural"], 4),
            "RMS": round(r["rms"], 4),
            "MAV": round(r["mav"], 4),
            "MNF (Hz)": round(r["mnf"], 2),
            "MDF (Hz)": round(r["mdf"], 2),
            "Activation duration (s)": round(
                df["therapy_applied"].sum() * 0.25, 2
            ),
            "Stop reason": reason
        }

        export = None

        if finished:
            folder = Path(tempfile.mkdtemp())
            export = str(folder / "simulation_results.csv")
            df.to_csv(export, index=False)

        yield (
            metric("Simulation phase", phase),
            metric("Predicted condition", condition, condition_color),
            metric("Simulated fatigue", f'{r["fatigue_level"]:.3f}'),
            metric("Virtual intervention", activation),
            signal_plot(raw, filtered),
            spectrum_plot(filtered),
            recovery_plot(df),
            feature_plot(df),
            details,
            "\n".join(logs),
            export
        )


def read_table(filename):
    path = ROOT / filename
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def reset_dashboard():
    return (
        metric("Simulation phase", "Ready"),
        metric("Predicted condition", "--"),
        metric("Simulated fatigue", "--"),
        metric("Virtual intervention", "OFF"),
        None, None, None, None,
        {}, "System ready.", None
    )


with gr.Blocks(
    title="NeuroMuscle Monitor"
) as demo:

    gr.HTML("""
    <div class="header">
        <h1>NeuroMuscle Monitor</h1>
        <h3>Stress-Related Muscle Fatigue</h3>
        <p>Machine Learning | sEMG | Closed-Loop Control</p>
        <p>Research simulation only. No physical sound output
        or clinical diagnosis.</p>
    </div>
    """)

    with gr.Tabs():

        with gr.Tab("Live Monitoring"):

            with gr.Row():
                phase_card = gr.HTML(
                    metric("Simulation phase", "Ready")
                )
                condition_card = gr.HTML(
                    metric("Predicted condition", "--")
                )
                fatigue_card = gr.HTML(
                    metric("Simulated fatigue", "--")
                )
                therapy_card = gr.HTML(
                    metric("Virtual intervention", "OFF")
                )

            with gr.Row():

                with gr.Column(scale=1, min_width=280):

                    gr.Markdown("### Simulation Configuration")

                    stress = gr.Slider(
                        0, 1, value=0.9, step=0.05,
                        label="Psychological stress (simulated)"
                    )

                    load = gr.Radio(
                        [0, 11, 18, 25],
                        value=0,
                        label="Secondary simulated load (kg)"
                    )

                    frequency = gr.Slider(
                        20, 300, value=100, step=5,
                        label="Virtual frequency (Hz)"
                    )

                    effectiveness = gr.Slider(
                        -0.9, 1, value=0.7, step=0.05,
                        label="Assumed numerical effectiveness"
                    )

                    recovery = gr.Slider(
                        20, 120, value=80, step=5,
                        label="Recovery duration (s)"
                    )

                    mode = gr.Radio(
                        ["natural", "stress", "recovery"],
                        value="recovery",
                        label="Intervention strategy"
                    )

                    controller_type = gr.Radio(
                        ["Original", "Adaptive"],
                        value="Adaptive",
                        label="Controller type"
                    )

                    with gr.Row():
                        start_btn = gr.Button(
                            "Start", variant="primary"
                        )
                        stop_btn = gr.Button("Stop")
                        reset_btn = gr.Button("Reset")

                    download = gr.File(
                        label="Export simulation results",
                        interactive=False
                    )

                    details = gr.JSON(
                        label="Current EMG Features"
                    )

                with gr.Column(scale=3):

                    recovery_chart = gr.Plot()

                    with gr.Row():
                        emg_chart = gr.Plot()
                        psd_chart = gr.Plot()

                    features_chart = gr.Plot()

                    event_log = gr.Textbox(
                        label="Controller Event Log",
                        value="System ready.",
                        lines=7,
                        interactive=False
                    )

        with gr.Tab("Machine Learning"):

            gr.Markdown("""
            ## Independent Synthetic Test Results

            - **Accuracy:** 90.09%
            - **Macro F1-score:** 89.85%
            - **High Fatigue Recall:** 94.03%
            - **Training sessions:** 22
            - **Testing sessions:** 8
            - **Test windows:** 5,096
            - **Session overlap:** None
            """)

            with gr.Row():
                for filename, label in [
                    ("confusion_matrix_final.png",
                     "Confusion Matrix"),
                    ("feature_importance.png",
                     "Feature Importance")
                ]:
                    path = ROOT / "plots" / filename
                    if path.exists():
                        gr.Image(
                            value=str(path),
                            label=label,
                            interactive=False
                        )

            gr.Dataframe(
                value=read_table("classification_report.csv"),
                interactive=False,
                label="Classification Report"
            )

        with gr.Tab("Research Experiments"):

            gr.Markdown("## Intervention Strategy Comparison")

            gr.Dataframe(
                value=read_table("intervention_comparison.csv"),
                interactive=False
            )

            gr.Markdown("## Frequency Response")

            gr.Dataframe(
                value=read_table("frequency_results.csv"),
                interactive=False
            )

            gr.Markdown("## Original vs Adaptive Controller")

            gr.Dataframe(
                value=read_table("controller_comparison.csv"),
                interactive=False
            )

            gr.Markdown("## Robustness Testing — 120 Runs")

            gr.Dataframe(
                value=read_table("robustness_results.csv"),
                interactive=False
            )

            for filename in [
                "frequency_response.png",
                "frequency_recovery.png",
                "controller_comparison.png",
                "robustness.png"
            ]:
                path = ROOT / "plots" / filename
                if path.exists():
                    gr.Image(
                        value=str(path),
                        interactive=False
                    )

        with gr.Tab("About & Limitations"):

            gr.Markdown("""
            ## Project Architecture

            Psychological Stress
            → Mathematical Muscle Model
            → Synthetic sEMG
            → Signal Processing
            → Feature Extraction
            → Random Forest
            → Closed-Loop Controller
            → Simulated Recovery Feedback

            ## Scientific Limitations

            - All EMG signals are synthetically generated.
            - Psychological stress is a simulation input.
            - The frequency-response function is hypothetical.
            - The 100 Hz response center was predefined.
            - The controller uses an uncalibrated ML severity score.
            - Recovery thresholds are engineering assumptions.
            - Machine learning results are not clinical accuracy.
            - No physical sound or vibration is delivered.
            - Experimental validation is required.
            """)

    outputs = [
        phase_card, condition_card,
        fatigue_card, therapy_card,
        emg_chart, psd_chart,
        recovery_chart, features_chart,
        details, event_log, download
    ]

    event = start_btn.click(
        fn=start,
        inputs=[
            stress, load, frequency,
            effectiveness, recovery,
            mode, controller_type
        ],
        outputs=outputs
    )

    stop_btn.click(
        fn=None,
        cancels=[event],
        queue=False
    )

    reset_btn.click(
        fn=reset_dashboard,
        outputs=outputs,
        cancels=[event],
        queue=False
    )


if __name__ == "__main__":
    demo.queue().launch(
        share=True,
        debug=True,
        theme=gr.themes.Soft(),
        css=CSS
    )
