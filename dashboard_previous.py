import gradio as gr
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import welch
import numpy as np
from controller import simulate_steps

def start(stress,load,frequency,effectiveness,recovery):
    rows=[]
    for i,(r,x,y) in enumerate(simulate_steps(dict(stress=stress,load=load,frequency=frequency,effectiveness=effectiveness,recovery=recovery))):
        rows.append(r)
        if i%8 and r['time']<80+recovery: continue
        fig=make_subplots(rows=3,cols=1,subplot_titles=('Raw and filtered EMG','Power spectral density','Simulated fatigue and natural baseline'))
        t=np.arange(len(x))/800; fig.add_scatter(x=t,y=x,name='Raw',row=1,col=1); fig.add_scatter(x=t,y=y,name='Filtered',row=1,col=1)
        f,p=welch(y,800,nperseg=400); fig.add_scatter(x=f,y=p,name='PSD',row=2,col=1)
        for key in ['fatigue_level','natural','therapy_applied']: fig.add_scatter(x=[a['time'] for a in rows],y=[float(a[key]) for a in rows],name=key,row=3,col=1)
        fig.update_layout(height=750); yield fig, {**r,'predicted_condition':['Normal','Moderate','High'][r['predicted']]}
with gr.Blocks() as demo:
    gr.Markdown('# Stress-related muscle fatigue — synthetic simulation only\nNo sound playback or clinical interpretation. Frequency and effectiveness are arbitrary simulation inputs.')
    stress=gr.Slider(0,1,value=.9,label='Psychological stress'); load=gr.Radio([0,11,18,25],value=0,label='Secondary simulated load (kg)'); frequency=gr.Slider(20,300,value=100,label='Virtual frequency (Hz)'); effectiveness=gr.Slider(-.9,1,value=.7,label='Hypothetical effectiveness'); recovery=gr.Slider(20,120,value=80,step=5,label='Recovery duration (s)')
    with gr.Row(): go_btn=gr.Button('Start'); stop=gr.Button('Stop'); reset=gr.Button('Reset')
    plot=gr.Plot(); status=gr.JSON(label='Current state and features'); event=go_btn.click(start,[stress,load,frequency,effectiveness,recovery],[plot,status]); stop.click(None,cancels=[event]); reset.click(lambda:(None,{}),outputs=[plot,status],cancels=[event])
if __name__=='__main__': demo.queue().launch(share=True)
