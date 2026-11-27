from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score,ConfusionMatrixDisplay
import joblib,json
from muscle_model import *
from emg_generator import *
from signal_processing import *
from feature_extraction import *
from controller import run_simulation
from therapy_model import *
ROOT=Path(__file__).resolve().parent

def generate_dataset(n=30):
    rng=np.random.default_rng(2026); fs=800; chunks=[]
    for sid in range(n):
        load=[0,11,18,25][sid%4]; stress=[.35,.65,.95][(sid//4)%3]; stress=float(np.clip(stress+rng.normal(0,.04),0,1)); gain=rng.uniform(.8,1.2); fatigue=rng.uniform(0,.12)
        for i in range(640):
            t=i*.25; s=stress if t<80 else .05; l=load if t<80 else 0
            fatigue=update_muscle_state(fatigue,l,t<80,0,.25,stress=s)
            x=gain*generate_emg(fatigue,l,.25,fs,rng)
            chunks.append(pd.DataFrame(dict(session_id=sid,time=t+np.arange(200)/fs,emg=x,load=l,stress=s,fatigue_level=fatigue,label=label_state(fatigue))))
    df=pd.concat(chunks,ignore_index=True); df.to_csv(ROOT/'data/raw_emg.csv.gz',index=False,compression='gzip',float_format='%.6f'); return df

def process(df):
    features=[]; filtered=[]
    for sid,g in df.groupby('session_id'):
        x=g.emg.to_numpy(); y=np.concatenate([filter_emg(x[max(0,e-800):e],800)[-200:] for e in range(200,len(x)+1,200)])
        filtered.append(g.assign(emg=y))
        for end in range(800,len(x)+1,200):
            w=filter_emg(x[end-800:end],800); row=g.iloc[end-1]; features.append(dict(session_id=sid,time=row.time,**extract_features(w,800),load=row.load,label=row.label))
    pd.concat(filtered).to_csv(ROOT/'data/filtered_emg.csv.gz',index=False,compression='gzip',float_format='%.6f'); out=pd.DataFrame(features); out.to_csv(ROOT/'data/features.csv',index=False); return out

def train(df):
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=12).split(df,groups=df.session_id)); X=df[FEATURES]; y=df.label
    model=RandomForestClassifier(n_estimators=120,min_samples_leaf=4,random_state=12,n_jobs=-1,class_weight='balanced'); model.fit(X.iloc[a],y.iloc[a]); p=model.predict(X.iloc[b]); joblib.dump(model,ROOT/'fatigue_model.pkl'); result=dict(accuracy=accuracy_score(y.iloc[b],p),report=classification_report(y.iloc[b],p,labels=[0,1,2],output_dict=True,zero_division=0),confusion_matrix=confusion_matrix(y.iloc[b],p,labels=[0,1,2]).tolist(),train_sessions=sorted(map(int,df.iloc[a].session_id.unique())),test_sessions=sorted(map(int,df.iloc[b].session_id.unique())))
    (ROOT/'metrics.json').write_text(json.dumps(result,indent=2)); ConfusionMatrixDisplay.from_predictions(y.iloc[b],p,labels=[0,1,2]); plt.savefig(ROOT/'plots/confusion.png',dpi=150); plt.close(); return result

def experiments():
    fig,ax=plt.subplots();
    for load in [0,11,18,25]:
        f=.05; vals=[]
        for i in range(640): f=update_muscle_state(f,load if i<320 else 0,i<320,0,.25,stress=.9 if i<320 else .05); vals.append(f)
        ax.plot(np.arange(640)*.25,vals,label=f'{load} kg')
    ax.set(xlabel='Time (s)',ylabel='Simulated fatigue',title='Stress-driven fatigue, secondary loads'); ax.legend(); fig.savefig(ROOT/'plots/load.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(); summaries=[]
    for freq,eff in [(100,.7),(40,.7),(100,0),(100,-.7)]:
        d=run_simulation(dict(frequency=freq,effectiveness=eff)); name=f'{freq} Hz / {eff:+.1f}'; d.to_csv(ROOT/f'data/loop_{freq}_{eff}.csv',index=False); ax.plot(d.time,d.fatigue_level,label=name); summaries.append(dict(frequency=freq,effectiveness=eff,active_seconds=float(d.therapy_applied.sum()*.25),final_fatigue=float(d.fatigue_level.iloc[-1]),natural_final=float(d.natural.iloc[-1])))
    ax.plot(d.time,d.natural,'k--',label='Natural'); ax.legend(); ax.set(xlabel='Time (s)',ylabel='Fatigue',title='Hypothetical closed-loop scenarios'); fig.savefig(ROOT/'plots/recovery.png',dpi=150); plt.close(fig); pd.DataFrame(summaries).to_csv(ROOT/'data/scenarios.csv',index=False)
    rng=np.random.default_rng(9); fig,axs=plt.subplots(2,1,figsize=(9,6));
    for f in [.1,.45,.85]:
        x=generate_emg(f,0,1,800,rng); y=filter_emg(x,800); hz,p=welch(y,800,nperseg=400); axs[0].plot(np.arange(200)/800,x[:200],label=str(f)); axs[1].plot(hz,p,label=str(f))
    for a in axs:a.legend();
    axs[0].set(xlabel='Time (s)',ylabel='Arbitrary amplitude'); axs[1].set(xlabel='Hz',ylabel='PSD'); fig.tight_layout(); fig.savefig(ROOT/'plots/emg.png',dpi=150); plt.close(fig)
if __name__=='__main__':
    d=generate_dataset(); f=process(d); print(train(f),flush=True); experiments()
