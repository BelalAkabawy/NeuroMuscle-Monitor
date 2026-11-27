from scipy.signal import iirnotch, lfilter, butter, sosfilt

def filter_emg(signal, fs):
    b,a=iirnotch(50,30,fs); return sosfilt(butter(4,[25,380],btype='bandpass',fs=fs,output='sos'),lfilter(b,a,signal))
