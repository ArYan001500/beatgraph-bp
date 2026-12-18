"""R-peak detection used to build the beat packets: the gradient-based QRS detector of NeuroKit2
(ecg_peaks(method="neurokit"), version 0.2.13, MIT licence, https://github.com/neuropsychology/NeuroKit),
reproduced with its default parameters so that the packet code needs only NumPy and SciPy at run time.
The output equals nk.ecg_peaks(x, sampling_rate=fs, method="neurokit")[1]["ECG_R_Peaks"]; this was checked
sample by sample on the stored windows (see check_rpeaks.py).
"""
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks


def ecg_rpeaks(signal, fs, smoothwindow=0.1, avgwindow=0.75, gradthreshweight=1.5, minlenweight=0.4, mindelay=0.3):
    signal = np.array(signal)
    absgrad = np.abs(np.gradient(signal))
    smooth_kernel = int(np.rint(smoothwindow * fs))
    avg_kernel = int(np.rint(avgwindow * fs))
    if not (1 <= smooth_kernel <= signal.size and 1 <= avg_kernel <= signal.size):
        raise TypeError("smoothing size should be between 1 and the length of the signal")
    smoothgrad = uniform_filter1d(absgrad, smooth_kernel, mode="nearest")
    avggrad = uniform_filter1d(smoothgrad, avg_kernel, mode="nearest")
    gradthreshold = gradthreshweight * avggrad
    mindelay = int(np.rint(fs * mindelay))
    qrs = smoothgrad > gradthreshold
    beg_qrs = np.where(np.logical_and(np.logical_not(qrs[0:-1]), qrs[1:]))[0]
    end_qrs = np.where(np.logical_and(qrs[0:-1], np.logical_not(qrs[1:])))[0]
    if len(beg_qrs) == 0:
        return np.array([], int)
    end_qrs = end_qrs[end_qrs > beg_qrs[0]]
    num_qrs = min(beg_qrs.size, end_qrs.size)
    min_len = np.mean(end_qrs[:num_qrs] - beg_qrs[:num_qrs]) * minlenweight
    peaks = [0]
    for i in range(num_qrs):
        beg, end = beg_qrs[i], end_qrs[i]
        if end - beg < min_len:
            continue
        locmax, props = find_peaks(signal[beg:end], prominence=(None, None))
        if locmax.size > 0:
            peak = beg + locmax[np.argmax(props["prominences"])]
            if peak - peaks[-1] > mindelay:
                peaks.append(peak)
    peaks.pop(0)
    return np.asarray(peaks).astype(int)
