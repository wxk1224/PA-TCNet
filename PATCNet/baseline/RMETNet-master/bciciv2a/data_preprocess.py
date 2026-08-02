# blackman处理
from scipy import signal
from scipy.signal import firwin, lfilter, filtfilt, butter, cheby1
import numpy as np
from scipy.linalg import sqrtm
import mne
import sys
sys.path.append("/")

# 这一行好像没用上
def mne_apply(func, raw, verbose="WARNING"):
    """
    Apply function to data of `mne.io.RawArray`.
    Parameters
    ----------
    func: function
        Should accept 2d-array (channels x time) and return modified 2d-array
    raw: `mne.io.RawArray`
    verbose: bool
        Whether to log creation of new `mne.io.RawArray`.

    Returns
    -------
    transformed_set: Copy of `raw` with data transformed by given function.

    """
    new_data = func(raw.get_data())
    return mne.io.RawArray(new_data, raw.info, verbose=verbose)


def cheby1_bandpass(lowcut, highcut, fs, order=6):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    rp_value = 10 ** (3 / 20)
    b, a = cheby1(N=order, rp=rp_value, Wn=[low, high], btype='band')
    return b, a

def bandpass_filter(data, lowcut, highcut, fs, order=5):
    # b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    b, a = cheby1_bandpass(lowcut, highcut, fs, order=order)
    y = lfilter(b, a, data)
    return y

def bandpass_cnt(data, low_cut_hz, high_cut_hz, fs, filt_order=200, zero_phase=False):
    win = firwin(filt_order, [low_cut_hz, high_cut_hz], window='blackman', fs=fs, pass_zero='bandpass')
    data_bandpassed = lfilter(win, 1, data)
    if zero_phase:
        data_bandpassed = filtfilt(win, 1, data)
    return data_bandpassed

def butter_bandpass(data, lowcut, highcut, fs, order=4):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    y = lfilter(b, a, data)
    return y

def data_norm(data):  # 归一化
    data_copy = np.copy(data)
    for i in range(len(data)):
        data_copy[i] = data_copy[i] / np.max(abs(data[i]))

    return data_copy


def prepare_data_ea(data):
    data_preprocss = data_norm(data)
    data_ea = preprocess_ea(data_preprocss)
    data_pre = np.expand_dims(data_ea, axis=1)
    return data_pre


def preprocess_ea(data):
    R_bar = np.zeros((data.shape[1], data.shape[1]))
    for i in range(len(data)):
        R_bar += np.dot(data[i], data[i].T)
    R_bar_mean = R_bar / len(data)
    # assert (R_bar_mean >= 0 ).all(), 'Before squr,all element must >=0'
    for i in range(len(data)):
        data[i] = np.dot(np.linalg.inv(sqrtm(R_bar_mean)), data[i])
    return data

def blackman(data):  # data: ndarray with shape, nums, chans, samples
    return bandpass_cnt(data, low_cut_hz=2, high_cut_hz=38, fs=250)

def cheby6(data):
    return bandpass_filter(data, lowcut=2, highcut=38, fs=250)

def butterfilter(data):
    return butter_bandpass(data, lowcut=0.1, highcut=38, fs=250)
# data -> 先滤波（3） -> 归一化（3） -> 再对齐（3） ->
