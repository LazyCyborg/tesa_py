import mne
import numpy as np
from mne_faster import find_bad_channels, find_bad_epochs


def preproc(
    filename: str,
    ftype: str = ".vhdr",
    sfreq: int = 5000,
    head_size: float = 0.070,
    montage: str = "easycap-M1",
    tms_thresh: int = 5000,
    fix_stim: bool = False,
    tmin_cut: float = -0.002,
    tmax_cut: float = 0.005,
    artefactr: str = "cubic-spline",
    bad_ch_th: int = 3,
    lfreq: float = 2,
    hfreq: float = 40,
    filt: str = "lowpass-highpass-notch",
    drop_bad_epochs: bool = True,
    drop_bad_channels: bool = False,
    bad_epo_th: int = 1,
):
    """
    head_size: float32 = 0.095 (0.060 for infant)
    mon: str
    tms_thresh: float32
    bad_ch_th: int (threshold for mne_faster bad channel detection)
    bad_epo_th: int (threshold for mne_faster bad epoch detection)
    """

    if ftype == ".vhdr":
        raw = mne.io.read_raw_brainvision(filename, preload=True)

        if "64" in raw.info.ch_names:
            montage_name = "easycap-M43"
            raw.drop_channels("64")
        else:
            montage_name = montage

        if "EMG1" in raw.info.ch_names:
            raw.drop_channels("EMG1")

        montage = mne.channels.make_standard_montage(montage_name, head_size=head_size)
        raw.set_montage(montage, on_missing="warn")

    elif ftype == ".fif":
        raw = mne.io.read_raw_fif(filename, preload=True)

        if "64" in raw.info.ch_names:
            montage_name = "easycap-M43"
            raw.drop_channels("64")
        else:
            montage_name = montage

        if "EMG1" in raw.info.ch_names:
            raw.drop_channels("EMG1")

        montage = mne.channels.make_standard_montage(montage_name, head_size=head_size)
        raw.set_montage(montage, on_missing="warn")

    elif ftype == "curry":
        raw = mne.io.read_raw_curry(filename, preload=True)
        raw = rename_channels(raw)  # This function should be improved
        montage = mne.channels.make_standard_montage(montage_name, head_size=head_size)
        raw.set_montage(montage)

    event_descriptions = ["Response/R128", "Stimulus/A", "128", "191"]

    events, event_dict = None, None

    for desc in event_descriptions:
        try:
            events, event_dict = mne.events_from_annotations(raw, event_id={desc: 1})
            print(f"Successfully found events using description: '{desc}'")
            break
        except Exception:
            print(f"Could not find events for description: '{desc}'. Trying next...")

    if events is None:
        print(
            f"Could not find any standard event annotations. Looking for pulses using threshold {tms_thresh}"
        )
        events, event_dict = find_pulse(raw, sfreq=sfreq, thresh=tms_thresh, plot=False)

    tmin, tmax = tmin_cut, tmax_cut

    if artefactr == "fix_stim":
        raw = mne.preprocessing.fix_stim_artifact(
            raw,
            events=events,
            event_id=None,
            tmin=tmin,
            tmax=tmax,
            baseline=(-0.2, -0.1),
            mode="constant",
            stim_channel=None,
            picks=None,
        )
        print(f"\n \n FIXED TMS PULSE WITH MNE BETWEEN {tmin_cut} and {tmax_cut} \n \n")

    elif artefactr == "arart":
        print(" \n ###### FITTING AR MODEL to individual channels.. ###### \n")
        raw = repair_artifact_ar(
            raw, events, tmin=tmin, tmax=tmax, model_fit_duration=0.050, ar_lags=25
        )

    elif artefactr == "cubic-spline":
        raw = remove_tms_pulse(raw, events, tmin, tmax)

        print(
            f"\n \n REMOVED AND INTERPOLATED TMS PULSE BETWEEN {tmin_cut} and {tmax_cut} using cubic interpolation \n \n"
        )

    epochs_tmp = mne.Epochs(
        raw.copy().filter(
            l_freq=1,
            h_freq=40,
            picks=None,
            filter_length="auto",
            l_trans_bandwidth="auto",
            h_trans_bandwidth="auto",
            n_jobs=-1,
            method="fir",
            iir_params=None,
            phase="zero",
            fir_window="hamming",
            fir_design="firwin",
            skip_by_annotation=("edge", "bad_acq_skip"),
            pad="reflect_limited",
            verbose=True,
        ),
        events=events,
        tmin=-1,
        tmax=1,
        detrend=None,
        baseline=None,
        preload=True,
    )

    bad_channels = find_bad_channels(epochs_tmp, thres=bad_ch_th)
    bad_channels += raw.info["bads"]

    raw.info["bads"] = bad_channels

    if drop_bad_channels == True:
        raw.drop_channels(bad_channels)
    else:
        raw.interpolate_bads()

    if filt == "bandpass-notch":
        epochs = mne.Epochs(
            raw.filter(
                l_freq=lfreq,
                h_freq=hfreq,
                picks=None,
                filter_length="auto",
                l_trans_bandwidth="auto",
                h_trans_bandwidth="auto",
                n_jobs=-1,
                method="fir",
                iir_params=None,
                phase="zero",
                fir_window="hamming",
                fir_design="firwin",
                skip_by_annotation=("edge", "bad_acq_skip"),
                pad="reflect_limited",
                verbose=None,
            ).notch_filter(50),
            events=events,
            tmin=-1,
            tmax=1,
            detrend=1,
            baseline=None,
            preload=True,
        )
    elif filt == "notch":
        epochs = mne.Epochs(
            raw.notch_filter(np.arange(50, 251, 50)),
            events=events,
            tmin=-1,
            tmax=1,
            detrend=1,
            baseline=None,
            preload=True,
        )

    elif filt == "no-filter":
        epochs = mne.Epochs(
            raw, events=events, tmin=-1, tmax=1, detrend=1, baseline=None, preload=True
        )

    bad_epochs = find_bad_epochs(epochs, thres=bad_epo_th)

    if drop_bad_epochs:
        epochs.drop(bad_epochs)

    # RESAMPLING AS THE LAST STEP since reconstructing the raw data from sfreq > 300 Hz takes up large ammounts of RAM
    # raw, events = raw.resample(resample, events=events)

    # print(f" \n \n Resampled to {raw.info['sfreq']} \n \n")

    return epochs, events, event_dict, bad_channels


def remove_tms_pulse(raw, events, tmin, tmax):
    from scipy.interpolate import CubicSpline, Akima1DInterpolator

    raw.load_data()

    def remove_tms(y):
        s_start = int(np.ceil(raw.info["sfreq"] * tmin))
        s_end = int(np.ceil(raw.info["sfreq"] * tmax))
        for event_idx in events[1:, 0]:
            first_samp = int(event_idx) - raw.first_samp + s_start
            last_samp = int(event_idx) - raw.first_samp + s_end
            x = np.array([first_samp, last_samp])
            f = CubicSpline(x, y[[first_samp, last_samp]])
            xnew = np.arange(first_samp, last_samp)
            interp_data = f(xnew)
            y[first_samp:last_samp] = interp_data
        return y

    raw.apply_function(remove_tms, picks="all", verbose=False)

    return raw


from statsmodels.tsa.ar_model import AutoReg


def repair_artifact_ar(
    raw, events, tmin=-0.005, tmax=0.025, model_fit_duration=0.050, ar_lags=25
):
    raw.load_data()
    sfreq = raw.info["sfreq"]

    def repair_channel(channel_data):
        s_artifact_start = int(np.ceil(sfreq * tmin))
        s_artifact_end = int(np.ceil(sfreq * tmax))
        s_model_fit_len = int(np.ceil(sfreq * model_fit_duration))

        for event_samp in events[:, 0]:
            event_idx = event_samp - raw.first_samp

            artifact_win_start = event_idx + s_artifact_start
            artifact_win_end = event_idx + s_artifact_end
            fit_win_start = artifact_win_start - s_model_fit_len
            fit_win_end = artifact_win_start

            pre_artifact_segment = channel_data[fit_win_start:fit_win_end]

            model = AutoReg(pre_artifact_segment, lags=ar_lags, old_names=False).fit()

            n_predict = artifact_win_end - artifact_win_start
            predicted_signal = model.predict(
                start=len(pre_artifact_segment),
                end=len(pre_artifact_segment) + n_predict - 1,
                dynamic=False,
            )

            if len(predicted_signal) == n_predict:
                channel_data[artifact_win_start:artifact_win_end] = predicted_signal

        return channel_data

    raw.apply_function(repair_channel, picks="all", verbose=False)

    return raw


def find_pulse(raw, sfreq, thresh=500, plot=False):
    # Might be useful to exclude some really bad channels before if it's impossible to catch the pulse?
    data = raw.get_data()

    from scipy.signal import butter, filtfilt
    import matplotlib.pyplot as plt
    import mne
    import numpy as np

    # Filter parameters
    cutoff_freq = 2  # Cutoff frequency in Hz
    fs = sfreq  # Sampling rate in Hz
    order = 4
    nyq = 0.5 * fs
    normal_cutoff = cutoff_freq / nyq
    b, a = butter(order, normal_cutoff, btype="highpass")
    filtered_data = filtfilt(b, a, data)
    times = raw.times * 1000  # Get the 1-dimensional time array
    # Just getting the GFP as in done in MNE
    gfp_data = np.std(filtered_data, axis=0, ddof=0) * 1e6

    if plot:
        plt.figure(figsize=(20, 4))
        plt.plot(times, gfp_data)

    # Just an arbitrary threshold for the GFP which should catch the TMS-pulses
    # Should just be possible to tweak that and the filter so that one can catch all the pulses
    over_thres = gfp_data > thresh

    pulses = np.where(over_thres)

    Annotations = mne.Annotations(onset=0, duration=1e-6, description="START")
    for n in range(len(pulses[0])):
        idx = pulses[0][n]
        onset = idx / raw.info["sfreq"]
        Annotations.append(onset=onset, duration=1e-6, description="TMS")
    raw.set_annotations(Annotations)
    raw.annotations.delete(0)

    events_from_annot, event_dict = mne.events_from_annotations(raw)
    print(event_dict)
    print(f"Number of events: {len(events_from_annot)}")

    return events_from_annot, event_dict


def rename_channels(raw):
    wrong_names = ["FP1", "FP2", "FZ", "CZ", "PZ", "IZ", "CPZ", "FCZ", "POZ", "OZ"]

    rename_dict = {
        "FP1": "Fp1",
        "FP2": "Fp2",
        "FZ": "Fz",
        "CZ": "Cz",
        "PZ": "Pz",
        "IZ": "Iz",
        "CPZ": "CPz",
        "FCZ": "FCz",
        "POZ": "POz",
        "OZ": "Oz",
    }

    for ch in raw.info.ch_names:
        if ch in wrong_names:
            raw.rename_channels({ch: rename_dict[ch]})

    return raw


# My preferred way to plot the GFP
def plot_gfp(evoked, times, xlim):
    import numpy as np
    import plotly.graph_objects as go

    idx_s, idx_e = evoked.time_as_index(xlim)
    data = evoked.get_data()  # Get the evoked data as a numpy array
    times = times[idx_s:idx_e] * 1000  # Get the 1-dimensional time array
    gfp_data = (
        np.std(data, axis=0, ddof=0) * 1e6
        # Just calculating the standard deviation across the time (x) axis, rescaling to μV from V and specifying the population std
    )
    data_to_plot = gfp_data[idx_s:idx_e]
    fig = go.Figure()
    fig.update_layout(
        title=dict(text="Global Field Power (GFP) before and after stimulation"),
        xaxis=dict(title=dict(text="Time (ms)")),
        yaxis=dict(title=dict(text='GFP (µV)"')),
    )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=data_to_plot,
            mode="lines",
            name="lines",
            hovertemplate="Time: %{x:.1f} ms<br>GFP: %{y:.3f} µV<extra></extra>",
        )
    )
    fig.add_vline(
        x=0,
        line_width=0.5,
        line_dash="dash",
        line_color="black",
        annotation_text="stimulation",
    )
    fig.show()


# ONLY FOR JUPYTER NOTEBOOKS


def ica_select(epochs, ICA):
    global ica
    ica = ICA
    global original_epochs
    original_epochs = epochs.copy()
    global to_remove
    to_remove = []

    def remove_comp(n):
        global to_remove, original_epochs, ica
        to_remove.append(n)
        temp_epochs = original_epochs.copy()
        ica.apply(temp_epochs, exclude=to_remove)

        # temp_epochs.average().plot();
        ica.plot_overlay(original_epochs.average(), exclude=to_remove)

    import ipywidgets as widgets
    from IPython.display import display
    import matplotlib.pyplot as plt

    number_of_components = list(range(ica.n_components))
    ncs = [str(n) for n in number_of_components]

    output = widgets.Output()
    w = widgets.Dropdown(
        options=ncs,
        value="0",
        description="Component index:",
        disabled=False,
    )

    def on_change(change):
        if change["type"] == "change" and change["name"] == "value":
            selected_comp = int(change["new"])
            output.clear_output()
            with output:
                ica.plot_properties(original_epochs, picks=selected_comp)

    w.observe(on_change)

    b = widgets.Button(
        description="Exclude",
        disabled=False,
        button_style="",  # 'success', 'info', 'warning', 'danger' or ''
        tooltip="Click me",
        icon="check",
    )

    def on_button_clicked(b):
        output.clear_output()
        with output:
            remove_comp(int(w.value))

    b.on_click(on_button_clicked)
    display(w, b, output)

    return to_remove
