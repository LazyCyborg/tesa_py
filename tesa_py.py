from typing import Optional
import numpy as np

from tesa_comp_select import tesa_comp_select


def remove_tms_pulse(raw, events, tmin, tmax):
    from scipy.interpolate import CubicSpline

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


def notch_filter_epochs(epochs):
    from mne.filter import construct_iir_filter, filter_data

    iir_params = construct_iir_filter(
        iir_params=dict(order=4, ftype="butter", output="sos"),
        f_pass=[48, 52],
        f_stop=None,
        sfreq=epochs.info["sfreq"],
        btype="bandstop",
        phase="zero",
    )

    def apply_bandstop(x):
        return filter_data(
            x,
            sfreq=epochs.info["sfreq"],
            l_freq=None,
            h_freq=None,
            method="iir",
            iir_params=iir_params,
            phase="zero",
        )

    epochs.apply_function(apply_bandstop, picks="all", channel_wise=True)

    return epochs


def tesa_interp_data_cs(
    inst,
    inst_type: str,
    tmin: Optional[int],
    tmax: Optional[int],
    events: Optional[np.ndarray],
):
    from scipy.interpolate import CubicSpline

    if inst_type == "raw":
        inst.load_data()

        def remove_tms(y):
            s_start = int(np.ceil(inst.info["sfreq"] * tmin))
            s_end = int(np.ceil(inst.info["sfreq"] * tmax))
            for event_idx in events[1:, 0]:
                first_samp = int(event_idx) - inst.first_samp + s_start
                last_samp = int(event_idx) - inst.first_samp + s_end
                x = np.array([first_samp, last_samp])
                f = CubicSpline(x, y[[first_samp, last_samp]])
                xnew = np.arange(first_samp, last_samp)
                interp_data = f(xnew)
                y[first_samp:last_samp] = interp_data
            return y

        inst.apply_function(remove_tms, picks="all", verbose=False)

    elif inst_type == "epochs":
        s_start = int(np.ceil(inst.info["sfreq"] * tmin))
        s_end = int(np.ceil(inst.info["sfreq"] * tmax))
        e_start = int(np.ceil(inst.info["sfreq"] * inst.tmin))
        first_samp = s_start - e_start
        last_samp = s_end - e_start

        def remove_tms_epoch(y):
            x = np.array([first_samp, last_samp])
            f = CubicSpline(x, y[[first_samp, last_samp]])
            xnew = np.arange(first_samp, last_samp)
            interp_data = f(xnew)
            y[first_samp:last_samp] = interp_data
            return y

        inst.apply_function(remove_tms_epoch, picks="all", verbose=False)

    return inst


def tesa_replace_constant_amplitude(
    inst,
    inst_type: str,
    tmin: Optional[int],
    tmax: Optional[int],
    events: Optional[np.ndarray],
):
    if inst_type == "raw":
        inst.load_data()

        def remove_tms(y):
            s_start = int(np.ceil(inst.info["sfreq"] * tmin))
            s_end = int(np.ceil(inst.info["sfreq"] * tmax))
            for event_idx in events[1:, 0]:
                first_samp = int(event_idx) - inst.first_samp + s_start
                last_samp = int(event_idx) - inst.first_samp + s_end
                y[first_samp:last_samp] = 0
            return y

        inst.apply_function(remove_tms, picks="all", verbose=False)

    elif inst_type == "epochs":
        s_start = int(np.ceil(inst.info["sfreq"] * tmin))
        s_end = int(np.ceil(inst.info["sfreq"] * tmax))
        e_start = int(np.ceil(inst.info["sfreq"] * inst.tmin))
        first_samp = s_start - e_start
        last_samp = s_end - e_start

        def remove_tms_epoch(y):
            y[first_samp:last_samp] = 0
            return y

        inst.apply_function(remove_tms_epoch, picks="all", verbose=False)

    return inst


def repair_artifact_ar(
    raw, events, tmin=-0.005, tmax=0.025, model_fit_duration=0.050, ar_lags=25
):
    from statsmodels.tsa.ar_model import AutoReg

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


def tesa_ica_select(epochs, ICA, use_tesa_comp_select, **kwargs):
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

    number_of_components = list(range(ica.n_components))
    ncs = [str(n) for n in number_of_components]

    if tesa_comp_select:
        defaults = {
            "tmsMuscle": True,
            "tmsMuscleThresh": 8,
            "tmsMuscleWin": [11, 30],
            "blink": True,
            "blinkThresh": 2.5,
            "blinkElecs": ["Fp1", "Fp2"],
            "move": True,
            "moveThresh": 2.0,
            "moveElecs": ["F7", "F8"],
            "muscle": True,
            "muscleThresh": -0.31,
            "muscleFreqIn": [7, 70],
            "muscleFreqEx": [48, 52],
            "elecNoise": True,
            "elecNoiseThresh": 4,
        }

        options = defaults.copy()
        options.update(kwargs)

        suggested_comps, figures = tesa_comp_select(ica=ICA, inst=epochs, **options)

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
            if tesa_comp_select and selected_comp in suggested_comps:
                figure_index = suggested_comps.index(selected_comp)
                fig_to_show = figures[figure_index]
                with output:
                    display(fig_to_show)

    w.observe(on_change)

    b = widgets.Button(
        description="Exclude",
        disabled=False,
        button_style="",  # 'success', 'info', 'warning', 'danger' or ''
        tooltip="Exclude ica component and plot overlay",
        icon="check",
    )

    def on_button_clicked(b):
        output.clear_output()
        with output:
            remove_comp(int(w.value))

    b.on_click(on_button_clicked)
    display(w, b, output)

    return to_remove
