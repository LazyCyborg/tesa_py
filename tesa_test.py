import mne
from mne.preprocessing import fix_stim_artifact, ICA
from mne_faster import find_bad_channels, find_bad_epochs

from tesa_py import (
    tesa_interp_data_cs,
    tesa_replace_constant_amplitude,
    tesa_ica_select,
    notch_filter_epochs,
    rename_channels,
)


def preproc(
    filename: str,
    ftype: str = ".vhdr",
    sfreq: int = 5000,
    head_size: float = 0.070,
    montage_name: str = "standard-1020",
    tms_thresh: int = 5000,
    tmin_cut: float = -0.002,
    tmax_cut: float = 0.005,
    bad_ch_th: int = 3,
    lfreq: float = 2,
    hfreq: float = 40,
    filt: str = "lowpass-highpass-notch",
    drop_bad_epochs: bool = True,
    drop_bad_channels: bool = False,
    bad_epo_th: int = 1,
):
    """
    Order of steps are taken from:
    Rogasch et al., 2019
    https://www.brainstimjrnl.com/cms/10.1016/j.brs.2019.07.009/attachment/5456e636-fab2-413d-b3d0-139b61a6c681/mmc1.pdf
    """

    raw = mne.io.read_raw_curry(filename, preload=True)
    raw = rename_channels(raw)  # This function should be improved
    montage = mne.channels.make_standard_montage(montage_name)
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

    tmin, tmax = tmin_cut, tmax_cut

    epochs = mne.Epochs(
        raw,
        events=events,
        tmin=-1,
        tmax=1,
        detrend=None,
        baseline=(-0.5, -0.01),
        preload=True,
    )

    epochs = tesa_interp_data_cs(
        epochs, inst_type="epochs", tmin=tmin, tmax=tmax, events=events
    )

    ## This seems shaky.. probably better not to do this
    epochs.downsample(1000)

    print(
        f"\n \n REMOVED AND INTERPOLATED TMS PULSE BETWEEN {tmin_cut} and {tmax_cut} using cubic interpolation \n \n"
    )

    epochs.info["bads"] = find_bad_channels(epochs, thres=bad_ch_th)
    bad_channels = epochs.info["bads"]
    bad_epochs = find_bad_epochs(epochs, thres=bad_epo_th)
    epochs.drop(bad_epochs)

    epochs = tesa_replace_constant_amplitude(
        epochs, inst_type="epochs", tmin=tmin, tmax=tmax, events=events
    )

    # MNE automatically excludes bad channels from ICA
    ica1 = ICA(n_components=30, max_iter="auto", random_state=42)
    ica1.fit(epochs)
    ica1.exclude = tesa_ica_select(epochs, ica1, True)

    ica1.apply(epochs)

    fix_stim_artifact(
        epochs,
        events=events,
        event_id=None,
        tmin=tmin_cut,
        tmax=tmax_cut,
        baseline=None,
        mode="linear",
        stim_channel=None,
        picks=None,
    )

    epochs.filter(
        l_freq=1,
        h_freq=100,
        picks=None,
        filter_length="auto",
        l_trans_bandwidth="auto",
        h_trans_bandwidth="auto",
        n_jobs=-1,
        method="iir",
        iir_params=dict(order=4, ftype="butter", output="sos"),
        phase="zero",
        fir_window="hamming",
        fir_design="firwin",
        skip_by_annotation=("edge", "bad_acq_skip"),
        pad="reflect_limited",
        verbose=True,
    )
    epochs = notch_filter_epochs(epochs)

    ica2 = ICA(n_components=30, max_iter="auto", random_state=42)
    ica2.fit(epochs)
    ica2.exclude = tesa_ica_select(epochs, ica2, True)

    ica2.apply(epochs)

    epochs.interpolate_bads()

    epochs.set_eeg_reference("average")

    return epochs, bad_channels, bad_epochs
