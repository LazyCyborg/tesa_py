import mne
import numpy as np


def run_ssp_sir(
    fpath,
    ftype,
    mon,
    head_size=0.090,
    fix_stim=False,
    tmin_cut=-0.002,
    tmax_cut=0.005,
    nproj=1,
    drop_bad_epochs=True,
    bad_epo_th=1,
    bad_ch_th=3,
):
    """
    n_proj: int32 = 1 (number of projectors to compute and apply)
    """

    epochs_for_ssp, epochs, events, event_dict, bad_channels = preproc_ssp(
        fpath=fpath,
        ftype=ftype,
        mon=mon,
        head_size=head_size,
        fix_stim=fix_stim,
        tmin_cut=tmin_cut,
        tmax_cut=tmax_cut,
        bad_ch_th=bad_ch_th,
        drop_bad_epochs=drop_bad_epochs,
        bad_epo_th=bad_epo_th,
    )
    evoked_recon, epochs_recon = sir(
        epochs=epochs, epochs_for_ssp=epochs_for_ssp, events=events, n_proj=nproj
    )

    return evoked_recon, epochs_recon


def preproc_ssp(
    fpath,
    ftype="fif",
    sfreq=5000,
    head_size=0.090,
    mon="easycap-M1",
    tms_thresh=5000,
    fix_stim=False,
    tmin_cut=-0.002,
    tmax_cut=0.005,
    bad_ch_th=3,
    lfreq=2,
    hfreq=40,
    resample=1000,
    drop_bad_epochs=True,
    bad_epo_th=1,
):
    """
    head_size: float32 = 0.095 (0.060 for infant)
    mon: str
    tms_thresh: float32
    bad_ch_th: int (threshold for mne_faster bad channel detection)
    bad_epo_th: int (threshold for mne_faster bad epoch detection)
    """

    if ftype == "brainvision":
        raw = mne.io.read_raw_brainvision(fpath, preload=True)

        if "64" in raw.info.ch_names:
            montage_name = "easycap-M43"
            raw.drop_channels("64")
        else:
            montage_name = mon

        if "EMG1" in raw.info.ch_names:
            raw.drop_channels("EMG1")

        montage = mne.channels.make_standard_montage(montage_name, head_size=head_size)
        raw.set_montage(montage, on_missing="warn")

    elif ftype == "fif":
        raw = mne.io.read_raw_fif(fpath, preload=True)

        if "64" in raw.info.ch_names:
            montage_name = "easycap-M43"
            raw.drop_channels("64")
        else:
            montage_name = mon

        if "EMG1" in raw.info.ch_names:
            raw.drop_channels("EMG1")

        montage = mne.channels.make_standard_montage(montage_name, head_size=head_size)
        raw.set_montage(montage, on_missing="warn")

    elif ftype == "curry":
        raw = mne.io.read_raw_curry(fpath, preload=True)
        raw = rename_channels(raw)  # This function should be improved
        montage = mne.channels.make_standard_montage(mon, head_size=head_size)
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

        raw = remove_tms_pulse(raw, events, tmin, tmax)

    if fix_stim:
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

    print(
        f"\n \n REMOVED AND INTERPOLATED TMS PULSE BETWEEN {tmin_cut} and {tmax_cut} \n \n"
    )

    epochs_tmp = mne.Epochs(
        raw.copy()
        .filter(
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
        )
        .notch_filter(freqs=50),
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

    raw.interpolate_bads(reset_bads=True, method="MNE")

    epochs_for_ssp = mne.Epochs(
        raw.copy().filter(
            l_freq=100,
            h_freq=None,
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
        ),
        events=events,
        tmin=-1,
        tmax=1,
        detrend=None,
        baseline=None,
        preload=True,
    )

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
        detrend=None,
        baseline=(-1, -0.05),
        preload=True,
    )

    bad_epochs = find_bad_epochs(epochs, thres=bad_epo_th)

    if drop_bad_epochs:
        epochs.drop(bad_epochs)

    epochs.set_eeg_reference(ref_channels="average", projection=True)

    return epochs_for_ssp, epochs, events, event_dict, bad_channels


def sir(epochs, epochs_for_ssp, events, n_proj, plot_proj=False):
    bem = mne.make_sphere_model(
        r0="auto",
        head_radius="auto",
        info=epochs.info,
        relative_radii=(0.9, 0.92, 0.97, 1.0),
        sigmas=(0.33, 1.0, 0.004, 0.33),
        verbose=None,
    )

    src = mne.setup_volume_source_space(
        subject=None,
        pos=5.0,
        mri=None,
        sphere=bem,
        bem=bem,
        surface=None,
        mindist=5.0,
        exclude=0.0,
        subjects_dir=None,
        volume_label=None,
        add_interpolator=True,
        sphere_units="m",
        single_volume=False,
        n_jobs=None,
        verbose=None,
    )

    # Roughly according to eq 3 and 4 in the SSP-SIR paper where the forward solution is made from the original raw I think?
    fwd_orig = mne.make_forward_solution(
        epochs.info, trans=None, src=src, bem=bem, verbose=True
    )

    epochs.set_eeg_reference("average", projection=True)

    # Computing the projection vector from the high-pass filtered data
    # I think this is like eq 7 and 8 in th SSP-SIR paper
    proj_epochs = mne.compute_proj_epochs(
        epochs_for_ssp, n_eeg=n_proj, n_jobs=-1, verbose=True
    )

    # And as I understand when I add it to the original raw object it will contain information about the muscle artefacts
    epochs.add_proj(proj_epochs, remove_existing=False)

    if plot_proj:
        for p in proj_epochs:
            p.plot_topomap(
                epochs.info,
                sensors=True,
                show_names=False,
                contours=6,
                outlines="head",
                sphere=None,
                image_interp="cubic",
                extrapolate="auto",
                border="mean",
                res=64,
                size=1,
                cmap=None,
                vlim=(None, None),
                cnorm=None,
                colorbar=False,
                cbar_fmt="%3.1f",
                units=None,
                axes=None,
                show=True,
            )

    noise_cov = mne.make_ad_hoc_cov(epochs.info)

    inverse_operator = mne.minimum_norm.make_inverse_operator(
        epochs.info, forward=fwd_orig, noise_cov=noise_cov, loose=0, depth=None
    )

    print(f" \n \n SFREQ is now {epochs.info['sfreq']} \n \n")
    lambda2 = 1.0 / 9.0

    # As I understand the projector will be applied here
    # And the following steps are supposed to be according to eq 9, 10, 11 and 12 in the SSP-SIR paper
    stcs = mne.minimum_norm.apply_inverse_epochs(
        epochs, inverse_operator, lambda2=lambda2, method="MNE"
    )

    # And then the as I understand the original leadfield matrix is used here to reconstruct the raw data
    ev_recon_list = []
    for stc in stcs:
        ev_recon = mne.apply_forward(fwd_orig, stc, epochs.info)
        ev_recon_list.append(ev_recon)

    data = [ev.get_data() for ev in ev_recon_list]

    evoked = mne.combine_evoked(ev_recon_list, weights="equal")

    epochs_recon = mne.EpochsArray(
        data,
        evoked.info,
        events=None,
        tmin=-1.0,
        event_id=None,
        reject=None,
        flat=None,
        reject_tmin=None,
        reject_tmax=None,
        baseline=None,
        proj=True,
        on_missing="raise",
        metadata=None,
        selection=None,
        drop_log=None,
        raw_sfreq=None,
        verbose=None,
    )
    # del reconstructed_raw, raw, fwd_orig

    return evoked, epochs_recon
