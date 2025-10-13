import numpy as np
import mne
from scipy.stats import zscore

import matplotlib.pyplot as plt


def _detect_tms_muscle(ica, inst, tms_muscle_win, tms_muscle_thresh):
    sources = ica.get_sources(inst).get_data()
    times = inst.times * 1000
    t_start_idx = np.argmin(np.abs(times - tms_muscle_win[0]))
    t_end_idx = np.argmin(np.abs(times - tms_muscle_win[1]))
    if isinstance(inst, mne.Epochs):
        sources = np.mean(sources, axis=0)
    mean_abs_amplitude = np.mean(np.abs(sources), axis=-1)
    window_abs_amplitude = np.mean(np.abs(sources[..., t_start_idx:t_end_idx]), axis=-1)
    ratios = window_abs_amplitude / mean_abs_amplitude
    rejected_idx = np.where(ratios >= tms_muscle_thresh)[0]
    return rejected_idx, ratios


def _detect_blinks(ica, inst, blink_elecs, blink_thresh):
    components = ica.get_components()
    ch_names = ica.ch_names
    elec_idx = [ch_names.index(ch) for ch in blink_elecs if ch in ch_names]
    if len(elec_idx) < 1:
        return np.array([])
    z_scored_comps = zscore(components, axis=0)
    scores = np.mean(z_scored_comps[elec_idx, :], axis=0)
    rejected_idx = np.where(np.abs(scores) >= blink_thresh)[0]
    return rejected_idx, scores


def _detect_lateral_eye_movements(ica, inst, move_elecs, move_thresh):
    components = ica.get_components()
    ch_names = ica.ch_names
    elec_idx = [ch_names.index(ch) for ch in move_elecs if ch in ch_names]
    if len(elec_idx) != 2:
        return np.array([])
    z_scored_comps = zscore(components, axis=0)
    scores = z_scored_comps[elec_idx, :].T
    cond1 = (scores[:, 0] >= move_thresh) & (scores[:, 1] <= -move_thresh)
    cond2 = (scores[:, 1] >= move_thresh) & (scores[:, 0] <= -move_thresh)
    rejected_idx = np.where(cond1 | cond2)[0]
    return rejected_idx, scores


def _detect_persistent_muscle(
    ica, inst, muscle_thresh, muscle_freq_in=None, muscle_freq_ex=None
):
    sfreq = inst.info["sfreq"]
    sources = ica.get_sources(inst)
    spectrum = sources.compute_psd(
        method="welch", fmin=1.0, fmax=100.0, picks="all", n_jobs=-1
    )
    psds, freqs = spectrum.get_data(return_freqs=True)
    if psds.ndim == 3:
        psds = psds.mean(axis=0)
    slopes = []
    for i in range(ica.n_components_):
        p = psds[i]
        f = freqs.copy()
        if muscle_freq_in:
            mask = (f >= muscle_freq_in[0]) & (f <= muscle_freq_in[1])
            p, f = p[mask], f[mask]

        valid_mask = (p > 0) & (f > 0)
        if np.sum(valid_mask) < 2:
            slopes.append(0)
            continue
        fit = np.polyfit(np.log10(f[valid_mask]), np.log10(p[valid_mask]), 1)
        slopes.append(fit[0])
    slopes = np.array(slopes)
    rejected_idx = np.where(slopes >= muscle_thresh)[0]
    return rejected_idx, slopes


def _detect_electrode_noise(ica, inst, elec_noise_thresh):
    components = ica.get_components()
    z_scored_comps = zscore(components, axis=0)
    scores = np.max(np.abs(z_scored_comps), axis=0)
    rejected_idx = np.where(scores >= elec_noise_thresh)[0]
    return rejected_idx, scores


def _plot_classification_summary(comp_idx, reasons, all_scores, thresholds):
    """
    Creates an informative dashboard plot explaining why a single component was flagged.
    This version provides more context and uses a cleaner design.
    """
    n_reasons = len(reasons)
    # Create a figure with subplots arranged vertically
    fig, axes = plt.subplots(n_reasons, 1, figsize=(8, 3 * n_reasons), squeeze=False)
    axes = axes.flatten()

    for i, reason in enumerate(reasons):
        ax = axes[i]

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.yaxis.set_ticks_position("left")
        ax.xaxis.set_ticks_position("bottom")

        if reason == "TMS Muscle":
            score = all_scores["tms_muscle"][comp_idx]
            thresh_info = thresholds.get("tms_muscle", {})
            thresh_val = thresh_info.get("value", "N/A")
            time_win = thresh_info.get("win", ["?", "?"])

            ax.set_title(
                f"TMS Muscle Activity (Window: {time_win[0]}-{time_win[1]} ms)",
                fontweight="bold",
            )
            bar = ax.barh(
                "Score / Threshold",
                score,
                color="tomato" if score >= thresh_val else "skyblue",
                height=0.5,
            )
            ax.axvline(
                thresh_val,
                color="red",
                linestyle="--",
                label=f"Threshold ({thresh_val})",
            )
            ax.bar_label(bar, fmt=f"%.2f", padding=5)
            ax.legend(loc="upper right")
            ax.set_xlabel("Amplitude Ratio")

        elif reason == "Blink":
            score = all_scores["blink"][comp_idx]
            thresh_info = thresholds.get("blink", {})
            thresh_val = thresh_info.get("value", "N/A")
            elecs = thresh_info.get("elecs", ["?", "?"])

            ax.set_title(f"Blink (Electrodes: {', '.join(elecs)})", fontweight="bold")
            bar = ax.barh(
                "Abs. Z-Score",
                np.abs(score),
                color="tomato" if np.abs(score) >= thresh_val else "skyblue",
                height=0.5,
            )
            ax.axvline(
                thresh_val,
                color="red",
                linestyle="--",
                label=f"Threshold ({thresh_val})",
            )
            ax.bar_label(bar, fmt=f"%.2f (Actual: {score:.2f})", padding=5)
            ax.legend(loc="upper right")
            ax.set_xlabel("Mean Absolute Z-Score")

        elif reason == "Eye Movement":
            score_pair = all_scores["move"][comp_idx]
            thresh_info = thresholds.get("move", {})
            thresh_val = thresh_info.get("value", "N/A")
            elecs = thresh_info.get("elecs", ["Elec 1", "Elec 2"])

            ax.set_title(
                f"Lateral Eye Movement (Electrodes: {', '.join(elecs)})",
                fontweight="bold",
            )
            bars = ax.bar(elecs, np.abs(score_pair), color="skyblue", width=0.6)

            ax.bar_label(bars, labels=[f"{s:.2f}" for s in score_pair], padding=3)
            ax.axhline(
                thresh_val,
                color="red",
                linestyle="--",
                label=f"Threshold ({thresh_val})",
            )
            ax.legend(loc="upper right")
            ax.set_ylabel("Absolute Z-Score")

        elif reason == "Persistent Muscle":
            score = all_scores["muscle"][comp_idx]
            thresh_info = thresholds.get("muscle", {})
            thresh_val = thresh_info.get("value", "N/A")
            freq_range = thresh_info.get("freq_in", ["?", "?"])

            ax.set_title(
                f"Persistent Muscle (Fit over {freq_range[0]}-{freq_range[1]} Hz)",
                fontweight="bold",
            )
            bar = ax.barh(
                "Log-Log Slope",
                score,
                color="tomato" if score >= thresh_val else "skyblue",
                height=0.5,
            )
            ax.axvline(
                thresh_val,
                color="red",
                linestyle="--",
                label=f"Threshold ({thresh_val})",
            )
            ax.bar_label(bar, fmt=f"%.2f", padding=5)
            ax.legend(loc="upper right")
            ax.set_xlabel("Slope of Power Spectrum")

        elif reason == "Electrode Noise":
            score = all_scores["elec_noise"][comp_idx]
            thresh_val = thresholds.get("elec_noise", {}).get("value", "N/A")

            ax.set_title("Electrode Noise", fontweight="bold")
            bar = ax.barh(
                "Max Z-Score",
                score,
                color="tomato" if score >= thresh_val else "skyblue",
                height=0.5,
            )
            ax.axvline(
                thresh_val,
                color="red",
                linestyle="--",
                label=f"Threshold ({thresh_val})",
            )
            ax.bar_label(bar, fmt=f"%.2f", padding=5)
            ax.legend(loc="upper right")
            ax.set_xlabel("Max Z-Score Across All Electrodes")

    fig.suptitle(f"Component {comp_idx} - Classification Summary", fontsize=16, y=1.02)
    plt.tight_layout()

    return fig


def tesa_comp_select(ica, inst, **kwargs):
    """
    Classifies ICA components and returns plots for suggested artifacts.
    Defaults are taken straight from https://github.com/nigelrogasch/TESA/blob/master/tesa_compselect.m

    Returns:
        tuple: A tuple containing:
            - suggested_indices (list): Sorted list of component indices flagged as artifacts.
            - figures (list): List of matplotlib Figure objects for each flagged component.
    """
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

    rejection_reasons = {i: [] for i in range(ica.n_components_)}
    all_scores = {}
    thresholds = {}

    if options["tmsMuscle"]:
        rejected_idx, scores = _detect_tms_muscle(
            ica, inst, options["tmsMuscleWin"], options["tmsMuscleThresh"]
        )
        all_scores["tms_muscle"] = scores
        thresholds["tms_muscle"] = {
            "value": options["tmsMuscleThresh"],
            "win": options["tmsMuscleWin"],
        }
        for idx in rejected_idx:
            rejection_reasons[idx].append("TMS Muscle")

    if options["blink"]:
        rejected_idx, scores = _detect_blinks(
            ica, inst, options["blinkElecs"], options["blinkThresh"]
        )
        all_scores["blink"] = scores
        thresholds["blink"] = {
            "value": options["blinkThresh"],
            "elecs": options["blinkElecs"],
        }
        for idx in rejected_idx:
            rejection_reasons[idx].append("Blink")

    if options["move"]:
        rejected_idx, scores = _detect_lateral_eye_movements(
            ica, inst, options["moveElecs"], options["moveThresh"]
        )
        all_scores["move"] = scores
        thresholds["move"] = {
            "value": options["moveThresh"],
            "elecs": options["moveElecs"],
        }
        for idx in rejected_idx:
            rejection_reasons[idx].append("Eye Movement")

    if options["muscle"]:
        rejected_idx, scores = _detect_persistent_muscle(
            ica,
            inst,
            options["muscleThresh"],
            options["muscleFreqIn"],
            options["muscleFreqEx"],
        )
        all_scores["muscle"] = scores
        thresholds["muscle"] = {
            "value": options["muscleThresh"],
            "freq_in": options["muscleFreqIn"],
        }
        for idx in rejected_idx:
            rejection_reasons[idx].append("Persistent Muscle")

    if options["elecNoise"]:
        rejected_idx, scores = _detect_electrode_noise(
            ica, inst, options["elecNoiseThresh"]
        )
        all_scores["elec_noise"] = scores
        thresholds["elec_noise"] = {"value": options["elecNoiseThresh"]}
        for idx in rejected_idx:
            rejection_reasons[idx].append("Electrode Noise")

    suggested_indices = sorted(
        [idx for idx, reasons in rejection_reasons.items() if reasons]
    )
    figures = []

    print("\n \n  ***Comoponent classification based on thresholds***\n")
    if not suggested_indices:
        print("No components were automatically flagged as artifacts.")
    else:
        print(f"Flagged {len(suggested_indices)} components: {suggested_indices}\n \n")

    for comp_idx in suggested_indices:
        reasons = rejection_reasons[comp_idx]
        fig = _plot_classification_summary(comp_idx, reasons, all_scores, thresholds)
        figures.append(fig)

    return suggested_indices, figures
