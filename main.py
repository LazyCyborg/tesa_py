import os
import io
import toga
from toga.style import Pack
import matplotlib.pyplot as plt
from toga import ImageView, ScrollContainer
from toga import Image
from mne.preprocessing import ICA

from parse import parse_path
from TMSEEGpreproc import preproc
from tesa_comp_select import tesa_comp_select


def build(app):
    app.file_paths = []
    app.file_type = ".vhdr"
    app.single_eeg_file = None
    app.output_folder = None
    app.sfreq = 5000
    app.head_size = 0.07
    app.montage = "easycap-M1"
    app.tms_thresh = 5000
    app.tmin_cut = -0.002
    app.tmax_cut = 0.005
    app.artefactr = "cubic-spline"
    app.bad_ch_th = 2
    app.lfreq = 1
    app.hfreq = 40
    app.filt = "bandpass-notch"
    app.drop_bad_epochs = True
    app.drop_bad_channels = False
    app.bad_epo_th = 1
    app.ica_instance = None
    app.epochs_instance = None
    app.ica = False
    app.ica_exclude_list = []
    app.component_selection = None
    app.exclude_label = None
    app.overlay_view = None
    app.properties_view = None
    app.tesa_comp_select_on = False
    app.tms_muscle_on = False
    app.blink_on = False
    app.move_on = False
    app.muscle_on = False
    app.elec_noise_on = False
    app.tms_muscle_thresh = 8
    app.tms_muscle_win = [11, 30]
    app.blink_thresh = 2.5
    app.blink_elecs = ["Fp1", "Fp2"]
    app.move_thresh = 2.0
    app.move_elecs = ["F7", "F8"]
    app.muscle_thresh = -0.31
    app.muscle_freq_in = [7, 70]
    app.muscle_freq_ex = [48, 52]
    app.elec_noise_thresh = 4
    app.suggested_indices = []
    app.summary_figures = {}
    box = toga.Box(style=Pack(direction="column"))

    async def show_input_file_dialog(widget):
        input_file_dialog = toga.OpenFileDialog(title="Select single EEG file")
        selected_path = await app.main_window.dialog(input_file_dialog)
        if selected_path is not None:
            app.single_eeg_file = selected_path
            print(f"File selected: {selected_path}")
        else:
            print("File selection was cancelled.")

    async def show_input_folder_dialog(widget):
        input_folder_dialog = toga.SelectFolderDialog(
            title="Select folder with EEG files"
        )
        selected_path = await app.main_window.dialog(input_folder_dialog)
        if selected_path is not None:
            result = parse_path(str(selected_path), selection.value)
            app.file_paths.append(result)
        else:
            print("Folder selection was cancelled.")

    async def show_output_folder_dialog(widget):
        output_folder_dialog = toga.SelectFolderDialog(
            title="Select folder for output files"
        )
        selected_path = await app.main_window.dialog(output_folder_dialog)
        if selected_path is not None:
            app.output_folder = str(selected_path)
            print(f"Output folder set to: {app.output_folder}")
        else:
            print("Folder selection was cancelled.")

    async def apply_ica_and_save(widget):
        to_remove = app.ica_exclude_list
        app.ica_instance.exclude = to_remove
        epochs_ica = app.ica_instance.apply(app.epochs_instance.copy())

        base_name = os.path.basename(app.single_eeg_file)
        name_without_ext = os.path.splitext(base_name)[0]
        new_filename = f"{name_without_ext}_preproc-epo.fif"
        save_path = os.path.join(app.output_folder, new_filename)
        epochs_ica.save(save_path, overwrite=True)
        print(f" \n -> ICA applied and saved as: {new_filename}")
        app.ica_window.close()

    async def exclude_and_preview_overlay(widget):
        selected_comp = int(app.component_selection.value)
        if selected_comp not in app.ica_exclude_list:
            app.ica_exclude_list.append(selected_comp)
            app.ica_exclude_list.sort()
        app.exclude_label.text = f"Excluding Components: {app.ica_exclude_list}"

        fig = app.ica_instance.plot_overlay(
            app.epochs_instance.average(), exclude=app.ica_exclude_list, show=False
        )
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        new_image = Image(data=buf.getvalue())
        app.overlay_view.image = new_image

    async def show_component_properties(widget):
        selected_comp = int(widget.value)
        fig_props = app.ica_instance.plot_properties(
            app.epochs_instance, picks=selected_comp, show=False
        )[0]
        buf_props = io.BytesIO()
        fig_props.savefig(buf_props, format="png")
        plt.close(fig_props)
        properties_image = Image(data=buf_props.getvalue())
        app.properties_view.image = properties_image
        if selected_comp in app.suggested_indices:
            summary_data = app.summary_figures[selected_comp]
            summary_image = Image(data=summary_data)
            app.summary_view.image = summary_image
        else:
            app.summary_view.image = None

    file_type_selection = toga.Selection(items=[".fif", ".vhdr"], value=".vhdr")

    sfreq_selection = toga.Selection(
        items=[
            100,
            250,
            500,
            725,
            1000,
            1250,
            1500,
            2000,
            2500,
            3000,
            4000,
            5000,
            6000,
            7000,
            8000,
            9000,
            10000,
        ],
        value=5000,
    )
    head_size_selection = toga.Selection(
        items=[0.057, 0.06, 0.07, 0.08, 0.09], value=0.07
    )
    montage_selection = toga.Selection(
        items=["easycap-M1", "standard-1020"], value="easycap-M1"
    )
    tms_thresh_selection = toga.Selection(
        items=[1000, 2000, 3000, 4000, 5000], value=5000
    )
    tmin_cut_selection = toga.Selection(
        items=[
            -0.01,
            -0.009,
            -0.008,
            -0.007,
            -0.006,
            -0.005,
            -0.004,
            -0.003,
            -0.002,
            -0.001,
        ],
        value=-0.002,
    )
    tmax_cut_selection = toga.Selection(
        items=[
            0.03,
            0.025,
            0.02,
            0.015,
            0.01,
            0.005,
            0.004,
            0.003,
            0.002,
            0.001,
            0.0005,
            0.0001,
            0.00005,
            0.00001,
        ],
        value=0.005,
    )
    artefactr_selection = toga.Selection(
        items=["arart", "cubic-spline"], value="cubic-spline"
    )
    bad_ch_th_selection = toga.Selection(items=[1, 2, 3, 4], value=2)
    lfreq_selection = toga.Selection(
        items=[
            0.1,
            0.2,
            0.3,
            0.4,
            0.5,
            0.6,
            0.7,
            0.8,
            0.9,
            1.0,
            1.1,
            1.2,
            1.3,
            1.4,
            1.5,
            1.6,
            1.7,
            1.8,
            1.9,
            2.0,
        ],
        value=1.0,
    )
    hfreq_selection = toga.Selection(
        items=[30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100], value=40
    )
    filt_selection = toga.Selection(
        items=["bandpass-notch", "notch", "no-filter"],
        value="bandpass-notch",
    )

    drop_bad_epochs_selection = toga.Switch(
        "Drop bad epochs",
        value=app.drop_bad_epochs,
    )

    drop_bad_channels_selection = toga.Switch(
        "Drop bad channels",
        value=app.drop_bad_channels,
    )
    n_components_selection = toga.Selection(
        items=[
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            19,
            20,
            21,
            22,
            23,
            24,
            25,
            26,
            27,
            28,
            29,
            30,
            31,
            32,
            33,
            34,
            35,
            36,
            37,
            38,
            39,
            40,
            41,
            42,
            43,
            44,
            45,
            46,
            47,
            48,
            49,
            50,
        ],
        value=30,
    )

    bad_epo_th_selection = toga.Selection(items=[1, 2, 3, 4], value=1)

    ica_selection = toga.Switch(
        "ICA",
        value=app.ica,
    )

    tesa_comp_select_on = toga.Switch(
        "Use tesa_comp_select with thresholds",
        value=app.tesa_comp_select_on,
    )

    tms_muscle_on = toga.Switch(
        "Use tms muscle threshold",
        value=app.tms_muscle_on,
    )

    tms_muscle_threshold_selection = toga.Selection(
        items=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], value=8
    )

    tms_muscle_win_start_selection = toga.Selection(items=[5, 10, 11, 15, 20], value=11)
    tms_muscle_win_end_selection = toga.Selection(items=[25, 30, 35, 40, 50], value=30)

    blink_on = toga.Switch(
        "Use blink threshold",
        value=app.blink_on,
    )

    blink_threshold_selection = toga.Selection(
        items=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], value=2.5
    )
    blink_left_channel_selection = toga.Selection(
        items=["Fp1", "F7", "AF3", "AF7"], value="Fp1"
    )
    blink_right_channel_selection = toga.Selection(
        items=["Fp2", "F8", "AF4", "AF8"], value="Fp2"
    )

    move_on = toga.Switch(
        "Use movement threshold",
        value=app.move_on,
    )

    move_threshold_selection = toga.Selection(
        items=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], value=2.0
    )
    move_left_channel_selection = toga.Selection(items=["F7", "AF3"], value="F7")
    move_right_channel_selection = toga.Selection(items=["F8", "AF4"], value="F8")

    muscle_on = toga.Switch(
        "Use muscle (freq slope) threshold",
        value=app.muscle_on,
    )

    muscle_threshold_selection = toga.Selection(
        items=[-0.2, -0.25, -0.31, -0.35, -0.4], value=-0.31
    )
    muscle_freq_start_selection = toga.Selection(items=[1, 5, 7, 10, 15, 20], value=7)
    muscle_freq_end_selection = toga.Selection(
        items=[45, 50, 60, 70, 80, 100], value=70
    )

    muscle_freq_ex_start_selection = toga.Selection(
        items=[45, 48, 50, 55, 58, 60], value=48
    )
    muscle_freq_ex_end_selection = toga.Selection(
        items=[50, 52, 55, 60, 62, 65], value=52
    )

    elec_noise_on = toga.Switch(
        "Use electrode noise threshold",
        value=app.elec_noise_on,
    )

    elec_noise_threshold_selection = toga.Selection(items=[1, 2, 3, 4, 5], value=4.0)

    def button_handler(widget):
        app.file_type = file_type_selection.value
        app.sfreq = sfreq_selection.value
        app.head_size = head_size_selection.value
        app.montage = montage_selection.value
        app.tms_thresh = tms_thresh_selection.value
        app.tmin_cut = tmin_cut_selection.value
        app.tmax_cut = tmax_cut_selection.value
        app.artefactr = artefactr_selection.value
        app.bad_ch_th = bad_ch_th_selection.value
        app.lfreq = lfreq_selection.value
        app.hfreq = hfreq_selection.value
        app.filt = filt_selection.value
        app.drop_bad_epochs = drop_bad_epochs_selection.value
        app.drop_bad_channels = drop_bad_channels_selection.value
        app.bad_epo_th = bad_epo_th_selection.value
        app.ica = ica_selection.value
        app.n_components = n_components_selection.value
        app.tesa_comp_select_on = tesa_comp_select_on.value
        app.tms_muscle_on = tms_muscle_on.value
        app.blink_on = blink_on.value
        app.move_on = move_on.value
        app.muscle_on = muscle_on.value
        app.elec_noise_on = elec_noise_on.value
        app.tms_muscle_thresh = tms_muscle_threshold_selection.value
        app.tms_muscle_win = [
            tms_muscle_win_start_selection.value,
            tms_muscle_win_end_selection.value,
        ]
        app.blink_thresh = blink_threshold_selection.value
        app.blink_elecs = [
            blink_left_channel_selection.value,
            blink_right_channel_selection.value,
        ]
        app.move_thresh = move_threshold_selection.value
        app.move_elecs = [
            move_left_channel_selection.value,
            move_right_channel_selection.value,
        ]
        app.muscle_thresh = muscle_threshold_selection.value
        app.muscle_freq_in = [
            muscle_freq_start_selection.value,
            muscle_freq_end_selection.value,
        ]
        app.muscle_freq_ex = [
            muscle_freq_ex_start_selection.value,
            muscle_freq_ex_end_selection.value,
        ]
        app.elec_noise_thresh = elec_noise_threshold_selection.value

        epochs, events, event_dict, bad_channels = preproc(
            app.single_eeg_file,
            ftype=str(app.file_type),
            sfreq=int(app.sfreq),
            head_size=float(app.head_size),
            montage=str(app.montage),
            tms_thresh=float(app.tms_thresh),
            fix_stim=False,
            tmin_cut=float(app.tmin_cut),
            tmax_cut=float(app.tmax_cut),
            artefactr=str(app.artefactr),
            bad_ch_th=float(app.bad_ch_th),
            lfreq=float(app.lfreq),
            hfreq=float(app.hfreq),
            filt=str(app.filt),
            drop_bad_epochs=app.drop_bad_epochs,
            drop_bad_channels=app.drop_bad_channels,
            bad_epo_th=int(app.bad_epo_th),
        )

        if app.ica:
            ica = ICA(n_components=app.n_components, random_state=42)
            ica.fit(epochs)
            app.ica_instance = ica
            app.epochs_instance = epochs
            app.ica_exclude_list.clear()

            if app.tesa_comp_select_on:
                tesa_kwargs = {
                    "tmsMuscle": app.tms_muscle_on,
                    "tmsMuscleThresh": app.tms_muscle_thresh,
                    "tmsMuscleWin": app.tms_muscle_win,
                    "blink": app.blink_on,
                    "blinkThresh": app.blink_thresh,
                    "blinkElecs": app.blink_elecs,
                    "move": app.move_on,
                    "moveThresh": app.move_thresh,
                    "moveElecs": app.move_elecs,
                    "muscle": app.muscle_on,
                    "muscleThresh": app.muscle_thresh,
                    "muscleFreqIn": app.muscle_freq_in,
                    "muscleFreqEx": app.muscle_freq_ex,
                    "elecNoise": app.elec_noise_on,
                    "elecNoiseThresh": app.elec_noise_thresh,
                }

                suggested_indices, figures = tesa_comp_select(
                    ica, epochs, **tesa_kwargs
                )
                app.suggested_indices = suggested_indices
                app.summary_figures.clear()
                for i, comp_idx in enumerate(suggested_indices):
                    fig = figures[i]
                    buf = io.BytesIO()
                    fig.savefig(buf, format="png")
                    plt.close(fig)
                    # Store the image data in the dictionary, keyed by the component index
                    app.summary_figures[comp_idx] = buf.getvalue()

            ica_box = toga.Box(style=Pack(direction="column", padding=10))

            n_components = ica.n_components_
            component_items = [str(i) for i in range(n_components)]

            fig = app.ica_instance.plot_overlay(
                app.epochs_instance.average(), exclude=[], show=False
            )
            buf = io.BytesIO()
            fig.savefig(buf, format="png")
            plt.close(fig)
            initial_image = Image(src=buf.getvalue())

            fig_props = app.ica_instance.plot_properties(
                app.epochs_instance, picks=0, show=False
            )[0]
            buf_props = io.BytesIO()
            fig_props.savefig(buf_props, format="png")
            plt.close(fig_props)
            initial_properties_image = Image(src=buf_props.getvalue())

            app.component_selection = toga.Selection(
                items=component_items, on_change=show_component_properties
            )
            app.exclude_label = toga.Label("Excluding Components: []")
            app.overlay_view = ImageView(initial_image, style=Pack(flex=1))
            app.properties_view = ImageView(
                initial_properties_image, style=Pack(flex=1, padding_right=5)
            )
            app.summary_view = ImageView(style=Pack(flex=1, padding_left=5))
            properties_box = toga.Box(style=Pack(direction="row", flex=1))
            properties_box.add(app.properties_view)
            properties_box.add(app.summary_view)
            exclude_button = toga.Button(
                "Exclude Component",
                on_press=exclude_and_preview_overlay,
                style=Pack(padding=5),
            )
            apply_button = toga.Button(
                "Apply ICA and save", on_press=apply_ica_and_save, style=Pack(padding=5)
            )

            ica_box.add(toga.Label("Select component to exclude:"))
            ica_box.add(app.component_selection)
            ica_box.add(exclude_button)
            ica_box.add(app.exclude_label)
            ica_box.add(properties_box)
            ica_box.add(app.overlay_view)
            ica_box.add(apply_button)

            ica_window = toga.Window(title="ICA component selection", size=(800, 600))
            ica_window.content = ica_box
            ica_window.show()
            app.ica_window = ica_window

        else:
            base_name = os.path.basename(app.single_eeg_file)
            name_without_ext = os.path.splitext(base_name)[0]
            new_filename = f"{name_without_ext}_preproc-epo.fif"
            save_path = os.path.join(app.output_folder, new_filename)
            epochs.save(save_path, overwrite=True)
            print(f" \n -> Saved as: {new_filename}")
        return

    input_file_button = toga.Button(
        "Select single EEG file", on_press=show_input_file_dialog
    )
    input_file_button.style.margin = 50
    input_file_button.style.flex = 1

    input_folder_button = toga.Button(
        "Select input folder", on_press=show_input_folder_dialog
    )
    input_folder_button.style.margin = 50
    input_folder_button.style.flex = 1

    output_folder_button = toga.Button(
        "Select output folder", on_press=show_output_folder_dialog
    )
    output_folder_button.style.margin = 50
    output_folder_button.style.flex = 1

    run_button = toga.Button("Run preprocessing", on_press=button_handler)
    run_button.style.margin = 20
    run_button.style.flex = 1

    box.add(toga.Label("Select single EEG file"))
    box.add(input_file_button)
    box.add(toga.Label("Select folder for batch processing:"))
    box.add(input_folder_button)
    box.add(toga.Label("Select file type:"))
    box.add(file_type_selection)
    box.add(toga.Label("Sampling rate"))
    box.add(sfreq_selection)  # 1
    box.add(toga.Label("Montage"))
    box.add(montage_selection)  # 2
    box.add(toga.Label("TMS detection threshold if no triggers are present"))
    box.add(tms_thresh_selection)  # 3
    box.add(toga.Label("Artefact interpolation method"))
    box.add(artefactr_selection)  # 4
    box.add(toga.Label("Tmin cut TMS"))
    box.add(tmin_cut_selection)  # 5
    box.add(toga.Label("Tmax cut TMS"))
    box.add(tmax_cut_selection)  # 6
    box.add(toga.Label("Low frequency of fir filter"))
    box.add(lfreq_selection)  # 7
    box.add(toga.Label("High frequency of fir filter"))
    box.add(hfreq_selection)  # 8
    box.add(toga.Label("Filter options"))
    box.add(filt_selection)  # 9
    box.add(drop_bad_epochs_selection)  # 10
    box.add(toga.Label("Bad channel threshold (mne_faster)"))
    box.add(bad_ch_th_selection)  # 11
    box.add(toga.Label("Bad epoch threshold (mne_faster)"))
    box.add(bad_epo_th_selection)  # 12
    box.add(drop_bad_channels_selection)  # 13

    box.add(toga.Label("Use ICA"))
    box.add(ica_selection)
    box.add(toga.Label("Number of ICA components"))
    box.add(n_components_selection)

    box.add(toga.Label("TESA threshold based component selection"))
    box.add(tesa_comp_select_on)
    box.add(tms_muscle_on)
    box.add(tms_muscle_threshold_selection)
    box.add(
        toga.Box(
            children=[tms_muscle_win_start_selection, tms_muscle_win_end_selection]
        )
    )
    box.add(blink_on)
    box.add(blink_threshold_selection)
    box.add(
        toga.Box(children=[blink_left_channel_selection, blink_right_channel_selection])
    )
    box.add(move_on)
    box.add(move_threshold_selection)
    box.add(
        toga.Box(children=[move_left_channel_selection, move_right_channel_selection])
    )
    box.add(muscle_on)
    box.add(muscle_threshold_selection)
    box.add(toga.Label("Muscle Freq Inclusion Range (Hz):"))
    box.add(toga.Box(children=[muscle_freq_start_selection, muscle_freq_end_selection]))
    box.add(toga.Label("Muscle Freq Exclusion Range (Hz):"))
    box.add(
        toga.Box(
            children=[muscle_freq_ex_start_selection, muscle_freq_ex_end_selection]
        )
    )
    box.add(elec_noise_on)
    box.add(elec_noise_threshold_selection)

    box.add(toga.Label("Run preprocessing"))
    box.add(run_button)
    box.add(toga.Label("Output folder"))
    box.add(output_folder_button)

    main_container = ScrollContainer(content=box, horizontal=False)
    return main_container


def main():
    return toga.App("TESAPy", "EEG", startup=build)


if __name__ == "__main__":
    main().main_loop()
