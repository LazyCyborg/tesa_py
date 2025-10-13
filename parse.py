import os
from glob import glob
from typing import Optional
import pandas as pd
import mne


def parse_path(path: str, format: str) -> list:
    if format == "fif":
        result = [y for x in os.walk(path) for y in glob(os.path.join(x[0], "*.fif"))]
    elif format == "vhdr":
        result = [y for x in os.walk(path) for y in glob(os.path.join(x[0], "*.vhdr"))]

    else:
        raise ValueError(f"Unsupported format: {format}")

    return result


def parse_annotations(
    file_name: str,
    raw: Optional[mne.io.Raw] = None,
    epochs: Optional[mne.Epochs] = None,
):
    annotations_dict: dict[str, tuple[str, float]] = {}

    if raw is not None:
        annotations = raw.annotations
        for desc, onset in zip(annotations.description, annotations.onset):
            if desc not in ["Stimulus/A", "Response/R128"]:
                annotations_dict[file_name] = (
                    desc,
                    onset,
                )
    elif epochs is not None:
        annotations = epochs.annotations
        if annotations is not None:
            for desc, onset in zip(annotations.description, annotations.onset):
                if desc not in ["Stimulus/A", "Response/R128"]:
                    annotations_dict[file_name] = (
                        desc,
                        onset,
                    )
        else:
            raise ValueError("No annotations found")
    else:
        raise ValueError(f"Unsupported format: {file_name}")

    return annotations_dict


def get_annotations(result: list) -> pd.DataFrame:
    data = []
    for file in result:
        annotations_dict = {}
        duration = None
        try:
            if file.endswith(".vhdr"):
                raw = mne.io.read_raw_brainvision(file, preload=False)
                duration = raw.times[-1]
                annotations_dict = parse_annotations(file, raw=raw)
            elif file.endswith(".fif"):
                if file.endswith("-epo.fif"):
                    epochs = mne.read_epochs(file, preload=False)
                    duration = epochs.tmax - epochs.tmin
                    annotations_dict = parse_annotations(file, epochs=epochs)
                else:
                    raw = mne.io.read_raw_fif(file, preload=False)
                    duration = raw.times[-1]
                    annotations_dict = parse_annotations(file, raw=raw)
            else:
                raise ValueError(f"Unsupported file format: {file}")

            annotations = list(annotations_dict.values()) if annotations_dict else []

            data.append(
                {"file": file, "duration": duration, "annotations": annotations}
            )
        except Exception as e:
            print(f"Error processing {file}: {str(e)}")
            continue

    return pd.DataFrame(data)


def rename_files(result: list) -> None:
    for file_path in result:
        if not file_path.endswith(".fif"):
            continue
        try:
            annotations_to_add = []
            is_epochs = file_path.endswith("-epo.fif")
            if is_epochs:
                mne_object = mne.read_epochs(file_path, preload=False, verbose=False)
            else:
                mne_object = mne.io.read_raw_fif(
                    file_path, preload=False, verbose=False
                )

            annotations = mne_object.annotations
            if annotations is not None and len(annotations.description) > 0:
                for desc in annotations.description:
                    if desc not in ["Stimulus/A", "Response/R128"]:
                        clean_desc = (
                            str(desc)
                            .replace("np.str_(", "")
                            .replace(")", "")
                            .replace("'", "")
                            .replace("/", "_")
                        )
                        annotations_to_add.append(clean_desc)

            if not annotations_to_add:
                continue

            print(
                f"Found annotations for {os.path.basename(file_path)}: {list(set(annotations_to_add))}"
            )

            annotation_suffix = "_".join(sorted(list(set(annotations_to_add))))
            dir_name = os.path.dirname(file_path)
            base_name = os.path.basename(file_path)

            if is_epochs:
                name_without_ext = base_name.replace("-epo.fif", "")
                new_filename = (
                    f"{name_without_ext}_{annotation_suffix}-epo.fif".replace(
                        "Comment", ""
                    )
                )
            else:
                name_without_ext = base_name.replace(".fif", "")
                new_filename = f"{name_without_ext}_{annotation_suffix}.fif".replace(
                    "Comment", ""
                )

            new_filepath = os.path.join(dir_name, new_filename)
            if file_path == new_filepath:
                continue

            os.rename(file_path, new_filepath)
            print(f"  -> Renamed to: {new_filename}\n")

        except Exception as e:
            print(f"Error processing {file_path}: {str(e)}\n")
            continue


def save_epo_mat(result: list, save_folder: str):
    from scipy.io import savemat
    import numpy as np

    for file in result:
        if file.endswith("-epo.fif"):
            base_name = os.path.basename(file).replace("-epo.fif", "")
            epochs = mne.read_epochs(file, preload=True, verbose=False)
            data = epochs.get_data()
            channels = epochs.ch_names
            data_dict = {
                base_name: data,
                "channels": np.array(channels, dtype="object"),
            }
            save_path = os.path.join(save_folder, f"{base_name}.mat")
            savemat(save_path, data_dict)
            print(f"Saved {base_name}.mat to {save_folder}")
        else:
            print(f"Unsupported file type: {file}")
            continue


def main():
    if input("Do you want to parse annotations? (y/n): ").lower() == "y":
        file_path = input("Enter the file path: ")
        file_type = input("\nEnter the file type: ")
        result = parse_path(file_path, file_type)
        print(f"Files found: {result}")
        data = get_annotations(result)
        data.to_csv("annotations.csv")
        print(data)
    elif input("Do you want to rename EEG files? (y/n): ").lower() == "y":
        file_path = input("Enter the file path: ")
        file_type = input("\nEnter the file type: ")
        result = parse_path(file_path, file_type)
        print(f"Files found: {result}")
        rename_files(result)
    elif input("Do you want to save EEG data as .mat? (y/n): ").lower() == "y":
        file_path = input("Enter the file path: ")
        output_path = input("Enter the output path: ")
        result = parse_path(file_path, "fif")
        print(f"Files found: {result}")
        save_epo_mat(result, output_path)
    else:
        print("No parsing options selected.")


if __name__ == "__main__":
    main()
