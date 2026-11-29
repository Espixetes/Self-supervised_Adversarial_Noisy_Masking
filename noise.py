from pathlib import Path
import numpy as np

def get_noisy_labels_filename(tau, seed):
    noise_percentage = round(tau * 100)

    return (
        f"noisy_labels_cifar10_sym"
        f"{noise_percentage}_seed{seed}.npz"
    )

def generate_symmetric_noise(clean_labels, tau, seed, num_classes):
    if not 0 <= tau <= 1:
        raise ValueError("tau must be between 0 and 1")

    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")

    rng = np.random.default_rng(seed)

    clean_labels = np.asarray(
        clean_labels,
        dtype=np.int64
    )

    if np.any(clean_labels < 0) or np.any(clean_labels >= num_classes):
        raise ValueError("Labels are outside the valid class range")

    noisy_labels = clean_labels.copy()

    n = len(clean_labels)
    num_noisy = round(tau * n)

   
    indices = rng.permutation(n)[:num_noisy]

    shifts = rng.integers(
        1,
        num_classes,
        size=num_noisy
    )

    noisy_labels[indices] = (
        clean_labels[indices] + shifts
    ) % num_classes

    is_noisy = np.zeros(n, dtype=bool)
    is_noisy[indices] = True

    return noisy_labels, is_noisy




def save_noisy_labels(clean_labels, noisy_labels,is_noisy, tau, seed, num_classes, save_dir ,noise_type="symmetric" ):
    save_dir.mkdir(parents=True, exist_ok=True)

    filename = get_noisy_labels_filename(tau, seed)

    path = save_dir / filename

    np.savez_compressed(
        path,
        clean_labels=np.asarray(clean_labels, dtype=np.int64),
        noisy_labels=noisy_labels,
        is_noisy=is_noisy,
        tau=np.float64(tau),
        seed=np.int64(seed),
        num_classes=np.int64(num_classes),
        noise_type=np.str_(noise_type),
        dataset_size=np.int64(len(clean_labels))
    )

    return path



def generate_and_save_noisy_labels(clean_labels, tau, seed, num_classes, save_dir):
    noisy_labels, is_noisy = generate_symmetric_noise(
        clean_labels=clean_labels,
        tau=tau,
        seed=seed,
        num_classes=num_classes
    )

    assert len(noisy_labels) == len(clean_labels)
    assert is_noisy.sum() == round(tau * len(clean_labels))
    assert np.array_equal(
        is_noisy,
        clean_labels != noisy_labels
    )

    path = save_noisy_labels(clean_labels=clean_labels, noisy_labels=noisy_labels, 
                      is_noisy=is_noisy, tau=tau, seed=seed,num_classes=num_classes, save_dir = Path(save_dir))

    return path


def load_noisy_labels(path):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Noisy labels file not found: {path}")

    with np.load(path, allow_pickle=False) as data:
        clean_labels = data["clean_labels"].copy()
        noisy_labels = data["noisy_labels"].copy()
        is_noisy = data["is_noisy"].copy()

        metadata = {
            "tau": float(data["tau"]),
            "seed": int(data["seed"]),
            "num_classes": int(data["num_classes"]),
            "noise_type": str(data["noise_type"]),
            "dataset_size": int(data["dataset_size"])
        }

    if not (
        clean_labels.ndim == 1
        and noisy_labels.ndim == 1
        and is_noisy.ndim == 1
    ):
        raise ValueError("Labels and mask must be 1D arrays")

    if not (
        len(clean_labels) == len(noisy_labels) == len(is_noisy)
    ):
        raise ValueError("Labels and mask have different lengths")

    if metadata["dataset_size"] != len(clean_labels):
        raise ValueError("Dataset size mismatch")

    if not 0 <= metadata["tau"] <= 1:
        raise ValueError("Invalid noise rate in metadata")

    if metadata["num_classes"] < 2:
        raise ValueError("Invalid number of classes")

    num_classes = metadata["num_classes"]

    if np.any(clean_labels < 0) or np.any(clean_labels >= num_classes):
        raise ValueError("Invalid clean labels")

    if np.any(noisy_labels < 0) or np.any(noisy_labels >= num_classes):
        raise ValueError("Invalid noisy labels")

    expected_mask = clean_labels != noisy_labels

    if not np.array_equal(is_noisy, expected_mask):
        raise ValueError("Noise mask does not match labels")

    expected_noisy_count = round(metadata["tau"] * len(clean_labels))

    if int(is_noisy.sum()) != expected_noisy_count:
        raise ValueError("Noise rate does not match metadata")

    return {
        "clean_labels": clean_labels,
        "noisy_labels": noisy_labels,
        "is_noisy": is_noisy,
        "metadata": metadata
    }