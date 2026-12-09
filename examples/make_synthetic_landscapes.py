"""Write three deterministic toy landscapes for the qADV benchmark."""
import argparse
from pathlib import Path
import h5py
import numpy as np

def generate(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    for image_index, marked_count in enumerate((1, 8, 32), start=1):
        energy = rng.uniform(0.2, 1.0, size=128)
        marked = rng.choice(128, size=marked_count, replace=False)
        energy[marked] *= -1
        with h5py.File(output / f"img{image_index:04d}.h5", "w") as handle:
            handle.create_dataset("Ez", data=energy)
            attrs = handle.create_group("metadata").attrs
            attrs["dataset"] = "synthetic"
            attrs["image_index"] = image_index
            attrs["n_qubits"] = 7
            attrs["n_position_bits"] = 6
            attrs["x_bits"] = 3
            attrs["y_bits"] = 3
            attrs["color_bits_per_channel"] = [1]
            attrs["n_pixels"] = 1
            attrs["marked_count"] = marked_count
            attrs["description"] = "Synthetic smoke-test data; not classifier outputs."
    print(f"Wrote 3 synthetic landscapes to {output}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="examples/generated/landscapes")
    generate(parser.parse_args().output_dir)
