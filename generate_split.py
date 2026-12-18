# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

import json
import random


def generate_split(total_subjects=30, train_size=20, val_size=5, test_size=5):
    if train_size + val_size + test_size != total_subjects:
        print(
            f"Error: the sum of subjects ({train_size+val_size+test_size}) does not match the total ({total_subjects})"
        )
        return

    subjects = list(range(1, total_subjects + 1))
    random.shuffle(subjects)

    train_subjects = subjects[:train_size]
    val_subjects = subjects[train_size : train_size + val_size]
    test_subjects = subjects[train_size + val_size :]

    split = {
        "train_subjects": train_subjects,
        "val_subjects": val_subjects,
        "test_subjects": test_subjects,
    }

    with open("data_split.json", "w") as f:
        json.dump(split, f, indent=4)

    print(f"Split generated in data_split.json:")
    print(f"Train: {train_subjects}")
    print(f"Val:   {val_subjects}")
    print(f"Test:  {test_subjects}")


if __name__ == "__main__":
    # Change the seed to obtain a different reproducible split
    random.seed(32345)
    generate_split()
