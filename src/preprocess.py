import pandas as pd
import numpy as np
from pathlib import Path

# Set random seed for replication
RANDOM_SEED = 42

# Define the input and output file paths
input_path = Path("data/raw/criteo_attribution_dataset.tsv.gz")
output_path = Path("data/processed/criteo_user_sample.csv")

CHUNK_SIZE = 100_000

# Set the number of users to sample
N_USERS = 100_000

def collect_unique_users(input_path: Path, chunk_size: int) -> np.ndarray:
    """First pass: collect all unique user IDs."""
    unique_users = set()

    for i, chunk in enumerate(
        pd.read_csv(
            input_path,
            sep="\t",
            compression="gzip",
            chunksize=chunk_size
        )
    ):
        unique_users.update(chunk["uid"].unique())

        if (i + 1) % 10 == 0:
            print(f"First pass: processed {(i + 1) * chunk_size:,} rows... "
                  f"unique users so far: {len(unique_users):,}")

    unique_users = np.array(list(unique_users))
    print(f"Total unique users found: {len(unique_users):,}")
    return unique_users


def sample_users(unique_users: np.ndarray, n_users: int, seed: int) -> set:
    """Sample a fixed number of user IDs."""
    rng = np.random.default_rng(seed)

    if n_users > len(unique_users):
        raise ValueError(
            f"Requested {n_users:,} users, but only found {len(unique_users):,} unique users."
        )

    sampled = rng.choice(unique_users, size=n_users, replace=False)
    sampled_set = set(sampled.tolist())

    print(f"Sampled {len(sampled_set):,} users.")
    return sampled_set


def filter_rows_for_sampled_users(
    input_path: Path,
    output_path: Path,
    sampled_users: set,
    chunk_size: int
) -> None:
    """Second pass: keep all rows for sampled users."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    first_chunk = True
    total_rows_kept = 0

    for i, chunk in enumerate(
        pd.read_csv(
            input_path,
            sep="\t",
            compression="gzip",
            chunksize=chunk_size
        )
    ):
        filtered = chunk[chunk["uid"].isin(sampled_users)]

        if not filtered.empty:
            filtered.to_csv(
                output_path,
                mode="w" if first_chunk else "a",
                header=first_chunk,
                index=False
            )
            first_chunk = False
            total_rows_kept += len(filtered)

        if (i + 1) % 10 == 0:
            print(f"Second pass: processed {(i + 1) * chunk_size:,} rows... "
                  f"kept {total_rows_kept:,} rows so far")

    print(f"Done. Saved {total_rows_kept:,} rows to {output_path}")


def main() -> None:
    if not input_path.exists():
        raise FileNotFoundError(f"Raw file not found: {input_path}")

    print("Starting first pass to collect unique users...")
    unique_users = collect_unique_users(input_path, CHUNK_SIZE)

    print("Sampling users...")
    sampled_users = sample_users(unique_users, N_USERS, RANDOM_SEED)

    print("Starting second pass to filter sampled users...")
    filter_rows_for_sampled_users(
        input_path,
        output_path,
        sampled_users,
        CHUNK_SIZE
    )


if __name__ == "__main__":
    main()