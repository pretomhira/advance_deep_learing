
#!/usr/bin/env bash
set -euo pipefail

PYTHON=/proj/aimi-adl/envs/adl23_2/bin/python

cd "$(dirname "$0")"

RESULTS="outputs/convergence"
mkdir -p "$RESULTS"

# name learning_rate timesteps
EXPERIMENTS=(
    "baseline 0.003 100"
    "lower_lr 0.001 100"
    "lowest_lr 0.0001 100"
    "steps50 0.001 50"
    "steps200 0.001 200"
    "steps200_lr003 0.003 200"
    "steps200_lr0003 0.0003 200"
)

for experiment in "${EXPERIMENTS[@]}"; do
    read -r name lr timesteps <<< "$experiment"

    echo "Starting experiment: $name"

    "$PYTHON" -u ex02_main.py \
        --epochs 5 \
        --timesteps "$timesteps" \
        --lr "$lr" \
        --run_name "repeat_$name" \
        --log_interval 100 \
        2>&1 | tee "$RESULTS/$name.log"

    echo "Finished experiment: $name"
done

# Read saved logs and create comparison plots.
"$PYTHON" - <<'PY'
import re
import csv
from pathlib import Path
import matplotlib.pyplot as plt

folder = Path("outputs/convergence")
train_rows = []
val_rows = []
test_rows = []

for path in sorted(folder.glob("*.log")):
    name = path.stem
    content = path.read_text(errors="replace")

    matches = re.findall(
        r"Train Epoch:\s*(\d+)\s*\[(\d+)/(\d+).*?Loss:\s*([\d.eE+-]+)",
        content
    )

    for epoch, seen, total, loss in matches:
        progress = int(epoch) + int(seen) / int(total)
        train_rows.append([name, progress, float(loss)])

    losses = [
        float(x) for x in re.findall(
            r"Test loss \(MSE\):\s*([\d.eE+-]+)",
            content
        )
    ]

    # First 5 results: validation after each epoch.
    for epoch, loss in enumerate(losses[:-1], start=1):
        val_rows.append([name, epoch, loss])

    # Final result: test set.
    if losses:
        test_rows.append([name, losses[-1]])

def write_csv(filename, header, rows):
    with open(folder / filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

write_csv(
    "training_losses.csv",
    ["experiment", "epoch_progress", "train_loss"],
    train_rows
)

write_csv(
    "validation_losses.csv",
    ["experiment", "epoch", "validation_mse"],
    val_rows
)

write_csv(
    "test_results.csv",
    ["experiment", "test_mse"],
    test_rows
)

for rows, x_index, y_index, title, xlabel, filename in [
    (
        train_rows, 1, 2,
        "Training convergence",
        "Epoch progress",
        "training_convergence.png"
    ),
    (
        val_rows, 1, 2,
        "Validation MSE",
        "Epoch",
        "validation_convergence.png"
    )
]:
    plt.figure(figsize=(11, 6))

    for name in sorted(set(row[0] for row in rows)):
        points = sorted(
            [row for row in rows if row[0] == name],
            key=lambda row: row[x_index]
        )
        plt.plot(
            [row[x_index] for row in points],
            [row[y_index] for row in points],
            label=name
        )

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("MSE loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(folder / filename, dpi=200)
    plt.close()

print("All convergence plots and CSV files saved.")
PY
