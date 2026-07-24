import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

COLORS = ['#00BCD4', '#FF5252', '#4CAF50', '#FFC107', '#9C27B0', '#FF9800']

def plot_csv_files(directory=None, title=None):
    """
    Plot all CSV files in a directory into a single graph (TensorBoard style).

    Args:
        directory: Path to directory containing CSV files.
                  Defaults to current directory if not provided.
        title: Optional title for the plot. If None, uses directory name.
    """
    if directory is None:
        directory = os.getcwd()

    directory = Path(directory)

    if not directory.exists():
        print(f"Error: Directory {directory} does not exist")
        return

    csv_files = sorted(list(directory.glob("*.csv")))

    if not csv_files:
        print(f"No CSV files found in {directory}")
        return

    print(f"Found {len(csv_files)} CSV file(s)")

    fig, ax = plt.subplots(figsize=(14, 7))

    for i, csv_file in enumerate(csv_files):
        try:
            df = pd.read_csv(csv_file)

            if len(df.columns) >= 3:
                x_col = 'Step'
                y_col = 'Value'
                if x_col in df.columns and y_col in df.columns:
                    x_data = df[x_col]
                    y_data = df[y_col]
                    label = csv_file.stem
                    color = COLORS[i % len(COLORS)]
                    ax.plot(x_data, y_data, label=label, linewidth=2, color=color, alpha=0.8)
                else:
                    x_data = df.iloc[:, 1]
                    y_data = df.iloc[:, 2]
                    label = csv_file.stem
                    color = COLORS[i % len(COLORS)]
                    ax.plot(x_data, y_data, label=label, linewidth=2, color=color, alpha=0.8)
            elif len(df.columns) >= 2:
                x_data = df.iloc[:, 0]
                y_data = df.iloc[:, 1]
                label = csv_file.stem
                color = COLORS[i % len(COLORS)]
                ax.plot(x_data, y_data, label=label, linewidth=2, color=color, alpha=0.8)
            else:
                x_data = range(len(df))
                y_data = df.iloc[:, 0]
                label = csv_file.stem
                color = COLORS[i % len(COLORS)]
                ax.plot(x_data, y_data, label=label, linewidth=2, color=color, alpha=0.8)

            print(f"✓ Plotted: {csv_file.name}")
        except Exception as e:
            print(f"✗ Error reading {csv_file.name}: {e}")

    ax.set_xlabel("Step", fontsize=11)
    ax.set_ylabel("Value", fontsize=11)

    if title is None:
        title = directory.name
    ax.set_title(title, fontsize=12, pad=15)

    ax.grid(True, alpha=0.2, linestyle='-', linewidth=0.5)
    ax.legend(loc='upper right', fontsize=10, framealpha=0.95)

    fig.tight_layout()
    plt.show()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        plot_csv_files(sys.argv[1])
    else:
        plot_csv_files()
