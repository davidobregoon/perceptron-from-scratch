
import matplotlib.pyplot as plt
from pathlib import Path


def plot_decision_boundary(dataset, w1, w2, bias):
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot training samples
    for x1, x2, y in dataset:
        if y == 0:
            ax.scatter(x1, x2, color="royalblue", s=100)
        else:
            ax.scatter(x1, x2, color="darkorange", s=100)

    # Decision boundary
    x_min = 0
    x_max = max(sample[0] for sample in dataset) + 5
    y_max = max(sample[1] for sample in dataset) + 10

    if w2 != 0:
        x_values = [x_min, x_max]

        y_values = [
            -(w1 * x + bias) / w2
            for x in x_values
        ]

        ax.plot(
            x_values,
            y_values,
            color="black",
            linestyle="--",
            label="Decision Boundary"
        )

    elif w1 != 0:
        ax.axvline(
            x=-bias / w1,
            color="black",
            linestyle="--",
            label="Decision Boundary"
        )

    # Legend
    ax.scatter([], [], color="royalblue", label="Cats")
    ax.scatter([], [], color="darkorange", label="Dogs")

    # Chart configuration
    ax.set_title("Perceptron From Scratch - Decision Boundary")
    ax.set_xlabel("Weight (kg)")
    ax.set_ylabel("Height (cm)")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0, y_max)
    ax.legend()
    ax.grid(alpha=0.2)

    # Save visualization
    output_dir = Path(__file__).resolve().parent.parent / "docs"
    output_dir.mkdir(exist_ok=True)

    fig.tight_layout()
    fig.savefig(
        output_dir / "decision_boundary.png",
        dpi=300
    )

    plt.show()
    plt.close(fig)


def plot_training_history(error_history):
    epochs = range(1, len(error_history) + 1)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        epochs,
        error_history,
        color="royalblue",
        marker="o",
        linewidth=2,
        label="Classification Errors"
    )

    ax.set_title("Perceptron From Scratch - Training History")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Number of Errors")
    ax.set_xticks(list(epochs))
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.2)
    ax.legend()

    output_dir = Path(__file__).resolve().parent.parent / "docs"
    output_dir.mkdir(exist_ok=True)

    fig.tight_layout()
    fig.savefig(
        output_dir / "training_history.png",
        dpi=300
    )

    plt.show()
    plt.close(fig)