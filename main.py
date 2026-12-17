from pathlib import Path
from src.data_loader import load_dataset
from src.perceptron import train, predict, evaluate

from src.visualization import (
    plot_decision_boundary,
    plot_training_history
)


def main():
    print("=" * 55)
    print("              PERCEPTRON FROM SCRATCH")
    print("=" * 55)

    data_dir = Path(__file__).resolve().parent / "data"

    dataset = load_dataset(data_dir / "train.csv")
    test_dataset = load_dataset(data_dir / "test.csv")

    learning_rate = 0.01
    epochs = 20

    # Model training
    print("\nStarting training...")

    w1, w2, bias, error_history = train(
        dataset,
        learning_rate=learning_rate,
        epochs=epochs
    )

    for epoch, errors in enumerate(error_history, start=1):
        print(f"Epoch: {epoch:02d}/{epochs} | Errors: {errors}")

    if error_history[-1] == 0:
        print(f"\nModel converged at epoch {len(error_history)}")
    else:
        print("\nMaximum epochs reached without convergence.")

    # Learned parameters
    print("\n===== LEARNED PARAMETERS =====")
    print(f"Weight 1: {w1:.2f}")
    print(f"Weight 2: {w2:.2f}")
    print(f"Bias: {bias:.2f}")

    # Model evaluation
    training_accuracy = evaluate(dataset, w1, w2, bias)
    test_accuracy = evaluate(test_dataset, w1, w2, bias)

    print("\n===== MODEL EVALUATION =====")
    print(f"Training accuracy: {training_accuracy:.2%}")
    print(f"Test accuracy: {test_accuracy:.2%}")

    # Visualizations
    plot_decision_boundary(dataset, w1, w2, bias)
    plot_training_history(error_history)

    # Interactive inference
    print("\n===== ANIMAL CLASSIFIER =====")

    while True:
        try:
            new_weight = float(input("\nEnter weight (kg): "))
            new_height = float(input("Enter height (cm): "))

            if not (
                0 < new_weight < float("inf")
                and 0 < new_height < float("inf")
            ):
                print("Please enter positive, finite values.")
                continue

            prediction = predict(
                new_weight, new_height, w1, w2, bias
            )

            animal = "Dog" if prediction == 1 else "Cat"

            print(f"Prediction: {animal}")

            option = input("\nClassify another animal? (y/n): ")

            if option.strip().lower() != "y":
                break

        except ValueError:
            print("Invalid input. Please enter numeric values.")

    print("\nProgram finished successfully.")


if __name__ == "__main__":
    main()
