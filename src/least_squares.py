import numpy as np


def fit_line(x, y):
    """
    Fits a least-squares line y = a*x + b.

    Returns:
        a (float): Slope
        b (float): Intercept
        predicted (np.ndarray): Predicted y values
        residuals (np.ndarray): Residuals (y - predicted)
        SSE (float): Sum of squared errors
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) != len(y):
        raise ValueError("x and y must have the same length")

    if len(x) < 2:
        raise ValueError("At least two points are required")

    if len(np.unique(x)) < 2:
        raise ValueError("x values must not be identical")

    a, b = np.polyfit(x, y, 1)
    predicted = a * x + b
    residuals = y - predicted
    SSE = float(np.sum(residuals**2))

    return float(a), float(b), predicted, residuals, SSE


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    x_sample = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    y_sample = [52, 55, 61, 63, 68, 70, 76, 79, 83, 88]

    a, b, predicted, residuals, SSE = fit_line(x_sample, y_sample)

    print(f"Slope (a): {a:.4f}")
    print(f"Intercept (b): {b:.4f}")
    print("Predicted values:", predicted)
    print("Residuals:", residuals)
    print(f"SSE: {SSE:.4f}")
    print(
        f"\nInterpretation: For every 1 unit increase in X, Y increases by {a:.4f}"
        " units on average."
    )

    plt.scatter(x_sample, y_sample, label="Actual Data")
    plt.plot(x_sample, predicted, color="red", label="Best Fit Line")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("Least Squares Linear Regression")
    plt.legend()
    plt.grid(True)
    plt.show()
