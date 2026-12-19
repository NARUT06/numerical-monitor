def trapz(x, y, x_unit="h", y_unit="kW"):
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    if len(x) < 2:
        raise ValueError("need at least 2 points")

    total = 0
    for i in range(len(x) - 1):
        h = x[i + 1] - x[i]
        total += h * (y[i] + y[i + 1]) / 2

    return total, y_unit + "*" + x_unit


def simpson(x, y, x_unit="h", y_unit="kW"):
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")

    n = len(x) - 1  # number of intervals
    if n < 2:
        raise ValueError("need at least 2 intervals")
    if n % 2 != 0:
        raise ValueError("Simpson needs an even number of intervals, got " + str(n))

    h = (x[-1] - x[0]) / n

    total = y[0] + y[n]
    for i in range(1, n):
        if i % 2 == 1:
            total += 4 * y[i]
        else:
            total += 2 * y[i]
    total = total * h / 3

    return total, y_unit + "*" + x_unit


if __name__ == "__main__":
    t = [0, 1, 2, 3, 4]
    p = [10, 12, 15, 11, 9]
    print(trapz(t, p))
    print(simpson(t, p))
