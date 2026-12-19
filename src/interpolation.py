def interpolate(x_values, y_values, target_x):
    """
    Estimate a missing y value using linear interpolation
    or extrapolation.
    """

    if len(x_values) != len(y_values):
        raise ValueError("x and y must have the same length")

    if len(x_values) < 2:
        raise ValueError("At least two data points are required")

    points = sorted(zip(x_values, y_values))

    x_values = [p[0] for p in points]
    y_values = [p[1] for p in points]

    if len(set(x_values)) != len(x_values):
        raise ValueError("Repeated x-values are not allowed")

    if target_x < x_values[0]:
        i = 0
        method = "extrapolation"

    elif target_x > x_values[-1]:
        i = len(x_values) - 2
        method = "extrapolation"

    else:
        method = "interpolation"

        if target_x in x_values:
            index = x_values.index(target_x)
            return y_values[index], method

        for j in range(len(x_values) - 1):
            if x_values[j] < target_x < x_values[j + 1]:
                i = j
                break

    x1, x2 = x_values[i], x_values[i + 1]
    y1, y2 = y_values[i], y_values[i + 1]

    result = y1 + ((target_x - x1) / (x2 - x1)) * (y2 - y1)

    return result, method
