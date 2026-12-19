def bisection(f, a, b, tol=1e-6, max_iter=100):
    # reject an interval where the sign does not change
    if f(a) * f(b) > 0:
        raise ValueError("f(a) and f(b) have the same sign, no sign change in [a, b]")

    count = 0
    while count < max_iter:
        c = (a + b) / 2
        count += 1
        if f(c) == 0 or (b - a) / 2 < tol:
            return c, count
        if f(a) * f(c) < 0:
            b = c
        else:
            a = c

    return (a + b) / 2, count


def newton(f, df, x0, tol=1e-6, max_iter=100):
    x = x0
    count = 0
    while count < max_iter:
        if df(x) == 0:
            raise ValueError("derivative is zero, newton cannot continue")
        x_new = x - f(x) / df(x)
        count += 1
        if abs(x_new - x) < tol:
            return x_new, count
        x = x_new

    return x, count


if __name__ == "__main__":
    # example: load(t) = 2t^2 + 3t, allowed limit = 100
    # the system passes the limit when load(t) - 100 = 0
    def f(t):
        return 2 * t ** 2 + 3 * t - 100

    def df(t):
        return 4 * t + 3

    r1, n1 = bisection(f, 0, 10)
    r2, n2 = newton(f, df, 5)

    print("bisection: t =", round(r1, 6), "iterations =", n1)
    print("newton:    t =", round(r2, 6), "iterations =", n2)

    # interval with no sign change must be rejected
    try:
        bisection(f, 8, 10)
    except ValueError as e:
        print("rejected:", e)
