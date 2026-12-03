def f(x):
    return -x**2 + 6*x + 4

def hill_climbing(x, step, max_iter):

    current = x

    for i in range(max_iter):

        neighbors = [current - step, current + step]

        best = max(neighbors, key=f)

        if f(best) <= f(current):
            break

        current = best

    return current


x = float(input("Enter starting value: "))

result = hill_climbing(x, 0.1, 1000)

print("Maximum found at x =", round(result, 2))
print("Maximum value =", round(f(result), 2))