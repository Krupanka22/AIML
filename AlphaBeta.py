def minimax(node, depth, alpha, beta, maximizingPlayer):

    
    if depth == 0:
        return values[node]

    if maximizingPlayer:
        maxEva = float('-inf')

        for i in range(2):
            eva = minimax(node * 2 + i, depth - 1,
                          alpha, beta, False)

            maxEva = max(maxEva, eva)
            alpha = max(alpha, maxEva)

            if beta <= alpha:
                break

        return maxEva

    else:
        minEva = float('inf')

        for i in range(2):
            eva = minimax(node * 2 + i, depth - 1,
                          alpha, beta, True)

            minEva = min(minEva, eva)
            beta = min(beta, minEva)

            if beta <= alpha:
                break

        return minEva


values = list(map(int, input("Enter game tree values: ").split()))
depth = int(input("Enter depth of tree: "))

result = minimax(0, depth, float('-inf'), float('inf'), True)

print("Evaluated Value:", result)