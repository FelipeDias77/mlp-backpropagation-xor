import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def derivada_sigmoid(saida):
    return saida * (1 - saida)

class MLP:
    def __init__(self, ocultos=4, lr=0.2, seed=0):
        self.lr = lr
        np.random.seed(seed)
        # Pesos inicializados entre -1 e 1
        self.W1 = np.random.uniform(-1, 1, (2, ocultos))
        self.b1 = np.random.uniform(-1, 1, (1, ocultos))
        self.W2 = np.random.uniform(-1, 1, (ocultos, 1))
        self.b2 = np.random.uniform(-1, 1, (1, 1))

    def treinar(self, X, y, max_epocas=10000, tolerancia=0.001):
        for epoca in range(max_epocas):
            # Forward
            z1 = np.dot(X, self.W1) + self.b1
            a1 = sigmoid(z1)
            z2 = np.dot(a1, self.W2) + self.b2
            saida = sigmoid(z2)
            
            erro = y - saida
            mse = np.mean(erro**2)
            if mse <= tolerancia:
                return epoca + 1, mse
                
            # Backward
            d_saida = erro * derivada_sigmoid(saida)
            erro_oculto = d_saida.dot(self.W2.T)
            d_oculto = erro_oculto * derivada_sigmoid(a1)
            
            # Atualização
            self.W2 += a1.T.dot(d_saida) * self.lr
            self.b2 += np.sum(d_saida, axis=0, keepdims=True) * self.lr
            self.W1 += X.T.dot(d_oculto) * self.lr
            self.b1 += np.sum(d_oculto, axis=0, keepdims=True) * self.lr
            
        return max_epocas, mse

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

print("--- Experimento A: Neurônios (LR=0.2) ---")
for n in [2, 3, 4, 5]:
    mlp = MLP(ocultos=n, lr=0.2, seed=42)
    epocas, erro = mlp.treinar(X, y)
    print(f"Neurônios: {n} | Épocas: {epocas} | Erro: {erro:.6f}")

print("\n--- Experimento B: Taxa de Aprendizagem (4 Neurônios) ---")
for lr in [0.1, 0.2, 0.3, 0.4, 0.5]:
    mlp = MLP(ocultos=4, lr=lr, seed=42)
    epocas, erro = mlp.treinar(X, y)
    print(f"LR: {lr} | Épocas: {epocas} | Erro: {erro:.6f}")

print("\n--- Experimento C: Sementes Aleatórias (4 Neurônios, LR=0.2) ---")
for seed in range(5):
    mlp = MLP(ocultos=4, lr=0.2, seed=seed)
    epocas, erro = mlp.treinar(X, y)
    print(f"Seed: {seed} | Épocas: {epocas} | Erro: {erro:.6f}")