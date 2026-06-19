from flask import Flask, render_template, request, jsonify
import numpy as np

app = Flask(__name__)

# --- CÓDIGO DA REDE NEURAL (MLP) ---

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def derivada_sigmoid(saida):
    return saida * (1 - saida)

class MLP:
    # 4 entradas
    def __init__(self, entradas=4, ocultos=8, lr=0.3, seed=42):
        self.lr = lr
        np.random.seed(seed)
        # O peso W1 agora liga as N entradas aos neurônios ocultos
        self.W1 = np.random.uniform(-1, 1, (entradas, ocultos))
        self.b1 = np.random.uniform(-1, 1, (1, ocultos))
        self.W2 = np.random.uniform(-1, 1, (ocultos, 1))
        self.b2 = np.random.uniform(-1, 1, (1, 1))

    def treinar(self, X, y, max_epocas=20000, tolerancia=0.001):
        for epoca in range(max_epocas):
            z1 = np.dot(X, self.W1) + self.b1
            a1 = sigmoid(z1)
            z2 = np.dot(a1, self.W2) + self.b2
            saida = sigmoid(z2)
            
            erro = y - saida
            mse = np.mean(erro**2)
            if mse <= tolerancia: 
                print(f"Treinamento concluído na época {epoca} com erro {mse:.5f}")
                break
                
            d_saida = erro * derivada_sigmoid(saida)
            erro_oculto = d_saida.dot(self.W2.T)
            d_oculto = erro_oculto * derivada_sigmoid(a1)
            
            self.W2 += a1.T.dot(d_saida) * self.lr
            self.b2 += np.sum(d_saida, axis=0, keepdims=True) * self.lr
            self.W1 += X.T.dot(d_oculto) * self.lr
            self.b1 += np.sum(d_oculto, axis=0, keepdims=True) * self.lr

    def prever(self, X):
        z1 = np.dot(X, self.W1) + self.b1
        a1 = sigmoid(z1)
        z2 = np.dot(a1, self.W2) + self.b2
        return sigmoid(z2)

# --- CONFIGURAÇÃO E TREINAMENTO DA LÓGICA DE 4 BITS ---

print("Treinando a Rede Neural para o Backend...")

# Instancia a rede com 4 entradas. 
# Aumentei para 8 neurônios ocultos porque o problema de 16 padrões é mais complexo.
ia_paridade = MLP(entradas=4, ocultos=8, lr=0.3)

# As 16 combinações possíveis para 4 variáveis booleanas
X_treino = np.array([
    [0,0,0,0], [0,0,0,1], [0,0,1,0], [0,0,1,1],
    [0,1,0,0], [0,1,0,1], [0,1,1,0], [0,1,1,1],
    [1,0,0,0], [1,0,0,1], [1,0,1,0], [1,0,1,1],
    [1,1,0,0], [1,1,0,1], [1,1,1,0], [1,1,1,1]
])

# Lógica de Paridade (XOR 4-bits):
y_treino = np.array([[sum(x) % 2] for x in X_treino])

ia_paridade.treinar(X_treino, y_treino)
print("IA Pronta e Aguardando Conexões!")


# --- ROTAS DO FLASK (API) ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/prever', methods=['POST'])
def fazer_previsao():
    dados = request.get_json()
    
    # Recebimento das 4 entradas do front-end
    valorA = int(dados['entradaA'])
    valorB = int(dados['entradaB'])
    valorC = int(dados['entradaC'])
    valorD = int(dados['entradaD'])
    
    # Formata a matriz no NumPy (1 linha, 4 colunas)
    entrada_ia = np.array([[valorA, valorB, valorC, valorD]])
    saida_bruta = ia_paridade.prever(entrada_ia)[0][0]
    
    resultado_final = 1 if saida_bruta > 0.5 else 0
    
    return jsonify({
        'saida_bruta': float(saida_bruta),
        'resultado_final': resultado_final
    })

if __name__ == '__main__':
    app.run(debug=True)