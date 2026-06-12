from flask import Flask, render_template, request, jsonify
import numpy as np

app = Flask(__name__)

# CÓDIGO DA REDE NEURAL (MLP)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def derivada_sigmoid(saida):
    return saida * (1 - saida)

class MLP:
    def __init__(self, ocultos=4, lr=0.3, seed=42):
        self.lr = lr
        np.random.seed(seed)
        self.W1 = np.random.uniform(-1, 1, (2, ocultos))
        self.b1 = np.random.uniform(-1, 1, (1, ocultos))
        self.W2 = np.random.uniform(-1, 1, (ocultos, 1))
        self.b2 = np.random.uniform(-1, 1, (1, 1))

    def treinar(self, X, y, max_epocas=10000, tolerancia=0.001):
        for epoca in range(max_epocas):
            z1 = np.dot(X, self.W1) + self.b1
            a1 = sigmoid(z1)
            z2 = np.dot(a1, self.W2) + self.b2
            saida = sigmoid(z2)
            
            erro = y - saida
            mse = np.mean(erro**2)
            if mse <= tolerancia: break
                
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

# Instancia e treina a rede ao ligar o servidor
print("Treinando a Rede Neural para o Backend...")
ia_xor = MLP()
X_treino = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_treino = np.array([[0], [1], [1], [0]])
ia_xor.treinar(X_treino, y_treino)
print("IA Pronta e Aguardando Conexões!")

# ROTAS DO FLASK (API)

@app.route('/')
def index():
    # Renderiza a interface visual
    return render_template('index.html')

@app.route('/prever', methods=['POST'])
def fazer_previsao():
    # Recebe os dados do front-end em formato JSON
    dados = request.get_json()
    valorA = int(dados['entradaA'])
    valorB = int(dados['entradaB'])
    
    # Formata para o NumPy e passa na rede neural
    entrada_ia = np.array([[valorA, valorB]])
    saida_bruta = ia_xor.prever(entrada_ia)[0][0]
    
    # Arredonda a saída bruta para 0 ou 1
    resultado_final = 1 if saida_bruta > 0.5 else 0
    
    # Devolve a resposta pro navegador
    return jsonify({
        'saida_bruta': float(saida_bruta),
        'resultado_final': resultado_final
    })

if __name__ == '__main__':
    app.run(debug=True)