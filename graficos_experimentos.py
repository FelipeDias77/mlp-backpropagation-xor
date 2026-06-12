import matplotlib.pyplot as plt

# ==========================================
# Gráfico 1: Experimento A (Neurônios)
# ==========================================
neuronios = ['2 (Falhou)', '3', '4', '5']
epocas_a = [10000, 7981, 8360, 9383]

plt.figure(figsize=(10, 5))
cores = ['red', 'green', 'blue', 'blue']

# gráfico de barras dentro de uma variável
barras = plt.bar(neuronios, epocas_a, color=cores)

# rótulos de dados
plt.bar_label(barras, fmt='%d', padding=3, fontsize=11, fontweight='bold')

plt.title('Experimento A: Impacto da Quantidade de Neurônios na Convergência (LR=0.2)')
plt.xlabel('Quantidade de Neurônios na Camada Oculta')
plt.ylabel('Número de Épocas')
plt.axhline(y=10000, color='r', linestyle='--', label='Limite de Épocas (10.000)')
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)

plt.savefig('grafico_experimento_A.png')
plt.show()

# ==========================================
# Gráfico 2: Experimento B (Taxa de Aprendizagem)
# ==========================================

taxas_lr = [0.1, 0.2, 0.3, 0.4, 0.5]
epocas_b = [10000, 8360, 5574, 4181, 3345]

plt.figure(figsize=(10, 5))
linha = plt.plot(taxas_lr, epocas_b, marker='o', linestyle='-', color='purple', linewidth=2, markersize=8)

# números no gráfico de linha
for x, y in zip(taxas_lr, epocas_b):
    plt.text(x, y + 200, str(y), ha='center', fontsize=10, fontweight='bold')

plt.title('Experimento B: Impacto da Taxa de Aprendizagem (LR) na Convergência')
plt.xlabel('Taxa de Aprendizagem (Learning Rate)')
plt.ylabel('Número de Épocas')
plt.axhline(y=10000, color='r', linestyle='--', label='Limite de Épocas (10.000)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)

plt.savefig('grafico_experimento_B.png')
plt.show()

# ==========================================
# Gráfico 3: Experimento C (Sementes Aleatórias)
# ==========================================
sementes = ['Seed 0', 'Seed 1', 'Seed 2', 'Seed 3', 'Seed 4']
epocas_c = [6920, 9051, 8309, 9280, 7730]

plt.figure(figsize=(10, 5))
# Cor laranja para diferenciar dos experimentos A (Azul/Verde) e B (Roxo)
cores_c = ['#ff7f0e', '#ff7f0e', '#ff7f0e', '#ff7f0e', '#ff7f0e'] 
barras_c = plt.bar(sementes, epocas_c, color=cores_c)

# Colocando os rótulos exatos em cima de cada barra
plt.bar_label(barras_c, fmt='%d', padding=3, fontsize=11, fontweight='bold')

plt.title('Experimento C: Impacto da Inicialização dos Pesos (Sementes Aleatórias)')
plt.xlabel('Identificador da Semente (Seed)')
plt.ylabel('Número de Épocas')
plt.axhline(y=10000, color='r', linestyle='--', label='Limite de Épocas (10.000)')
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)

# salvando a terceira imagem
plt.savefig('grafico_experimento_C.png')
plt.show()