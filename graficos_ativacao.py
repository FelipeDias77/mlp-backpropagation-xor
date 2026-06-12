import numpy as np
import matplotlib.pyplot as plt

# Definindo o eixo X (-10 a 10)
x = np.linspace(-10, 10, 200)

# ==========================================
# FÓRMULAS DAS FUNÇÕES DE ATIVAÇÃO
# ==========================================
# 1. Sigmóide Binária (Mapeia entre 0 e 1)
sigmoide_binaria = 1 / (1 + np.exp(-x))

# 2. Sigmóide Bipolar (Mapeia entre -1 e 1)
sigmoide_bipolar = (1 - np.exp(-x)) / (1 + np.exp(-x))

# 3. Tangente Hiperbólica (Mapeia entre -1 e 1)
tangente_hiperbolica = np.tanh(x)

# ==========================================
# PLOTANDO OS GRÁFICOS
# ==========================================
# Criação da figura
fig, axs = plt.subplots(1, 3, figsize=(15, 4))

# Gráfico da Sigmóide Binária (Azul)
axs[0].plot(x, sigmoide_binaria, color='blue')
axs[0].set_title('Sigmóide Binária')
axs[0].set_xlabel('Sinal de Entrada')
axs[0].set_ylabel('Saída')
axs[0].grid(True)

# Gráfico da Sigmóide Bipolar (Verde)
axs[1].plot(x, sigmoide_bipolar, color='green')
axs[1].set_title('Sigmóide Bipolar')
axs[1].set_xlabel('Sinal de Entrada')
axs[1].set_ylabel('Saída')
axs[1].grid(True)

# Gráfico da Tangente Hiperbólica (Vermelho)
axs[2].plot(x, tangente_hiperbolica, color='red')
axs[2].set_title('Tangente Hiperbólica')
axs[2].set_xlabel('Sinal de Entrada')
axs[2].set_ylabel('Saída')
axs[2].grid(True)

# Ajuste automático de espaçamento
plt.tight_layout()

# Salvando a imagem
plt.savefig('figura1_funcoes_ativacao.png', dpi=300, bbox_inches='tight')

# Mostrando a janela na tela
plt.show()