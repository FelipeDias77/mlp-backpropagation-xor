# 🧠 Rede Neural MLP com Backpropagation (Porta XOR)

Este projeto implementa do zero uma rede neural **Multilayer Perceptron (MLP)** utilizando o algoritmo de **Backpropagation**. O objetivo principal é resolver o problema não-linear da porta lógica XOR, analisando a influência de hiperparâmetros (taxa de aprendizagem, número de neurônios e inicialização de pesos) na convergência do modelo.

Projeto desenvolvido como parte dos requisitos da disciplina de Inteligência Artificial do curso de **Tecnologia em Sistemas para Internet (TSI)** do **Instituto Federal de Brasília (IFB)**.

## 🚀 Diferenciais do Projeto
Além dos scripts matemáticos para análise via terminal, este projeto conta com uma **API Web (Flask)** e uma interface de usuário interativa, permitindo testar a rede neural em tempo real direto do navegador.

## 🛠️ Tecnologias Utilizadas
* **Python 3.13** (Linguagem base)
* **NumPy** (Matemática matricial e derivadas)
* **Matplotlib** (Geração de gráficos analíticos)
* **Flask** (Backend para a aplicação Web)
* **HTML/CSS/JS** (Interface do front-end)

## 📁 Estrutura de Arquivos
* `app.py`: Servidor Flask. Treina a rede neural na inicialização e serve a API.
* `mlp_experimentos.py`: Motor matemático para rodar os Experimentos A, B e C no terminal.
* `graficos_ativacao.py` e `graficos_experimentos.py`: Scripts de plotagem das análises visuais.
* `templates/index.html`: Interface visual (Front-end).

## ⚙️ Como Executar o Projeto

### 1. Preparando o Ambiente
Clone o repositório e crie um ambiente virtual:
```bash
git clone https://github.com/FelipeDias77/mlp-backpropagation-xor.git
cd mlp-backpropagation-xor
python -m venv .venv

Ative o ambiente (Windows):
.venv\Scripts\activate
Bash
pip install numpy matplotlib flask

2. Rodando a Interface Web (Dashboard Interativo)
Inicie o servidor local para interagir com a Inteligência Artificial:
Bash
python app.py
Acesse http://127.0.0.1:5000/ no seu navegador para utilizar a porta XOR.

3. Rodando os Experimentos Acadêmicos
Para gerar os dados consolidados e gráficos do artigo científico:
Bash
python mlp_experimentos.py
python graficos_ativacao.py
python graficos_experimentos.py
