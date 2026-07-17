# Previsão de nota de redação - ENEM 2023

Projeto que tenta prever a nota da redação do ENEM usando as outras 4 notas do candidato (Natureza, Humanas, Linguagens, Matemática) e dados socioeconômicos como renda, escolaridade dos pais e tipo de escola.

Usei XGBoost pra fazer a regressão. Os dados são do ENEM 2023, peguei no Kaggle.

## Sobre o modelo

R²: ~0.41
MAE: ~118

Não é uma precisão muito alta, mas faz sentido - a nota de redação depende de muita coisa que não tá nesses dados (prática de escrita, leitura, etc).

Durante o desenvolvimento percebi que a primeira versão do modelo tinha vazamento de dados: a coluna de média geral incluía a nota da redação, então o modelo estava meio que "colando". Depois de tirar isso e retreinar, o resultado ficou mais baixo, mas correto.

## Como rodar

pip install pandas numpy scikit-learn xgboost matplotlib
python app.py

## Tecnologias

Python, Pandas, XGBoost, Scikit-learn, Matplotlib
