from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split

#COLETAR OS DADOS
df = pd.read_csv("ENEM_2023.csv")
df = pd.get_dummies(df, columns=["Genre", "Race", "School_Type", "Region", "Father_Education", "Mother_Education", "Family_Income", "Has_Internet", "Age"])

#FEATURE ENGINEERING
x = df.drop(["Score_Essay", "State", "Mean_Score"], axis=1)
y = df["Score_Essay"]

#TREINANDO A IA
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, random_state=42
)

modelo = XGBRegressor(
    n_estimators=500,
    max_depth=10,
    learning_rate=0.1,
    random_state=42
)

modelo.fit(x_train, y_train)

previsoes = modelo.predict(x_test)

print("MAE:", mean_absolute_error(y_test, previsoes))
print("MSE:", mean_squared_error(y_test, previsoes))
print("R²:", r2_score(y_test, previsoes))


#VISUALIZACAO RESULTADOS DA IA
plt.scatter(y_test, previsoes)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.xlabel("Nota real (Redação)")
plt.ylabel("Nota prevista (Redação)")
plt.title("Quão perto o modelo chegou")
plt.show()

#GRAFICO DOS DADOS QUE INFLUENCIAM O MODELO
importancias = pd.Series(modelo.feature_importances_, index=x.columns)
importancias = importancias.sort_values(ascending=False)
top_importancias = importancias.head(10)
x_grafico = top_importancias.index
y_grafico = top_importancias.values
plt.barh(x_grafico,y_grafico)
plt.show()

print(importancias.head(15))

#DADOS PARA SIMULAR A NOTA DA REDAÇÃO(BASTA ALTERAR PARA TESTAR)
novo_aluno = {
    "Age": 18,
    "Genre": "Male",
    "Race": "Branco (White)",
    "School_Type": "Private",
    "State": "SP",
    "Region": "Southeast",
    "Score_Natural_Sciences": 610.3,
    "Score_Human_Sciences": 645.8,
    "Score_Languages": 598.4,
    "Score_Mathematics": 720.1,
    "Mean_Score": 643.65,
    "Father_Education": "Complete Higher Education",
    "Mother_Education": "Complete Higher Education",
    "Family_Income": "R$ 3960 - 5940",
    "Has_Cell_Phone": 2,
    "Has_Computer": 1,
    "Has_Internet": "Yes"
}

df_novo = pd.DataFrame([novo_aluno])
df_novo = pd.get_dummies(df_novo)
df_novo = df_novo.reindex(columns=x.columns, fill_value=0)

nota_redacao_prevista = modelo.predict(df_novo)

print(f"Nota da redação prevista: {nota_redacao_prevista[0]:.2f}")
