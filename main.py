import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
import joblib



df = yf.download("^GSPC", start="2024-01-01", interval="1d")

df["precio_futuro"] = df["Close"].shift(-1)
df["precio_ayer"] = df["Close"].shift(1)
df["precio_ultima_semana"] = df["Close"].rolling(7).mean()
df["cambio_porcentual_diario_de_precio"] = df["Close"].pct_change()

df = df.dropna()

split = int(len(df) * 0.85)

X = df[["precio_ayer", "precio_ultima_semana"]]
y = df["precio_futuro"]

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

model = RandomForestRegressor()
model.fit(X_train, y_train)

joblib.dump(model, "modelo.pkl")
model = joblib.load("modelo.pkl")

#test
ypredict = model.predict(X_test)

mae = mean_absolute_error(y_test, ypredict)
print("MAE:", mae)

#uturo
future_days = 5

predicciones = []
fechas_futuras = []

last_row = X.iloc[-1:].copy()
fecha = df.index[-1]

for i in range(future_days):
    pred = model.predict(last_row)[0]
    predicciones.append(pred)

    
    fecha = pd.bdate_range(fecha, periods=2)[-1]
    fechas_futuras.append(fecha)

    
    last_row["precio_ayer"] = pred
    last_row["precio_ultima_semana"] = df["Close"].iloc[-7:].mean()

# grafico
plt.figure(figsize=(12,6))

plt.plot(y_test.index, y_test, label="Real")
plt.plot(y_test.index, ypredict, label="Predicción")

plt.plot(fechas_futuras, predicciones, marker="o", linestyle="--", color="red", label="Futuro")

plt.xticks(rotation=45)
plt.title("Modelo de predicción S&P 500")
plt.legend()

plt.show()