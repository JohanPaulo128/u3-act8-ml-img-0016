# Paso 1: Importación de librerías
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os
print("Johan Paulo Aros NC 0016")

# Paso 2: Creación del Dataset de Comercio Electrónico
# Creamos la carpeta 'datos' si no existe
os.makedirs("datos", exist_ok=True)

# Simulamos datos de 12 clientes de una tienda en línea
datos_vendedores = {
    "Vendedor_ID": [f"V-{i:03d}" for i in range(1, 13)],
    "Ventas_Mes": [5000, 5500, 4800, 5200, 25000, 28000, 26500, 29000, 14000, 15000, 13500, 14500],
    "Llamadas_Diarias": [10, 12, 9, 11, 45, 50, 48, 52, 25, 28, 24, 26],
    "Zona_Asignada": ["Sur", "Sur", "Oeste", "Sur", "Norte", "Centro", "Norte", "Centro", "Este", "Este", "Oeste", "Este"]
}

df = pd.DataFrame(datos_vendedores)
df.to_csv("datos/datos_vendedores.csv", index=False)
print("--- DATOS ORIGINALES DE CLIENTES ---")
print(df.head(6))

# Paso 3: Preprocesamiento y Escalado de Datos

# Seleccionamos solo las variables numéricas para entrenar el modelo
X = df[["Ventas_Mes", "Llamadas_Diarias"]]

# Estandarizamos los datos (Media = 0, Desviación estándar = 1)
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# Paso 4: Entrenamiento del Modelo K-Means

# Definimos 3 grupos (clusters) de clientes
modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# Entrenamos el modelo y asignamos cada cliente a un grupo
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- CLIENTES AGRUPADOS POR EL MODELO ---")
print(df[["Vendedor_ID", "Ventas_Mes", "Llamadas_Diarias", "Segmento"]])

# Paso 5: Motor de Recomendación de Productos
# Diccionario de recomendaciones estratégicas por segmento detectado
catalogo_recomendaciones = {
    0: "Ofertas Flash y Envíos Gratis en Accesorios Económicos",
    1: "Membresía VIP, Preventa de Smartphones y Laptops de Gama Alta",
    2: "Descuentos 2x1 en Moda, Calzado y Artículos Deportivos"
}

# Mapeamos la recomendación según el segmento asignado
df["Producto_Recomendado"] = df["Segmento"].map(catalogo_recomendaciones)

print("\n--- SISTEMA DE RECOMENDACIÓN ACTIVO ---")
for _, fila in df.iterrows():
    print(f"Cliente {fila['Vendedor_ID']} (Grupo {fila['Segmento']}) -> Recomendar: {fila['Producto_Recomendado']}")

# Paso 6: Visualización Gráfica de los Clústeres
plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="Llamadas_Diarias",
    y="Ventas_Mes",
    hue="Segmento",
    palette="viridis",
    s=150
)

plt.title("Segmentación de Clientes para Recomendación de Productos", fontsize=14)
plt.xlabel("Frecuencia de Compra (Pedidos al mes)", fontsize=11)
plt.ylabel("Gasto Mensual ($ USD)", fontsize=11)
plt.legend(title="Clúster Asignado")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
print("Johan Paulo Aros NC 0016")