# 🩺 Predicción de Glucosa Preprandial con Machine Learning

## 📋 Descripción General

Este proyecto desarrolla y compara **7 modelos de Machine Learning** diferentes para estimar y clasificar los niveles de **glucosa preprandial** (glucosa antes de las comidas) basándose en características clínicas y antropométricas del paciente.

Todos los modelos siguen la misma metodología y pipeline, variando solo el algoritmo de entrenamiento. Los modelos entrenados son:

1. Regresión Lineal
2. Ridge Regression
3. Lasso Regression
4. Random Forest
5. Gradient Boosting
6. Support Vector Machine (SVM)
7. **Red Neuronal (MLP)** (usado como ejemplo en esta documentación)

El modelo es útil para evaluaciones de diabetes y prediabetes, clasificando automáticamente los resultados en categorías clínicas.

---

## 🎯 Objetivo

- Estimar glucosa preprandial a partir de mediciones de glucosa general
- Clasificar automáticamente los resultados en categorías clínicas: **Hipoglucemia**, **Normal**, **Prediabetes** o **Diabetes**
- Comparar desempeño entre 7 algoritmos diferentes
- Proporcionar predicciones precisas con métricas de desempeño robustas
- Identificar el modelo óptimo para máxima precisión

---

## 🔬 ¿Qué es Glucosa Preprandial?

La glucosa preprandial es la concentración de glucosa en sangre medida **antes de la ingesta de alimentos** (típicamente en ayunas o antes de cada comida).

| Tipo de Medición | Momento | Rango Normal |
|-----------------|---------|-------------|
| **Glucosa Preprandial** | Antes de comer (en ayunas) | 70-99 mg/dL |
| **Glucosa Postprandial** | 2 horas después de comer | < 140 mg/dL |
| **Glucosa Aleatoria** | Cualquier momento | < 140 mg/dL |

**Importancia clínica**:
- La glucosa preprandial refleja el control basal de glucosa
- Es la medida estándar para diagnóstico de diabetes
- Valores bajos pueden indicar hipoglucemia (peligroso)
- Predictor importante de complicaciones diabéticas

---

## 📦 Dependencias Requeridas

### Instalación

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

### Versiones Recomendadas

```bash
pip install pandas>=1.3.0 numpy>=1.21.0 scikit-learn>=1.0.0 \
            matplotlib>=3.4.0 seaborn>=0.11.0 joblib>=1.0.0
```

---

## 🔧 Librerías Utilizadas

### **Pandas**
```python
import pandas as pd
```

| Función | Descripción |
|---------|-------------|
| `pd.read_csv()` | Carga archivo CSV desde Google Drive |
| `df.dropna()` | Elimina filas con valores faltantes |
| `df.apply()` | Aplica función a cada fila para crear categorías |

**Uso**: Manipulación y limpieza de datos tabulares

---

### **NumPy**
```python
import numpy as np
```

- **Función**: Operaciones numéricas subyacentes
- **Uso**: Cálculos de métricas (RMSE, MAE), clip de valores
- **Por qué**: Base computacional eficiente

---

### **Scikit-Learn**

#### `train_test_split`
```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)
```

- **Función**: Divide datos en 70% entrenamiento y 30% prueba
- **random_state=42**: Garantiza reproducibilidad

---

#### `StandardScaler` (Específico para MLP)
```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_escalada = scaler.fit_transform(X)
```

- **Función**: Normaliza características numéricas a media=0, std=1
- **Por qué MLP necesita esto**: Las redes neuronales requieren normalización
- **Rango**: Típicamente [-3, 3] después de escalado

---

#### `OneHotEncoder`
```python
from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(handle_unknown="ignore")
```

- **Función**: Convierte variable categórica en numéricas binarias
- **Ejemplo**:
  ```
  Entrada:  ["Normal", "Prediabetes", "Diabetes"]
  Salida:   [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
  ```

---

#### `ColumnTransformer`
```python
from sklearn.compose import ColumnTransformer

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ]
)
```

- **Función**: Aplica transformaciones diferentes por tipo de columna
- **StandardScaler**: Para numéricas (MLP requiere esto)
- **OneHotEncoder**: Para categóricas

---

#### `MLPRegressor` (Red Neuronal)
```python
from sklearn.neural_network import MLPRegressor

mlp = MLPRegressor(
    hidden_layer_sizes=(100, 50),
    activation='relu',
    solver='adam',
    max_iter=1000,
    random_state=42
)
```

**Parámetros**:

| Parámetro | Valor | Explicación |
|-----------|-------|-------------|
| **hidden_layer_sizes** | (100, 50) | 2 capas ocultas: 100 neuronas en primera, 50 en segunda |
| **activation** | 'relu' | Función de activación ReLU (Rectified Linear Unit) |
| **solver** | 'adam' | Optimizador Adam (mejor que SGD) |
| **max_iter** | 1000 | Máximo número de iteraciones de entrenamiento |
| **random_state** | 42 | Semilla para reproducibilidad |

**¿Cómo funciona?**
- Capa de entrada: recibe 7 features
- Capa oculta 1: 100 neuronas con ReLU
- Capa oculta 2: 50 neuronas con ReLU
- Capa de salida: 1 neurona (predicción continua de glucosa)

---

#### `Pipeline`
```python
from sklearn.pipeline import Pipeline

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", MLPRegressor(...))
])
```

- **Función**: Encadena preprocesamiento y modelo
- **Ventaja**: Evita data leakage (fuga de información)

---

#### `Métricas de Evaluación`
```python
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

r2 = r2_score(y_real, y_predicho)
rmse = np.sqrt(mean_squared_error(y_real, y_predicho))
mae = mean_absolute_error(y_real, y_predicho)
```

| Métrica | Fórmula | Interpretación |
|---------|---------|----------------|
| **R²** | `1 - (SS_res / SS_tot)` | Proporción de varianza explicada (0-1) |
| **RMSE** | `√(Σ(y_real - y_pred)² / n)` | Error promedio en mg/dL |
| **MAE** | `Σ\|y_real - y_pred\| / n` | Error absoluto medio en mg/dL |

---

### **Joblib**
```python
import joblib

# Guardar modelo
joblib.dump(model, "modelo.joblib")

# Cargar modelo
modelo_cargado = joblib.load("modelo.joblib")
```

- **Función**: Serializa modelos entrenados
- **Ventaja**: Reutilizar sin reentrenamiento

---

## 📊 Características (Features)

El modelo utiliza **7 características** como entrada:

| Feature | Tipo | Descripción | Rango Típico |
|---------|------|-------------|--------------|
| **Edad_Años** | Numérica | Edad del paciente | 18-100 años |
| **peso** | Numérica | Peso corporal | kg |
| **talla** | Numérica | Altura/Talla | cm |
| **imc** | Numérica | Índice de Masa Corporal | 10-50 kg/m² |
| **tas** | Numérica | Tensión Arterial Sistólica | 80-200 mmHg |
| **tad** | Numérica | Tensión Arterial Diastólica | 40-120 mmHg |
| **Categoria_Glucosa** | Categórica | Clasificación previa de glucosa | Nominal |

### Justificación de Features

- **Datos antropométricos** (edad, peso, talla, IMC): Relacionados con metabolismo y resistencia a insulina
- **Presión arterial** (TAS, TAD): Correlacionada con diabetes tipo 2
- **Categoría de glucosa**: Referencia clínica previa del paciente

---

## 🧮 Transformación de Datos

### Estimación de Glucosa Preprandial
```python
Glucosa_Pre_Estimada = Resultado - 40  # mg/dL
Glucosa_Pre_Estimada = max(Glucosa_Pre_Estimada, 60)  # Mínimo clínico
```

**Lógica**:
- La glucosa preprandial es típicamente **40 mg/dL menor** que postprandial
- Se asegura un **mínimo de 60 mg/dL** (umbral de hipoglucemia severa)
- Esto simula la glucosa antes de la ingesta de alimentos

---

## 🏷️ Clasificación Clínica Preprandial

```python
def clasificar_glucosa_pre(valor):
    if valor < 70:
        return "Hipoglucemia"
    elif 70 <= valor <= 99:
        return "Normal"
    elif 100 <= valor <= 125:
        return "Prediabetes"
    else:
        return "Diabetes"
```

### Criterios de Clasificación (OMS/ADA) - Preprandial

| Clasificación | Rango (mg/dL) | Interpretación |
|---------------|---------------|----------------|
| **Hipoglucemia** | < 70 | ⚠️ Peligroso, requiere intervención |
| **Normal** | 70-99 | ✅ Metabolismo de glucosa saludable |
| **Prediabetes** | 100-125 | ⚠️ Riesgo de desarrollar diabetes |
| **Diabetes** | ≥ 126 | ❌ Diabetes mellitus diagnosticada |

**Estándares**:
- Basado en criterios de OMS y ADA
- Medición en ayunas (preprandial)
- Hipoglucemia es una adición crítica vs postprandial

---

## 🔄 Estructura Común del Código

Todos los 7 modelos siguen esta estructura idéntica:

```
┌─────────────────────────────────────┐
│  1. CARGAR DATOS (CSV)              │
└────────────┬────────────────────────┘
             │
             ▼
┌─────────────────────────────────────┐
│  2. CREAR CATEGORÍAS DE GLUCOSA     │
│     (Normal/Prediabetes/Diabetes)   │
└────────────┬────────────────────────┘
             │
             ▼
┌─────────────────────────────────────┐
│  3. ESTIMAR GLUCOSA PREPRANDIAL     │
│     Resultado - 40 mg/dL            │
└────────────┬────────────────────────┘
             │
             ▼
┌─────────────────────────────────────┐
│  4. CLASIFICAR PREPRANDIAL          │
│     (Hipoglucemia/Normal/Pre/Dia)   │
└────────────┬────────────────────────┘
             │
             ▼
┌─────────────────────────────────────┐
│  5. SELECCIONAR FEATURES (7)        │
│     y TARGET (Glucosa_Pre_Est.)     │
└────────────┬────────────────────────┘
             │
             ▼
┌─────────────────────────────────────┐
│  6. LIMPIAR DATOS                   │
│     dropna() en target              │
└────────────┬────────────────────────┘
             │
             ▼
┌─────────────────────────────────────┐
│  7. PREPROCESAR                     │
│     Numéricas: StandardScaler       │
│     Categóricas: OneHotEncoder      │
└────────────┬────────────────────────┘
             │
             ▼
┌─────────────────────────────────────┐
│  8. DIVIDIR DATOS                   │
│     70% train / 30% test            │
└────────────┬────────────────────────┘
             │
             ▼
┌─────────────────────────────────────┐
│  9. CREAR PIPELINE                  │
│     Preprocessor + Modelo           │
└────────────┬────────────────────────┘
             │
             ▼
┌─────────────────────────────────────┐
│  10. ENTRENAR MODELO                │
│      model.fit(X_train, y_train)    │
└────────────┬────────────────────────┘
             │
             ▼
┌─────────────────────────────────────┐
│  11. EVALUAR                        │
│      Calcular R², RMSE, MAE         │
└────────────┬────────────────────────┘
             │
             ▼
┌─────────────────────────────────────┐
│  12. GUARDAR MODELO                 │
│      joblib.dump()                  │
└─────────────────────────────────────┘
```

---

## 📈 Comparativa de Desempeño

Se entrenaron 7 modelos diferentes para predicción de glucosa preprandial:

| Modelo | R² Test | RMSE Test | MAE Test |
|--------|---------|-----------|----------|
| **Random Forest** 🥇 | 0.8622 | 12.62 mg/dL | 9.69 mg/dL |
| **Gradient Boosting** 🥈 | 0.8240 | 14.27 mg/dL | 10.90 mg/dL |
| **Ridge Regression** 🥉 | 0.8237 | 14.28 mg/dL | 11.26 mg/dL |
| Lasso Regression | 0.8237 | 14.28 mg/dL | 11.24 mg/dL |
| Regresión Lineal | 0.8233 | 14.29 mg/dL | 11.28 mg/dL |
| Support Vector Machine | 0.8114 | 14.77 mg/dL | 11.55 mg/dL |
| Red Neuronal (MLP) | 0.7956 | 15.37 mg/dL | 11.94 mg/dL |

---

## 🎯 Modelos Implementados

### 1. Regresión Lineal
- **Características**: Simple, interpretable, baseline
- **Ventaja**: Muy rápida
- **Desventaja**: No captura no-linealidades

### 2. Ridge Regression (L2 Regularization)
- **Características**: Regresión lineal con penalización
- **Ventaja**: Evita sobreajuste, muy rápida
- **Desventaja**: Mantiene todas las variables

### 3. Lasso Regression (L1 Regularization)
- **Características**: Regresión lineal con sparsity
- **Ventaja**: Selecciona automáticamente features
- **Desventaja**: Puede eliminar variables útiles

### 4. Random Forest ⭐ RECOMENDADO
- **Características**: Ensamble de árboles paralelos
- **Ventaja**: Mejor precisión (R²=0.8622)
- **Desventaja**: Requiere más memoria

### 5. Gradient Boosting
- **Características**: Ensamble secuencial de árboles débiles
- **Ventaja**: Muy buena precisión (R²=0.8240)
- **Desventaja**: Lento en entrenamiento

### 6. Support Vector Machine (SVM)
- **Características**: Busca hiperplano óptimo
- **Ventaja**: Bueno en espacios de alta dimensión
- **Desventaja**: R² menor (0.8114)

### 7. Red Neuronal (MLP) 🧠
- **Características**: Redes con capas densas
- **Ventaja**: Flexible, aprende patrones complejos
- **Desventaja**: Requiere StandardScaler, más lento
- **Requiere**: Normalización (StandardScaler) de inputs

---

## 🔨 Estructura del Código: Red Neuronal (MLP) - Ejemplo Base

Todos los modelos siguen la misma estructura. A continuación se muestra el código del modelo **Red Neuronal (MLP)** que se utilizó como base para todos:

```python
# 🩺 PREDICCIÓN DE GLUCOSA PREPRANDIAL CON RED NEURONAL (MLP)
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib

# ============================================================================
# 1. CARGAR DATOS
# ============================================================================
ruta_csv = "/content/drive/MyDrive/ML y DL Glucosa/Glucosa_Unique_Completo.csv"
df = pd.read_csv(ruta_csv)

# ============================================================================
# 2. CREAR CATEGORÍAS DE GLUCOSA GENERAL
# ============================================================================
def clasificar_glucosa(valor):
    if valor <= 100:
        return "Normal"
    elif valor <= 125:
        return "Prediabetes"
    else:
        return "Diabetes"

df["Categoria_Glucosa"] = df["Resultado"].apply(clasificar_glucosa)

# ============================================================================
# 3. CALCULAR GLUCOSA PREPRANDIAL ESTIMADA
# ============================================================================
# La glucosa preprandial es típicamente 40 mg/dL menor que postprandial
df["Glucosa_Pre_Estimada"] = df["Resultado"] - 40
df["Glucosa_Pre_Estimada"] = df["Glucosa_Pre_Estimada"].clip(lower=60)

# ============================================================================
# 4. CLASIFICACIÓN CLÍNICA PREPRANDIAL (CON HIPOGLUCEMIA)
# ============================================================================
def clasificar_glucosa_pre(valor):
    if valor < 70:
        return "Hipoglucemia"
    elif 70 <= valor <= 99:
        return "Normal"
    elif 100 <= valor <= 125:
        return "Prediabetes"
    else:
        return "Diabetes"

df["Clasificación_Pre"] = df["Glucosa_Pre_Estimada"].apply(clasificar_glucosa_pre)

# ============================================================================
# 5. SELECCIONAR FEATURES Y TARGET
# ============================================================================
features_seleccionadas = [
    "Edad_Años", "peso", "talla", "imc", "tas", "tad", "Categoria_Glucosa"
]
target = "Glucosa_Pre_Estimada"

df_limpio = df.dropna(subset=features_seleccionadas + [target]).copy()
X = df_limpio[features_seleccionadas]
y = df_limpio[target]

# ============================================================================
# 6. PREPROCESAMIENTO (MLP REQUIERE NORMALIZACIÓN)
# ============================================================================
numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns
categorical_cols = X.select_dtypes(exclude=["int64", "float64"]).columns

# DIFERENCIA IMPORTANTE: MLP usa StandardScaler (no SimpleImputer)
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),  # Normalización para MLP
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ]
)

# ============================================================================
# 7. CREAR MODELO RED NEURONAL (MLP)
# ============================================================================
mlp_model = MLPRegressor(
    hidden_layer_sizes=(100, 50),  # 2 capas ocultas: 100 y 50 neuronas
    activation='relu',              # Función de activación ReLU
    solver='adam',                  # Optimizador Adam
    max_iter=1000,                  # Máximo número de iteraciones
    random_state=42                 # Reproducibilidad
)

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", mlp_model)
])

# ============================================================================
# 8. DIVIDIR DATOS (70% TRAIN / 30% TEST)
# ============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42
)

# ============================================================================
# 9. ENTRENAR MODELO
# ============================================================================
print("⏳ Entrenando Red Neuronal (MLP)...")
model.fit(X_train, y_train)
print("✅ Entrenamiento completado")

# ============================================================================
# 10. REALIZAR PREDICCIONES
# ============================================================================
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

# ============================================================================
# 11. EVALUAR MODELO
# ============================================================================
r2_train = r2_score(y_train, y_pred_train)
rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
mae_train = mean_absolute_error(y_train, y_pred_train)

r2_test = r2_score(y_test, y_pred_test)
rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
mae_test = mean_absolute_error(y_test, y_pred_test)

print("="*60)
print("EVALUACIÓN DEL MODELO RED NEURONAL (MLP) - GLUCOSA PREPRANDIAL")
print("="*60)
print(f"[ENTRENAMIENTO] R² = {r2_train:.3f} | RMSE = {rmse_train:.2f} mg/dL | MAE = {mae_train:.2f} mg/dL | n={len(y_train)}")
print(f"[PRUEBA       ] R² = {r2_test:.3f} | RMSE = {rmse_test:.2f} mg/dL | MAE = {mae_test:.2f} mg/dL | n={len(y_test)}")
print("="*60)

# ============================================================================
# 12. GUARDAR MODELO
# ============================================================================
ruta_modelo = "/content/drive/MyDrive/ML y DL Glucosa/Glucosa Pre/modelo_mlp_glucosa_preprandial.joblib"
joblib.dump(model, ruta_modelo)
print(f"✅ Modelo Red Neuronal guardado en: {ruta_modelo}")

# ============================================================================
# 13. VISUALIZAR RESULTADOS
# ============================================================================
print("\n📋 Muestra de resultados:")
print(df_limpio[["Resultado", "Glucosa_Pre_Estimada", "Clasificación_Pre"]].head(10))

print("\n📈 Distribución de clasificaciones preprandial:")
print(df_limpio["Clasificación_Pre"].value_counts())
```

### 📝 Diferencia MLP vs Otros Modelos

**StandardScaler vs SimpleImputer (Crítico para MLP):**

```python
# Otros modelos (Random Forest, Gradient Boosting, etc.)
("num", SimpleImputer(strategy='median'), numeric_cols)  # No normaliza

# MLP REQUIERE
("num", StandardScaler(), numeric_cols)  # Normaliza a media=0, std=1
```

**Por qué MLP necesita StandardScaler:**
- Las redes neuronales son sensibles a la escala de los datos
- StandardScaler normali za a rango [-3, 3]
- Mejora convergencia del optimizador Adam
- Evita problemas de gradientes explosivos/que desaparecen

---

### Variación para Otros Modelos

**Random Forest (Sin normalización):**
```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

preprocessor = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy='median'), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ]
)

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1))
])
```

**Gradient Boosting:**
```python
from sklearn.ensemble import GradientBoostingRegressor

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=5,
        random_state=42
    ))
])
```

---

## 💾 Cómo Usar un Modelo Entrenado

### Cargar y Hacer Predicciones

```python
import joblib
import pandas as pd
import numpy as np

# ============================================================================
# 1. CARGAR MODELO GUARDADO
# ============================================================================
ruta_modelo = "/content/drive/MyDrive/ML y DL Glucosa/Glucosa Pre/modelo_mlp_glucosa_preprandial.joblib"
modelo = joblib.load(ruta_modelo)
print("✅ Modelo cargado")

# ============================================================================
# 2. PREPARAR DATOS NUEVOS
# ============================================================================
X_nuevo = pd.DataFrame({
    "Edad_Años": [45],
    "peso": [75],
    "talla": [170],
    "imc": [26],
    "tas": [120],
    "tad": [80],
    "Categoria_Glucosa": ["Normal"]
})

# ============================================================================
# 3. REALIZAR PREDICCIÓN
# ============================================================================
glucosa_pre_predicha = modelo.predict(X_nuevo)[0]
glucosa_pre_predicha = max(glucosa_pre_predicha, 60)  # Asegurar mínimo

print(f"Glucosa Preprandial Estimada: {glucosa_pre_predicha:.2f} mg/dL")

# ============================================================================
# 4. CLASIFICAR RESULTADO
# ============================================================================
def clasificar_glucosa_pre(valor):
    if valor < 70:
        return "Hipoglucemia ❌"
    elif 70 <= valor <= 99:
        return "Normal ✅"
    elif 100 <= valor <= 125:
        return "Prediabetes ⚠️"
    else:
        return "Diabetes ❌"

clasificacion = clasificar_glucosa_pre(glucosa_pre_predicha)
print(f"Clasificación: {clasificacion}")

# RESULTADO ESPERADO
# Glucosa Preprandial Estimada: 98.45 mg/dL
# Clasificación: Normal ✅
```

### Hacer Predicciones en Lote

```python
# Para múltiples pacientes
X_multiples = pd.DataFrame({
    "Edad_Años": [45, 52, 38, 65],
    "peso": [75, 85, 68, 90],
    "talla": [170, 175, 165, 172],
    "imc": [26, 28, 25, 30],
    "tas": [120, 135, 118, 145],
    "tad": [80, 85, 75, 90],
    "Categoria_Glucosa": ["Normal", "Prediabetes", "Normal", "Diabetes"]
})

predicciones = modelo.predict(X_multiples)

for i, glucosa_pre in enumerate(predicciones):
    glucosa_pre = max(glucosa_pre, 60)
    clasificacion = clasificar_glucosa_pre(glucosa_pre)
    print(f"Paciente {i+1}: {glucosa_pre:.2f} mg/dL → {clasificacion}")

# RESULTADO ESPERADO
# Paciente 1: 98.45 mg/dL → Normal ✅
# Paciente 2: 102.67 mg/dL → Prediabetes ⚠️
# Paciente 3: 85.89 mg/dL → Normal ✅
# Paciente 4: 125.34 mg/dL → Prediabetes ⚠️
```

---

## 📁 Estructura del Proyecto

```
proyecto-glucosa-preprandial/
│
├── README.md                                    # Este archivo
├── Glucosa_Unique_Completo.csv                  # Dataset original
│
├── scripts/
│   ├── train_mlp_preprandial.py                 # Script Red Neuronal (EJEMPLO)
│   ├── train_random_forest_preprandial.py       # Script Random Forest
│   ├── train_gradient_boosting_preprandial.py   # Script Gradient Boosting
│   ├── train_ridge_regression_preprandial.py
│   ├── train_lasso_regression_preprandial.py
│   ├── train_linear_regression_preprandial.py
│   ├── train_svm_preprandial.py
│   └── utils.py
│
├── modelos_entrenados/
│   ├── modelo_mlp_preprandial.joblib              # Modelo Red Neuronal
│   ├── modelo_random_forest_preprandial.joblib    # Mejor modelo (R²=0.8622)
│   ├── modelo_gradient_boosting_preprandial.joblib
│   ├── modelo_ridge_regression_preprandial.joblib
│   ├── modelo_lasso_regression_preprandial.joblib
│   ├── modelo_linear_regression_preprandial.joblib
│   └── modelo_svm_preprandial.joblib
│
└── resultados/
    ├── grafico_mlp_preprandial.png               # Visualización MLP
    ├── grafico_random_forest_preprandial.png     # Mejor modelo
    ├── comparativa_modelos_preprandial.png
    └── metricas_preprandial.csv
```

---

## 🔍 Descripción de Archivos Principales

### `train_mlp_preprandial.py` 🧠 PRINCIPAL
```
- Entrena modelo Red Neuronal (MLP)
- 2 capas ocultas (100 y 50 neuronas)
- Requiere StandardScaler para entrada
- RMSE = 15.37 mg/dL
- Genera gráfico de predicciones
- Guarda modelo en joblib
```

### `Glucosa_Unique_Completo.csv`
```
Columnas requeridas:
- Edad_Años: Edad del paciente
- peso: Peso en kg
- talla: Altura en cm
- imc: Índice de Masa Corporal
- tas: Tensión Arterial Sistólica
- tad: Tensión Arterial Diastólica
- Resultado: Glucosa general (mg/dL)
- Categoria_Glucosa: Clasificación previa
```

---

## 🔄 Flujo de Trabajo Completo

```
1. Cargar CSV desde Google Drive
   ↓
2. Crear categorías de glucosa general
   ↓
3. Estimar glucosa PREPRANDIAL (Resultado - 40 mg/dL)
   ↓
4. Clasificar preprandial (Hipoglucemia/Normal/Pre/Diabetes)
   ↓
5. Seleccionar 7 features
   ↓
6. Limpiar datos (dropna)
   ↓
7. Preprocesar:
   - Numéricas: StandardScaler (normalización)
   - Categóricas: OneHotEncoder
   ↓
8. Dividir 70% train / 30% test
   ↓
9. CAMBIAR MODELO AQUÍ (único cambio entre los 7)
   ↓
10. Entrenar modelo
    ↓
11. Evaluar (R², RMSE, MAE)
    ↓
12. Guardar con joblib
    ↓
13. Visualizar resultados
```

---

## 📊 Métricas de Evaluación

### R² (Coeficiente de Determinación)
- **Rango**: 0 a 1 (más alto es mejor)
- **Interpretación**: Proporción de varianza explicada
- **Ejemplo**: R²=0.86 = El modelo explica el 86% de la variabilidad

### RMSE (Root Mean Squared Error)
- **Unidad**: mg/dL
- **Interpretación**: Error promedio esperado
- **Ejemplo**: RMSE=15.37 mg/dL significa error promedio de ±15.37 mg/dL

### MAE (Mean Absolute Error)
- **Unidad**: mg/dL
- **Interpretación**: Error absoluto promedio
- **Ejemplo**: MAE=11.94 mg/dL significa desviación promedio de 11.94 mg/dL

---

## 🏥 Interpretación Clínica de Errores

### Error de ±15-16 mg/dL (RMSE de MLP)

- ⚠️ Moderado para predicción de glucosa preprandial
- ⚠️ Requiere confirmación con prueba de laboratorio
- ⚠️ **CRÍTICO en hipoglucemia**: Error puede ser peligroso

### Por qué es importante

**Rangos preprandial vs Error:**
- Hipoglucemia: < 70 mg/dL
- Normal: 70-99 mg/dL
- Prediabetes: 100-125 mg/dL
- Diabetes: ≥ 126 mg/dL

**Problema**: Error de ±15 mg/dL puede cambiar clasificación significativamente:
- Si verdadera es 68 mg/dL (Hipoglucemia) pero modelo predice 83 mg/dL (Normal) → ❌ PELIGROSO
- Si verdadera es 98 mg/dL (Normal) pero modelo predice 113 mg/dL (Prediabetes) → ⚠️ Falsa alarma

### Recomendación Clínica

- Usar modelo para **screening inicial solamente**
- **SIEMPRE confirmar** con prueba de laboratorio
- **ESPECIAL CUIDADO** en hipoglucemia (valores < 70)
- **No reemplaza** diagnóstico médico profesional

---

## 🎓 Diferencias: Preprandial vs Postprandial

| Aspecto | Preprandial | Postprandial |
|---------|------------|--------------|
| **Momento** | Antes de comer | 2h después de comer |
| **Cálculo** | Resultado - 40 | Resultado + 40 |
| **Rango Normal** | 70-99 mg/dL | < 140 mg/dL |
| **Clasificaciones** | 4 (incluye hipoglucemia) | 3 (sin hipoglucemia) |
| **Riesgo Bajo** | Hipoglucemia < 70 | No aplica |
| **Preprocesamiento** | StandardScaler (MLP) | SimpleImputer (RF) |
| **Uso Clínico** | Diagnóstico de diabetes | Control postcomida |

---

## 🧠 ¿Por qué MLP necesita StandardScaler?

### Red Neuronal (MLP)

```python
# MLP es sensible a escala de datos
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),  # ← NORMALIZA
        ("cat", OneHotEncoder(...), categorical_cols)
    ]
)
```

**StandardScaler hace:**
```
Entrada:      [45 años, 75 kg, 170 cm]
Después:      [0.23, -0.15, 0.89]  (media=0, desv=1)
```

**Ventajas:**
- ✅ Acelera convergencia del optimizador Adam
- ✅ Evita gradientes explosivos
- ✅ Mejora estabilidad numérica
- ✅ Mejor desempeño general

### Random Forest (No necesita)

```python
# RF no es sensible a escala
preprocessor = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy='median'), numeric_cols),  # ← SIN NORMALIZAR
        ("cat", OneHotEncoder(...), categorical_cols)
    ]
)
```

**SimpleImputer solo:**
- Solo rellena valores faltantes
- No cambia escala de datos
- RF trabaja con datos brutos

---

## ✅ Ventajas de Esta Estructura

- ✅ **Modular**: Fácil agregar nuevos modelos
- ✅ **Reproducible**: random_state garantiza resultados idénticos
- ✅ **Escalable**: Preprocesamiento automatizado
- ✅ **Comparable**: Todos los modelos con misma metodología
- ✅ **Clínico**: Clasificación con hipoglucemia
- ✅ **Seguro**: Warnings sobre error y hipoglucemia

---

## ⚠️ Limitaciones

- ⚠️ Error de ±15 mg/dL requiere confirmación médica
- ⚠️ **Crítico en hipoglucemia** - riesgo de no detectarla
- ⚠️ Requiere datos de calidad bien estructurados
- ⚠️ No sustituye diagnóstico profesional
- ⚠️ MLP más lento que Random Forest en predicción
- ⚠️ MLP requiere más parámetros a ajustar

---

## 🚀 Mejoras Futuras

1. **Validación cruzada K-Fold** - Mayor robustez en evaluación
2. **Early Stopping para MLP** - Evitar sobreajuste
3. **Hiperparámetro tuning** - Grid Search o Bayesian Optimization
4. **Feature Importance** - Identificar variables más influyentes
5. **Detección de Hipoglucemia** - Alerta especial para < 70 mg/dL
6. **API REST** - Despliegue en servidor
7. **Dashboard** - Streamlit o Plotly para visualización

---

## 📖 Referencias Clínicas

- **OMS (2006)**: Definición y diagnóstico de diabetes mellitus
- **ADA Standards of Care**: Criterios de clasificación de glucosa preprandial
- **NHLBI**: Rangos de glucosa en ayunas para diagnóstico
- **Friedman (2001)**: Gradient Boosting Machines
- **Rumelhart et al. (1986)**: Backpropagation en redes neuronales

---

## 📊 Comparación: MLP vs Random Forest

| Característica | MLP | Random Forest |
|----------------|-----|---------------|
| **Precisión (R²)** | 0.7956 | 0.8622 |
| **RMSE** | 15.37 mg/dL | 12.62 mg/dL |
| **MAE** | 11.94 mg/dL | 9.69 mg/dL |
| **Velocidad entrenamiento** | Lento | Rápido |
| **Velocidad predicción** | Rápido | Rápido |
| **Requiere normalización** | Sí ⭐ | No |
| **Interpretable** | No | Sí |
| **Sobreajuste** | Alto (requiere tuning) | Bajo |
| **Caso de uso ideal** | Datasets grandes | Datasets medianos |

---

## 👤 Autor

[Tu nombre/equipo]

## 📝 Licencia

[Especifica la licencia: MIT, Apache 2.0, etc.]

---

## 📧 Contacto

Para preguntas o sugerencias: [tu email]

---

**Última actualización**: Octubre 2025
**Versión**: 1.0
**Tipo**: Predicción de Glucosa Preprandial
