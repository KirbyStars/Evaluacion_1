#!/usr/bin/env python3
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

#Los 5 modelos
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

def train_and_evaluate(model, model_name, X_train, y_train, X_test, y_test):
    """
    Función para entrenar un modelo, imprimir métricas y guardar visualizaciones.
    """
    print(f"\n--- Evaluando modelo: {model_name} ---")
    
    #Entrenar
    model.fit(X_train, y_train)
    
    #Predecir
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    print("\n[Métricas de Entrenamiento]")
    print(f"Accuracy: {accuracy_score(y_train, y_train_pred):.4f}")
    print(classification_report(y_train, y_train_pred, zero_division=0))
    
    print("\n[Métricas de Testeo]")
    print(f"Accuracy: {accuracy_score(y_test, y_test_pred):.4f}")
    print(classification_report(y_test, y_test_pred, zero_division=0))
    
    #Visualización de Resultados (Matriz de Confusión)
    try:
        cm = confusion_matrix(y_test, y_test_pred, labels=model.classes_)
        plt.figure(figsize=(10, 7))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=model.classes_, yticklabels=model.classes_)
        plt.title(f'Matriz de Confusión - {model_name} (Test)')
        plt.xlabel('Predicho')
        plt.ylabel('Verdadero')
        
        #Guardar visualización
        output_filename = f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png'
        plt.savefig(output_filename)
        print(f"Visualización guardada en: {output_filename}")
        plt.close() # Cerrar la figura para liberar memoria
    except Exception as e:
        print(f"No se pudo generar la matriz de confusión para {model_name}: {e}")

    return accuracy_score(y_train, y_train_pred), accuracy_score(y_test, y_test_pred)

def main():
    input_file = 'earthquakes_clean.csv' 
    try:
        data = pd.read_csv(input_file)
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo {input_file}")
        print("Asegúrate de haber corrido el script de limpieza (Paso 2) primero.")
        return
    except Exception as e:
        print(f"Error al leer el archivo: {e}")
        return

    print(f"Datos cargados. {data.shape[0]} filas y {data.shape[1]} columnas.")

    #Preprocesamiento
    target_variable = 'type'
    
    data = data.dropna(subset=[target_variable])
    
    #Contar cuántas veces aparece cada clase en 'type'
    print(f"Contando clases en la variable '{target_variable}'...")
    class_counts = data[target_variable].value_counts()

    #Quedarnos solo con las clases que tienen 2 o más miembros (requerido por stratify)
    classes_to_keep = class_counts[class_counts >= 2].index

    original_rows = data.shape[0]
    data = data[data[target_variable].isin(classes_to_keep)]

    print(f"Filtrando clases raras: Se eliminaron {original_rows - data.shape[0]} filas (clases con 1 solo miembro).")
    print(f"Datos restantes para modelar: {data.shape[0]} filas.")

    #'time' y 'place' se excluyen: 'time' requiere ingeniería compleja y 'place' tiene demasiados valores únicos.
    numeric_features = ['latitude', 'longitude', 'depth', 'mag', 'nst', 'gap', 'dmin', 'rms', 'horizontalError', 'depthError', 'magError', 'magNst']
    categorical_features = ['magType', 'status']
    
    X = data[numeric_features + categorical_features]
    y = data[target_variable]
    
    #Verificar si 'y' tiene suficientes datos para continuar
    if y.nunique() <= 1:
        print(f"Error: La variable objetivo '{target_variable}' tiene solo una clase. No se puede entrenar un clasificador.")
        return

    #Dividir los datos en conjuntos de entrenamiento y prueba (test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    #Para datos numéricos: Imputar faltantes (con la media) y luego escalar (estandarizar)
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])
    
    #Para datos categóricos: Imputar faltantes (con la moda) y luego aplicar One-Hot Encoding
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    #Combinar ambos transformadores
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    #Definir los 5 Modelos de Clasificación
    models = {
        "Regresion_Logistica": LogisticRegression(max_iter=1000, multi_class='auto', random_state=42),
        "Arbol_de_Decision": DecisionTreeClassifier(random_state=42),
        "Random_Forest": RandomForestClassifier(random_state=42),
        "K-Nearest_Neighbors": KNeighborsClassifier(),
        "Naive_Bayes": GaussianNB()
    }
    
    #Para guardar resultados
    results = {}

    #Entrenar y Evaluar los Modelos
    
    for name, model in models.items():
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])
        
        acc_train, acc_test = train_and_evaluate(pipeline, name, X_train, y_train, X_test, y_test)
        results[name] = {'train_accuracy': acc_train, 'test_accuracy': acc_test}

    #Comparación Final y Mejor Modelo
    print("\n--- Resumen de Accuracy de Modelos ---")
    results_df = pd.DataFrame(results).T.sort_values(by='test_accuracy', ascending=False)
    print(results_df)
    results_df.to_csv('model_comparison_metrics.csv')
    
    best_model_name = results_df.index[0]
    best_model_test_acc = results_df.iloc[0]['test_accuracy']
    
    print(f"\n--- Conclusión ---")
    print(f"El mejor modelo (basado en el 'accuracy' de testeo) es: **{best_model_name}**")
    print(f"Alcanzó un accuracy de **{best_model_test_acc:.4f}** en el conjunto de prueba.")
    print("\nSe han guardado las métricas de comparación en 'model_comparison_metrics.csv'")
    print("Se han guardado las matrices de confusión (ej. 'confusion_matrix_random_forest.png') en el directorio.")

if __name__ == "__main__":
    main()
