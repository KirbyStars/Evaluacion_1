#!/usr/bin/env python3

import pandas as pd
import sys

# Columnas que queremos guardar
cols_to_keep = [
    'time', 'latitude', 'longitude', 'depth', 'mag', 'magType', 
    'nst', 'gap', 'dmin', 'rms', 'place', 'type', 
    'horizontalError', 'depthError', 'magError', 'magNst', 'status'
]

#Columnas que necesitan limpieza
cols_to_clean = ['magType', 'place', 'type', 'status']

try:
    #Usamos low_memory=False para asegurar que lea todo como string
    df = pd.read_csv('data.csv', usecols=cols_to_keep, low_memory=False)
except FileNotFoundError:
    print("Error: No se encontró data.csv. Asegúrate de que esté en el directorio.")
    sys.exit(1)
except ValueError as e:
    print(f"Error al leer las columnas: {e}")
    print("Asegúrate de que 'data.csv' tiene todas las columnas esperadas.")
    sys.exit(1)

for col in cols_to_clean:
    #Convertir a string, quitar espacios (trim), y pasar a minúsculas
    df[col] = df[col].astype(str).str.strip().str.lower()

#Unir 'nan' (que viene de nulos) o '' (vacíos) a 'unknown'
df['type'] = df['type'].replace(['nan', ''], 'unknown')

#Guardar el CSV limpio
df.to_csv('earthquakes_clean.csv', index=False, na_rep='') # na_rep='' para no guardar 'NaN'

print("'earthquakes_clean.csv' se ha guardado correctamente.")







