# Guia rapida para explicar el proyecto

## Finalidad

El proyecto aplica un flujo de mineria de datos sobre informacion academica de estudiantes. El objetivo es limpiar el archivo entregado por la docente, dejarlo con encabezados correctos, eliminar registros incompletos y preparar los datos para clasificarlos en Weka.

## Relacion con KDD

1. Seleccion: se toma el archivo `.txt` con datos de estudiantes.
2. Preprocesamiento: se asignan encabezados, se detectan valores vacios o nulos y se eliminan filas incompletas.
3. Transformacion: se exporta el dataset limpio a `.xlsx`, `.csv` y `.arff`. Para Weka, la fecha de nacimiento se convierte a `edad_aprox` porque muchos algoritmos trabajan mejor con atributos numericos que con fechas.
4. Mineria de datos: se ejecutan algoritmos de clasificacion en Weka.
5. Evaluacion: se comparan porcentajes de acierto, errores y matriz de confusion de cada modelo.
6. Interpretacion: se decide que algoritmo funciona mejor y se explica por que.

## Que decir sobre la limpieza

El archivo original viene separado por `|` y algunas filas pueden traer campos vacios, espacios en blanco o valores tipo `NULL`. El programa normaliza esos valores como nulos y elimina cualquier fila incompleta para evitar que Weka aprenda categorias falsas.

Con el archivo de ejemplo:

- Filas originales: 4479
- Filas limpias: 4430
- Filas eliminadas por nulos/vacios: 49
- Columnas: 36
- Variable objetivo: `variable_objetivo`

Distribucion final:

- Graduado: 2212
- Desercion: 1423
- Inscrito: 795

## Algoritmos usados

- ZeroR: clasificador base. Sirve como comparacion minima porque predice la clase mayoritaria.
- J48: arbol de decision. Es facil de interpretar y permite explicar reglas.
- RandomForest: conjunto de arboles. Suele mejorar el rendimiento, aunque es menos interpretable que J48.

## Resultados del ejemplo con validacion cruzada

- ZeroR: 49.9323% correctamente clasificadas.
- J48: 75.2822% correctamente clasificadas.
- RandomForest: alrededor de 75% correctamente clasificadas.

La validacion cruzada es el resultado correcto para comparar modelos porque evalua el rendimiento en particiones no usadas para entrenar en cada fold. El resultado sobre entrenamiento puede ser mucho mas alto y no debe usarse como comparacion principal.

## Comandos clave

```powershell
python .\src\pipeline.py --input .\input\datosengeneral.txt
python .\src\run_weka.py --arff .\output\datos_limpios.arff
```
