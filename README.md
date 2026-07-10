# ExamenSoporte - Limpieza de datos y Weka

Proyecto para tomar un archivo `.txt` separado por `|`, asignarle encabezados, limpiar filas con valores nulos/vacios, exportar datos listos para Excel y Weka, y ejecutar clasificadores de Weka desde consola.

## Flujo principal

### Dashboard

Para trabajar con archivos nuevos desde una pantalla:

```powershell
python .\dashboard.py
```

Luego abre:

```text
http://127.0.0.1:8765
```

Desde ahi puedes subir el TXT, pegar encabezados, elegir variable objetivo, ejecutar limpieza y correr Weka.

### Consola

1. Poner el archivo crudo en `input/`.
2. Ejecutar el pipeline:

```powershell
python .\src\pipeline.py --input .\input\datosengeneral.txt
```

3. Revisar salidas:

- `output/datos_limpios.xlsx`
- `output/datos_limpios.csv`
- `output/datos_limpios.arff`
- `reports/reporte_limpieza.txt`
- `reports/reporte_columnas.csv`

4. Ejecutar Weka:

```powershell
python .\src\run_weka.py --arff .\output\datos_limpios.arff
```

Resultados:

- `reports/weka_ZeroR.txt`
- `reports/weka_J48.txt`
- `reports/weka_RandomForest.txt`
- `reports/resumen_modelos.csv`

## Encabezados separados

Si la ingeniera entrega los encabezados en otro `.txt`, pon un encabezado por linea y usa:

```powershell
python .\src\pipeline.py --input .\input\datos.txt --headers .\input\encabezados.txt
```

El proyecto normaliza los nombres para Weka, por ejemplo `estado civil` pasa a `estado_civil`.

Nota: el Excel y CSV conservan los datos limpios con sus columnas. En el ARFF, si existe `fecha_nacimiento`, se transforma a `edad_aprox` para mejorar la compatibilidad con clasificadores de Weka.

## Columna objetivo

Por defecto la clase objetivo es:

```text
variable_objetivo
```

Si cambia el nombre:

```powershell
python .\src\pipeline.py --input .\input\datos.txt --target nombre_de_la_clase
python .\src\run_weka.py --arff .\output\datos_limpios.arff --class-index last
```

## Algoritmos incluidos

Por defecto se ejecutan:

- ZeroR: linea base.
- J48: arbol de decision interpretable.
- RandomForest: conjunto de arboles, normalmente mas potente.

Puedes cambiar la lista:

```powershell
python .\src\run_weka.py --arff .\output\datos_limpios.arff --algorithms J48 RandomForest NaiveBayes
```
