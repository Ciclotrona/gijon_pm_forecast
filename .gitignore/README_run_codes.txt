Paso a paso
===========================

1. Instala Python y las librerías, si no las tienes. Con Anaconda, abre Anaconda Prompt y escribe:
	pip install numpy pandas scikit-learn

Los resultados del artículo se obtuvieron con scikit-learn 1.9.1 y pandas 3.0.

2. Pon en una misma carpeta tres ficheros:
	* run_article1.py, 
	* pm_models.py, 
	* master_hourly.pkl, sustituye al que tenías, que es de antes de pasar los nodos a UTC.

3. Haz una prueba rápida, de un minuto más o menos. Abre una terminal en esa carpeta (en Spyder también vale) y ejecuta:
	python run_article1.py --rapido

Solo calcula Gijón PM2.5 a 1 y 6 h. Debe dar los mismos valores que la Tabla 2 para persistencia (5,81 y 8,05), ARX (5,10 y 6,26) y gradient boosting (4,97 y 5,93).

4. Lanza el cálculo completo:
	python run_article1.py

Tarda unos 20–40 minutos en un portátil normal; la mayor parte del tiempo son las redes, con tres semillas por caso.

5. Mira los resultados en la subcarpeta resultados/, que se crea sola:
	* tabla_resumen.csv: RMSE, R² y NSD por modelo y horizonte. Son las Tablas 2 y 3.
	* skill_vs_persistence.csv: la mejora frente a persistencia, con los datos de la figura de skill.
	* models_<caso>.csv: el detalle por semilla.
	* gijon_deva_vs_ronzon.csv: la comparación de Deva con Ronzón de la sección 4.4.


A tener en cuenta:
-----------------------

* Persistencia, ARX y gradient boosting salen exactamente iguales. Las redes pueden variar algo. En mi prueba, ANN-13 dio 5,08 en lugar de 5,10 a 1 h y ANN-20 dio 6,03 en lugar de 6,11 a 6 h. No es un error: cambia el orden de las operaciones según el ordenador y el número de núcleos que use. Al acumularse durante el entrenamiento, esas pequeñas diferencias numéricas mueven el resultado un 1–2 %.

* El notebook.ipynb no se puede ejecutar tal cual en tu ordenador. Es el registro de todo lo que se hizo, desde cómo se construyó master_hourly.pkl a partir de los ficheros originales, y lee las rutas de la nube. Sirve para consultar cómo se hizo cada paso, no para volver a ejecutarlo.

* Red_AEMET.m es la versión antigua en MATLAB de la red del congreso. No hace falta para nada de esto.



Registro de avance del script
-------------------------------

Tabla horaria: (59904, 81) 2020-01-01 00:00:00 → 2026-10-31 23:00:00
	Ha leído master_hourly.pkl sin problemas. La tabla tiene 59 904 filas, una por hora, y 81 columnas (variables de todas las estaciones), y va del 1 de enero de 2020 al 31 de octubre de 2026, en UTC.

Una línea por caso y horizonte, por ejemplo:

Gijon_PM10 GIJ_MONTEVIL_PM10 H 1 n_tr 25084 n_te 4907 35 s

	Gijon_PM10: es la etiqueta del caso y GIJ_MONTEVIL_PM10 la columna de PM que se predice.
	H 1: es el horizonte: predicción a 1 hora vista.
	n_tr 25084: son las horas de entrenamiento (enero de 2020 a octubre de 2024). Son las que usan las redes. ARX y gradient boosting usan además el año de validación.
	n_te 4907: son las horas del año de test (noviembre de 2025 a octubre de 2026) con las que se calculan los errores.
	35 s: es lo que tardó ese horizonte en entrenar y evaluar los cinco modelos, con las tres semillas de cada red.

La línea Gijon_PM10: 106 s da el tiempo total de ese caso.

Por qué n_te no es 8760 y cambia con H: Un año tiene 8760 horas, pero solo se usan las que tienen todas las variables de entrada y el valor a predecir. Si falta un dato en cualquiera de las estaciones (PM, meteorología del valle o de la montaña, radiación), esa hora se descarta. En Gijón se pierden más horas que en Santander porque hay más huecos, sobre todo en PM y en radiación. Además, el valor a predecir está H horas más adelante, así que cada horizonte pierde horas distintas.