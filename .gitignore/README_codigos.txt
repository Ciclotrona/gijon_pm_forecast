Red_AEMET.m
	código original en MATLAB (la red ANN-13) de Alfredo.

pm_models.py
	el código de los modelos (persistencia, ARX, gradient boosting, ANN-13 y ANN-20), la construcción de las entradas, la partición de los datos y las métricas.

notebook.ipynb: 
	contiene todas las celdas de la sesión en orden, con su salida, desde la limpieza de datos hasta las figuras incluidas las pruebas intermedias. Pesa unos 16 MB porque guarda las imágenes de las figuras.

master_hourly.pkl:
	 la tabla horaria limpia en UTC, de 2020 a 2026, con todas las estaciones, ya con el control de calidad aplicado.
	 se abre en Python con pd.read_pickle("master_hourly.pkl"). Es una tabla horaria en UTC con una columna por variable y estación, por ejemplo GIJ_T, RON_T, GIJ_MONTEVIL_PM10 o DT_GR. Ojo: en esta tabla ΔT sigue el signo antiguo (valle − montaña).

master_hourly_clean.xlsx 
	La tabla horaria de master_hourly.pkl en Excel. Tiene dos hojas:
	* Data: los 59 904 registros horarios en UTC, del 1 de enero de 2020 al 31 de octubre de 2026, con 81 variables por hora.
	* README: cómo se limpiaron los datos y qué es cada columna (estación, variable y unidades).

	Antes de usarla, a tener en cuenta:
	* Signo de ΔT: las columnas de ΔT (DT_GR, DT_SV, DT_GDc…) siguen el convenio antiguo, valle − montaña. Para usar el del artículo hay que cambiarles el signo.
	* Columnas dudosas: MT_PM10, MT_PM25, LA_PM10 y LA_PM25 vienen de vuestra hoja «organización datos». No sé con seguridad a qué estación corresponden y no se usaron en el artículo; las he marcado para comprobar.
	* DT_old no se debe usar: no cuadra con las temperaturas de las estaciones.