# Orientador académico: predicción de la nota de Bachillerato a partir de las notas de ESO

Código del proyecto de investigación *Desarrollo, entrenamiento y ajuste de una red neuronal artificial
para la predicción de resultados académicos de estudiantes del IES Ramón Arcas Meca*
(Miguel Rodríguez Sánchez; tutor: José Manuel Martínez Caro; curso 2025/26).

> **Es una estimación estadística, no una decisión.** El programa describe un perfil de notas y no
> recomienda ninguna modalidad. Consulta siempre al orientador del centro.

## Qué hace

- Lee las notas de los CSV del centro y construye una tabla con una fila por alumno.
- Calcula variables derivadas: perfil, medias, tendencia y dispersión.
- Predice la nota media de Bachillerato de cada modalidad (tecnológica y ciencias sociales) como
  diferencia respecto a una media de ESO ponderada por curso.
- Compara una red neuronal (MLP) con Ridge, Random Forest y otros modelos, entrenando con tres
  promociones y probando con la cuarta (validación por promoción).
- Calcula intervalos de predicción (método conformal dividido).
- Incluye una red neuronal multitarea en PyTorch y una evaluación anidada del ajuste de parámetros.

## Archivos

| Archivo | Función |
|---|---|
| `Proyecto de investigacion.py` | Programa principal: datos, modelos, validación, intervalos, predicción por asignatura e interfaz gráfica |
| `app_streamlit.py` | Aplicación web: el alumno introduce sus notas de ESO y obtiene la nota media estimada con su intervalo del 80 % |
| `red_neuronal.py` | Red neuronal multitarea de PyTorch y su comparación con los modelos clásicos |
| `optimizar_variables.py` | Evaluación anidada de 768 configuraciones del modelo |

Los cuatro archivos deben estar en la misma carpeta.

## Instalación

Necesitas Python 3.

```bash
git clone https://github.com/miguelrodrisa10-code/orientador-academico.git
cd orientador-academico
pip install -r requirements.txt
```

## Uso

Los datos no están en el repositorio. Copia los CSV de calificaciones en una carpeta `datos` dentro de
la del proyecto, o indica su ruta con `--datos`.

```bash
# Entrenar y evaluar los modelos (modo privado: el modelo guardado no contiene notas de alumnos)
python "Proyecto de investigacion.py" --datos datos --columna-grupo "Año" --privado

# Aplicación web
streamlit run app_streamlit.py

# Red neuronal de PyTorch (requiere: pip install torch matplotlib)
python red_neuronal.py --datos datos --columna-grupo "Año"

# Evaluación anidada del ajuste
python optimizar_variables.py --datos datos --columna-grupo "Año"
```

La ruta de los datos también puede darse con la variable de entorno `DATOS_BACHILLERATO`.
Se usa la semilla aleatoria 42, por lo que con los mismos datos y versiones los resultados se repiten.

## Formato de los datos

Cada fila de los CSV es la calificación final de un alumno en una asignatura. El programa usa las
columnas `Exp.` (identificador seudonimizado del alumno), `Año`, `Materia`, `Grupo`, `Nota` y
`Nota Recuperación.`.

## Datos y privacidad

Los datos pertenecen a menores de edad. **Ni los datos ni los modelos entrenados se publican**, y el
archivo `.gitignore` impide subir por error archivos `.csv`, `.xlsx` o `.joblib`. Los modelos entrenados
sin `--privado` pueden contener notas reales, porque la imputación por vecinos y la SVR guardan datos de
entrenamiento.

## Resultados principales

Con 449 alumnos (221 en la modalidad tecnológica y 242 en la de ciencias sociales) y validación por promoción:

- El error medio (MAE) fue de alrededor de un punto sobre 10, y el intervalo del 80 %, de unos ±1,5 puntos.
- La red neuronal no superó a Ridge ni a Random Forest, y los modelos mejoraron poco a una media ponderada de las notas de ESO.
- Ajustar los parámetros no mejoró el resultado al evaluarlo con promociones no usadas en el ajuste.
- El límite de precisión está en la información disponible, no en el algoritmo.

## Limitaciones

Datos de un solo centro y de cuatro promociones; solo se incluyen los alumnos con notas de ESO y de
Bachillerato; el modelo solo usa notas y supone que las promociones futuras se parecen a las pasadas.
