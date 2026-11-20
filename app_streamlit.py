"""
Interfaz web (Streamlit) del orientador académico.

Reutiliza todo el código de "Proyecto de investigacion.py" (datos, modelos, intervalos);
solo sustituye la ventana de Tkinter por una página web.

Instalación y ejecución (desde la carpeta donde están los dos archivos):
    pip install streamlit
    streamlit run app_streamlit.py

La primera vez no hay modelo: abre la barra lateral, pulsa «Entrenar» y espera unos minutos.
"""
import importlib.util
import math
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

AQUI = Path(__file__).resolve().parent
# Modelo propio de la web: se guarda cargando el script como módulo «orientador», así joblib
# puede volver a leerlo aquí. (Un .joblib creado ejecutando el script directamente no se puede cargar.)
RUTA_MODELO = AQUI / "modelos_streamlit.joblib"


def buscar_script_base():
    """Localiza el script principal en la misma carpeta, con o sin acento («investigacion» / «investigación»)."""
    encontrados = sorted(AQUI.glob("Proyecto de investig*.py"))
    if not encontrados:
        otros = ", ".join(p.name for p in sorted(AQUI.glob("*.py"))) or "ninguno"
        raise FileNotFoundError(
            "No encuentro el script principal («Proyecto de investigacion.py») en esta carpeta:\n"
            f"  {AQUI}\n"
            f"Archivos .py que hay aquí: {otros}\n"
            "Copia el script principal a esta carpeta.")
    return encontrados[0]


def _simular_tkinter_si_falta():
    """En un servidor sin pantalla Tkinter puede no existir; la web no lo necesita."""
    try:
        import tkinter  # noqa: F401
    except Exception:
        m = types.ModuleType("tkinter")
        m.ttk, m.messagebox = types.ModuleType("ttk"), types.ModuleType("messagebox")
        m.Tk = m.Canvas = object
        sys.modules.update({"tkinter": m, "tkinter.ttk": m.ttk, "tkinter.messagebox": m.messagebox})


@st.cache_resource(show_spinner=False)
def cargar_modulo():
    """Importa el script principal una sola vez (su nombre tiene espacios, por eso no se usa import)."""
    _simular_tkinter_si_falta()
    spec = importlib.util.spec_from_file_location("orientador", buscar_script_base())
    mod = importlib.util.module_from_spec(spec)
    sys.modules["orientador"] = mod
    spec.loader.exec_module(mod)
    return mod


@st.cache_resource(show_spinner="Cargando modelo...")
def cargar_paquete(ruta, marca_tiempo):
    """Lee el modelo guardado. `marca_tiempo` hace que se recargue si se reentrena."""
    mod = cargar_modulo()
    return mod.AplicacionPrediccion._cargar_paquete_valido(str(ruta))


def predecir(mod, cfg, notas):
    """Misma lógica que calcular_prediccion de la ventana Tkinter."""
    df = pd.DataFrame([notas], columns=cfg["columnas"])
    modelo = cfg["pipeline"]
    pred = float(np.clip(modelo.predict(df)[0], 0, 10))
    feats = modelo.caracteristicas(df).iloc[0]
    sesgo, pendiente = float(feats["Sesgo_Cognitivo"]), float(feats["Pendiente"])

    nivel = 80 if 80 in cfg["intervalos"] else max(cfg["intervalos"])
    radio = cfg["intervalos"][nivel]

    if sesgo > cfg["umbral_alto"]:
        perfil = "Sus notas de ESO son relativamente más fuertes en materias científico-técnicas."
    elif sesgo < cfg["umbral_bajo"]:
        perfil = "Sus notas de ESO son relativamente más fuertes en materias sociales y de letras."
    else:
        perfil = "Sus notas de ESO están equilibradas entre materias técnicas y sociales."

    if pendiente > mod.UMBRAL_TENDENCIA:
        tendencia = f"Tendencia ASCENDENTE (+{pendiente:.2f} puntos por curso)"
    elif pendiente < -mod.UMBRAL_TENDENCIA:
        tendencia = f"Tendencia DESCENDENTE ({pendiente:.2f} puntos por curso)"
    else:
        tendencia = "Tendencia ESTABLE entre cursos"

    return {"pred": pred, "nivel": nivel, "lo": max(0.0, pred - radio), "hi": min(10.0, pred + radio),
            "perfil": perfil, "tendencia": tendencia}


# ==========================================
# PÁGINA
# ==========================================
st.set_page_config(page_title="Orientador académico", page_icon="🎓", layout="centered")
mod = cargar_modulo()

st.title("🎓 Orientador académico")
st.caption("Estimación estadística de la nota media de Bachillerato a partir de las notas de ESO. "
           "No es una decisión: consulta siempre al orientador del centro.")

marca = RUTA_MODELO.stat().st_mtime if RUTA_MODELO.exists() else 0
paquete = cargar_paquete(RUTA_MODELO, marca)

# ---------- barra lateral: estado del modelo y entrenamiento ----------
with st.sidebar:
    st.header("Modelo")
    if paquete:
        st.success("Modelo cargado")
    else:
        st.warning("No hay un modelo válido. Entrénalo con el botón de abajo.")
    with st.expander("Entrenar / reentrenar", expanded=paquete is None):
        datos = st.text_input("Carpeta con los CSV",
                              value=os.environ.get("DATOS_BACHILLERATO", mod.DIRECTORIO_DATOS_DEFECTO))
        col_grupo = st.text_input("Columna de promoción (opcional)", value="Año")
        privado = st.checkbox("Modo privado (sin notas de alumnos dentro del modelo)", value=True)
        if st.button("Entrenar"):
            try:
                with st.spinner("Entrenando... puede tardar varios minutos (el progreso sale en la terminal)."):
                    mod.entrenar_y_guardar_modelos(datos, str(RUTA_MODELO), col_grupo or None, privado)
            except Exception as e:
                st.error(f"Error de entrenamiento: {e}")
            else:
                cargar_paquete.clear()
                st.rerun()

if paquete is None:
    st.info("Abre la barra lateral (flecha arriba a la izquierda) y entrena el modelo para empezar.")
    st.stop()

# ---------- formulario de notas ----------
modalidad = st.radio("Modalidad de Bachillerato a consultar",
                     ["Tecnológico / Científico", "Ciencias Sociales / Humanidades"], horizontal=True)
clave = "tecnologico" if modalidad.startswith("Tecnol") else "sociales"
cfg = paquete[clave]
columnas = cfg["columnas"]

with st.form(f"form_{clave}"):
    st.subheader("Notas del expediente de ESO")
    st.caption("Deja en blanco las que no tengas.")
    izq, der = st.columns(2)
    valores = {}
    for i, col in enumerate(columnas):
        valores[col] = (izq if i % 2 == 0 else der).number_input(
            mod.obtener_nombre_humano(col), min_value=0.0, max_value=10.0, value=None,
            step=0.1, format="%.1f", key=f"{clave}_{col}")
    enviado = st.form_submit_button("📊 Evaluar", type="primary")

# ---------- resultado ----------
if enviado:
    notas = {c: (np.nan if v is None else float(v)) for c, v in valores.items()}
    n_validas, total = sum(v is not None for v in valores.values()), len(columnas)
    minimo = max(3, math.ceil(total * mod.FRACCION_MIN_NOTAS_GUI))
    if n_validas < minimo:
        st.warning(f"Introduce al menos {minimo} notas (llevas {n_validas}) para que la estimación tenga sentido.")
    else:
        r = predecir(mod, cfg, notas)
        c1, c2 = st.columns(2)
        c1.metric("Nota media estimada", f"{r['pred']:.2f}")
        c2.metric(f"Intervalo del {r['nivel']} %", f"{r['lo']:.2f} – {r['hi']:.2f}")
        fiabilidad = "alta" if n_validas / total >= 0.6 else "media"
        st.write(f"**Fiabilidad según las notas introducidas** ({n_validas}/{total}): {fiabilidad}")
        st.info(f"📈 {r['tendencia']}\n\n{r['perfil']}")
        if cfg["mae"] >= cfg["mae_base"]:
            st.warning("Este modelo no mejora a la predicción trivial; úsalo con mucha cautela.")
        st.caption(f"Modelo: {cfg['modelo_nombre']} · entrenado con {cfg['n_alumnos']} alumnos · "
                   f"error medio {cfg['mae']:.2f} puntos. Describe el perfil de notas; "
                   "no indica qué modalidad le conviene.")
