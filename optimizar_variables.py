"""
Optimización de las variables de DISEÑO del orientador (no de los pesos de un modelo).

Qué optimiza (con Ridge, que es rápido y estable con pocos datos):
  * POTENCIA_PESO_CURSO : cuánto pesan los cursos altos en la media ponderada (0 = media simple).
  * FRACCION_MIN_COLUMNA: se descartan asignaturas con pocas notas (menos de ese % de alumnos).
  * Grupos de variables derivadas que se usan: perfil, medias, tendencia, dispersión.
  * alpha de Ridge.

Cómo evita engañarte: la evaluación es ANIDADA por promoción. Para cada promoción de prueba se
elige la mejor configuración usando SOLO las otras promociones, y se mide en la de prueba. Así se
ve cuánto mejora de verdad una configuración optimizada frente a la de por defecto, y no cuánto
mejora sobre los mismos datos con los que se eligió.

Uso (en la carpeta de "Proyecto de investigacion.py"):
    python optimizar_variables.py --datos "datos" --columna-grupo "Año"
"""
import argparse
import importlib.util
import itertools
import os
import sys
import time
import types
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

AQUI = Path(__file__).resolve().parent

POTENCIAS = [0, 1, 2, 3]
FRACCIONES = [0.10, 0.20, 0.35]
ALPHAS = [10, 30, 100, 300, 1000, 3000]
GRUPOS_DERIVADOS = ['perfil', 'medias', 'tendencia', 'dispersion']
DEFECTO = (2, 0.20, tuple(GRUPOS_DERIVADOS), 100)  # lo que usa hoy el script principal


def buscar_script_base(ruta=None):
    """Localiza el script principal en la misma carpeta, con o sin acento («investigacion» / «investigación»)."""
    if ruta:
        if not Path(ruta).exists():
            raise SystemExit(f"No existe el archivo indicado en --script-base: {ruta}")
        return Path(ruta)
    encontrados = sorted(AQUI.glob("Proyecto de investig*.py"))
    if not encontrados:
        otros = ", ".join(p.name for p in sorted(AQUI.glob("*.py"))) or "ninguno"
        raise SystemExit(
            "No encuentro el script principal («Proyecto de investigacion.py») en esta carpeta:\n"
            f"  {AQUI}\n"
            f"Archivos .py que hay aquí: {otros}\n"
            "Copia el script principal a esta carpeta o indica su ruta con --script-base \"ruta\\archivo.py\".")
    return encontrados[0]


def cargar_modulo_base(ruta=None):
    try:
        import tkinter  # noqa: F401
    except Exception:  # servidor sin pantalla: no hace falta Tkinter
        m = types.ModuleType("tkinter")
        m.ttk, m.messagebox = types.ModuleType("ttk"), types.ModuleType("messagebox")
        m.Tk = m.Canvas = object
        sys.modules.update({"tkinter": m, "tkinter.ttk": m.ttk, "tkinter.messagebox": m.messagebox})
    spec = importlib.util.spec_from_file_location("orientador", buscar_script_base(ruta))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["orientador"] = mod
    spec.loader.exec_module(mod)
    return mod


# ==========================================
# DATOS
# ==========================================
def preparar(mod, directorio, columna_grupo):
    df = mod.cargar_datos(directorio)
    tabla = mod.construir_tabla_alumnos(df)
    grupos = mod.extraer_grupos(df, columna_grupo)
    if grupos is None:
        raise SystemExit("Hace falta --columna-grupo (por ejemplo 'Año') para validar por promoción.")
    cols_eso = [c for c in tabla.columns if mod.RE_ESO.match(c)]
    cols_bach = [c for c in tabla.columns if mod.RE_BACH.match(c)]
    objetivos = {
        'tecnologico': [c for c in cols_bach if mod.codigo_materia(c) in mod.OBJETIVO_TECNOLOGICO],
        'sociales': [c for c in cols_bach if mod.codigo_materia(c) in mod.OBJETIVO_SOCIAL],
    }
    out = {}
    for nombre, cols_obj in objetivos.items():
        sub = tabla.dropna(subset=cols_obj, how='all')
        y = sub[cols_obj].mean(axis=1)
        X = sub[cols_eso]
        filas = X.notna().any(axis=1)                      # filas fijas para comparar configuraciones
        X, y = X[filas], y[filas]
        g = grupos.reindex(X.index)
        if g.isna().any():
            raise SystemExit("Hay alumnos sin promoción en la columna de grupo.")
        out[nombre] = (X, y.values.astype(float), g.values)
    return out


def caracteristicas_por_config(mod, X):
    """Matriz completa de variables (con NaN) para cada (potencia, fracción)."""
    cache = {}
    for frac in FRACCIONES:
        Xf = X.dropna(axis=1, thresh=max(1, int(len(X) * frac)))
        cols = list(Xf.columns)
        nombres = mod.nombres_features(cols)
        idx = {n: i for i, n in enumerate(nombres)}
        grupos_idx = {
            'notas': [idx[c] for c in cols],
            'perfil': [idx[n] for n in ('Perfil_Tecnico', 'Perfil_Social', 'Sesgo_Cognitivo')],
            'medias': [idx[n] for n in nombres if n in ('Media_Global', 'Media_Ponderada') or n.startswith('Media_E')],
            'tendencia': [idx[n] for n in ('Tendencia', 'Pendiente', 'Ultimo_Curso')],
            'dispersion': [idx[n] for n in ('Desviacion', 'Minimo')],
        }
        for pot in POTENCIAS:
            mod.POTENCIA_PESO_CURSO = pot
            F = mod.IngenieriaCaracteristicas(cols).transform(Xf.values.astype(float))
            base = mod.base_ponderada(Xf.values.astype(float), cols)
            cache[(pot, frac)] = (F, base, grupos_idx)
    mod.POTENCIA_PESO_CURSO = 2
    return cache


def ajustar_predecir(F, base, y, tr, te, columnas, alpha):
    """Mismo recorrido que el pipeline: imputar con mediana (solo train) -> escalar -> Ridge sobre y - base."""
    A, B = F[tr][:, columnas], F[te][:, columnas]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(A, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    A, B = np.where(np.isnan(A), med, A), np.where(np.isnan(B), med, B)
    mu, sd = A.mean(axis=0), A.std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    modelo = Ridge(alpha=alpha).fit((A - mu) / sd, y[tr] - base[tr])
    return np.clip(base[te] + modelo.predict((B - mu) / sd), 0, 10)


def columnas_config(grupos_idx, subset):
    cols = list(grupos_idx['notas'])
    for g in subset:
        cols += grupos_idx[g]
    return sorted(cols)


def todas_las_configs(solo_alpha=False):
    if solo_alpha:  # una sola decisión: más fiable con tan pocos alumnos
        return [DEFECTO[:3] + (a,) for a in ALPHAS]
    subsets = [tuple(g for g in GRUPOS_DERIVADOS if g in s)
               for r in range(len(GRUPOS_DERIVADOS) + 1) for s in itertools.combinations(GRUPOS_DERIVADOS, r)]
    return [(p, f, s, a) for p in POTENCIAS for f in FRACCIONES for s in subsets for a in ALPHAS]


def mae_config(cache, y, grupos, config, promos_train_pool, promos_test):
    """MAE medio al dejar fuera cada promoción de `promos_test`, entrenando con las de `promos_train_pool` restantes."""
    pot, frac, subset, alpha = config
    F, base, gi = cache[(pot, frac)]
    cols = columnas_config(gi, subset)
    errs = []
    for h in promos_test:
        tr = np.where(np.isin(grupos, [p for p in promos_train_pool if p != h]))[0]
        te = np.where(grupos == h)[0]
        errs.append(np.mean(np.abs(y[te] - ajustar_predecir(F, base, y, tr, te, cols, alpha))))
    return float(np.mean(errs))


def describir(c):
    return f"potencia={c[0]}, frac_min={c[1]:.2f}, variables={'+'.join(c[2]) or 'solo notas'}, alpha={c[3]}"


def ic_diferencia(a, b, rng, n=2000):
    d = a - b
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ==========================================
# OPTIMIZACIÓN POR MODALIDAD
# ==========================================
def optimizar(mod, nombre, X, y, grupos, semilla, solo_alpha=False):
    promos = sorted(set(grupos))
    print(f"\n{'=' * 70}\n {nombre.upper()}  ({len(y)} alumnos; promociones: {promos})\n{'=' * 70}")
    cache = caracteristicas_por_config(mod, X)
    configs = todas_las_configs(solo_alpha)
    print(f"Configuraciones probadas: {len(configs)}")

    # 1) Panorama no anidado (solo descriptivo: optimista si se usa para elegir)
    t0 = time.time()
    todas = {c: mae_config(cache, y, grupos, c, promos, promos) for c in configs}
    mejor_global = min(todas, key=todas.get)
    print(f"\nPor defecto  : MAE {todas[DEFECTO]:.3f}  ({describir(DEFECTO)})")
    print(f"Mejor global : MAE {todas[mejor_global]:.3f}  ({describir(mejor_global)})  [optimista: elegida con estos mismos datos]")
    print(f"(búsqueda completa en {time.time() - t0:.0f} s)")

    # 2) Efecto de cada decisión, cambiando solo esa y dejando el resto por defecto
    print("\nEfecto de cada decisión (resto por defecto), MAE:")
    if not solo_alpha:
        print("  potencia del peso por curso: " + ", ".join(f"{p}: {todas[(p,) + DEFECTO[1:]]:.3f}" for p in POTENCIAS))
        print("  fracción mínima de columna : " + ", ".join(f"{f:.2f}: {todas[(DEFECTO[0], f) + DEFECTO[2:]]:.3f}" for f in FRACCIONES))
    print("  alpha de Ridge             : " + ", ".join(f"{a}: {todas[DEFECTO[:3] + (a,)]:.3f}" for a in ALPHAS))
    if not solo_alpha:
        print("  quitar un grupo de variables (empeora si sube respecto al valor por defecto):")
        for g in GRUPOS_DERIVADOS:
            sin = tuple(x for x in GRUPOS_DERIVADOS if x != g)
            print(f"     sin {g:11s}: {todas[(DEFECTO[0], DEFECTO[1], sin, DEFECTO[3])]:.3f}")
        print(f"     solo notas      : {todas[(DEFECTO[0], DEFECTO[1], (), DEFECTO[3])]:.3f}")

    # 3) Evaluación ANIDADA: elegir con las otras promociones, medir en la de prueba
    print("\nEvaluación anidada (honesta):")
    pred_def, pred_opt, elegidas = np.full(len(y), np.nan), np.full(len(y), np.nan), []
    for g in promos:
        resto = [p for p in promos if p != g]
        mejor = min(configs, key=lambda c: mae_config(cache, y, grupos, c, resto, resto))
        elegidas.append(mejor)
        tr, te = np.where(grupos != g)[0], np.where(grupos == g)[0]
        for destino, cfg in ((pred_def, DEFECTO), (pred_opt, mejor)):
            F, base, gi = cache[(cfg[0], cfg[1])]
            destino[te] = ajustar_predecir(F, base, y, tr, te, columnas_config(gi, cfg[2]), cfg[3])
        print(f"   promoción {g} fuera -> eligió: {describir(mejor)}")
    e_def, e_opt = np.abs(y - pred_def), np.abs(y - pred_opt)
    por_promo = lambda e: np.mean([e[grupos == g].mean() for g in promos])
    d, lo, hi = ic_diferencia(e_opt, e_def, np.random.default_rng(semilla))
    veredicto = "MEJORA real" if hi < 0 else ("EMPEORA" if lo > 0 else "sin diferencia clara")
    print(f"\n   MAE por defecto   : {por_promo(e_def):.3f}")
    print(f"   MAE optimizado    : {por_promo(e_opt):.3f}")
    print(f"   Diferencia (opt - defecto): {d:+.3f}  IC 95 % [{lo:+.3f}, {hi:+.3f}]  -> {veredicto}")

    # 4) Qué decisiones se repiten (estabilidad = señal real, no ruido)
    print("\n   Estabilidad de las elecciones en las promociones de prueba:")
    for i, etiqueta in enumerate(("potencia", "frac_min", "variables", "alpha")):
        vals = [c[i] for c in elegidas]
        res = {str(v if i != 2 else ('+'.join(v) or 'solo notas')): vals.count(v) for v in set(vals)}
        print(f"     {etiqueta:9s}: " + ", ".join(f"{k} ({n}/{len(promos)})" for k, n in sorted(res.items(), key=lambda t: -t[1])))
    return {'defecto': por_promo(e_def), 'optimizado': por_promo(e_opt), 'dif': d, 'ic': (lo, hi),
            'mejor_global': mejor_global}


def main():
    ap = argparse.ArgumentParser(description="Optimización anidada de las variables de diseño")
    ap.add_argument("--datos", default=None)
    ap.add_argument("--columna-grupo", default="Año")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--script-base", default=None, help="Ruta del script principal si no está en esta carpeta")
    ap.add_argument("--solo-alpha", action="store_true", help="Optimiza únicamente alpha de Ridge (más fiable con pocos datos)")
    args = ap.parse_args()

    mod = cargar_modulo_base(args.script_base)
    directorio = args.datos or os.environ.get("DATOS_BACHILLERATO", mod.DIRECTORIO_DATOS_DEFECTO)
    datos = preparar(mod, directorio, args.columna_grupo)
    res = {n: optimizar(mod, n, *d, args.semilla, args.solo_alpha) for n, d in datos.items()}

    print(f"\n{'=' * 70}\n CONCLUSIÓN\n{'=' * 70}")
    for n, r in res.items():
        lo, hi = r['ic']
        if hi < 0:
            print(f"{n}: la optimización MEJORA ({r['dif']:+.3f}, IC [{lo:+.3f}, {hi:+.3f}]). Aplica la configuración que más se repite arriba.")
        elif lo > 0:
            print(f"{n}: la optimización EMPEORA ({r['dif']:+.3f}, IC [{lo:+.3f}, {hi:+.3f}]): elegir con tan pocos datos "
                  "sobreajusta la selección. Deja los valores por defecto.")
        else:
            print(f"{n}: la diferencia ({r['dif']:+.3f}, IC [{lo:+.3f}, {hi:+.3f}]) no es distinguible del ruido. "
                  "Deja los valores por defecto y justifica en la memoria que se probó.")

if __name__ == "__main__":
    main()
