"""
Red neuronal artificial (PyTorch) para el orientador académico.

Complementa a "Proyecto de investigacion.py" reutilizando su carga de datos, su validación
(por promoción o aleatoria) y sus modelos clásicos como referencia. Qué aporta:

  1. Red construida y entrenada a mano en PyTorch (arquitectura, pérdida y bucle propios),
     con curvas de aprendizaje (train vs. validación por época).
  2. Datos faltantes tratados DENTRO de la red: cada asignatura entra como (nota, ¿existe?).
     Además, durante el entrenamiento se ocultan al azar notas reales (p_ocultar) para que la
     red sea robusta a expedientes incompletos.
  3. Multi-tarea: un tronco común y dos cabezas (tecnológico, sociales) con pérdida enmascarada:
     cada alumno cuenta solo en las cabezas de las que hay nota.
  4. Conexión residual: salida = media ponderada de ESO + red(x). La red solo aprende el ajuste.
  5. Regularización: Dropout, LayerNorm, weight decay (AdamW), pérdida Huber y parada temprana
     con un conjunto de validación propio.
  6. Incertidumbre: ensemble de redes (el desacuerdo entre miembros es una señal de duda) más
     intervalos conformales calibrados con predicciones out-of-fold.
  7. Explicabilidad: importancia de cada asignatura por ocultación en validación.

Y, sobre todo, la compara con el MISMO protocolo contra la media ponderada, Ridge, Random Forest
y una red independiente por modalidad (para medir si el enfoque multi-tarea ayuda de verdad).

Uso:
    python red_neuronal.py --columna-grupo "Año"
    python red_neuronal.py --datos "ruta\\csv" --columna-grupo "Año" --miembros 5
    python red_neuronal.py --rapido                      # prueba rápida (menos miembros y épocas)

Requiere: pip install torch  (más pandas, scikit-learn y joblib, que ya usa el proyecto).
"""
import argparse
import importlib.util
import os
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

AQUI = Path(__file__).resolve().parent
TAREAS = ['tecnologico', 'sociales']
VERSION_RED = 1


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
    """Importa el script principal (su nombre tiene espacios, por eso no se usa `import`)."""
    spec = importlib.util.spec_from_file_location("orientador", buscar_script_base(ruta))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["orientador"] = mod
    spec.loader.exec_module(mod)
    return mod


# ==========================================
# CONFIGURACIÓN
# ==========================================
@dataclass
class Config:
    ocultas: tuple = (64, 32)
    dropout: float = 0.2
    lr: float = 3e-3
    weight_decay: float = 1e-2
    batch: int = 32
    epocas: int = 300
    paciencia: int = 30
    fraccion_val: float = 0.15   # parte del entrenamiento reservada para la parada temprana
    p_ocultar: float = 0.10      # prob. de ocultar cada nota real durante el entrenamiento
    miembros: int = 5            # redes del ensemble


# ==========================================
# PREPROCESADO: notas con huecos -> (valor, máscara) + base
# ==========================================
class Preprocesador:
    """Estandariza cada asignatura con las notas reales del entrenamiento y construye la entrada.

    Entrada de la red = [notas estandarizadas (0 si faltan), máscara de presencia, base centrada].
    """

    def __init__(self, columnas, base_fn):
        self.columnas = list(columnas)
        self.base_fn = base_fn  # (X, columnas) -> media ponderada de ESO
        self.mu = None
        self.sd = None

    def ajustar(self, X):
        X = np.asarray(X, dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu, sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
        self.mu = np.where(np.isnan(mu), 0.0, mu)
        self.sd = np.where(np.isnan(sd) | (sd < 1e-6), 1.0, sd)
        return self

    def transformar(self, X):
        X = np.asarray(X, dtype=float)
        m = ~np.isnan(X)
        z = np.where(m, (X - self.mu) / self.sd, 0.0)
        base = self.base_fn(X, self.columnas)
        entrada = np.hstack([z, m.astype(float), ((base - 6.0) / 2.0)[:, None]])
        return entrada.astype(np.float32), base.astype(np.float32)


def ocultar_notas(X, p, rng):
    """Aumento de datos: oculta al azar notas reales (nunca deja a un alumno sin ninguna)."""
    if p <= 0:
        return X
    obs = ~np.isnan(X)
    ocultar = obs & (rng.random(X.shape) < p)
    ocultar[(obs & ~ocultar).sum(axis=1) == 0] = False
    Xa = X.copy()
    Xa[ocultar] = np.nan
    return Xa


# ==========================================
# LA RED
# ==========================================
class RedOrientadora(nn.Module):
    """Tronco común (Linear -> LayerNorm -> GELU -> Dropout) y una cabeza por tarea."""

    def __init__(self, n_entrada, n_tareas, ocultas=(64, 32), dropout=0.2):
        super().__init__()
        capas, d = [], n_entrada
        for h in ocultas:
            capas += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout)]
            d = h
        self.tronco = nn.Sequential(*capas)
        self.cabezas = nn.ModuleList([nn.Linear(d, 1) for _ in range(n_tareas)])

    def forward(self, x):
        z = self.tronco(x)
        return torch.cat([c(z) for c in self.cabezas], dim=1)  # (n, n_tareas): ajuste sobre la base


def perdida_enmascarada(pred, y, mascara):
    """Huber solo donde hay nota objetivo (cada alumno cuenta en las cabezas que le corresponden)."""
    l = nn.functional.smooth_l1_loss(pred, y, reduction='none')
    return (l * mascara).sum() / mascara.sum().clamp(min=1.0)


def _entrenar_miembro(X, Y, pre, cfg, semilla):
    """Entrena UNA red con parada temprana. Devuelve (red, historial de pérdidas)."""
    rng = np.random.default_rng(semilla)
    torch.manual_seed(semilla)
    n, t = Y.shape
    M = (~np.isnan(Y)).astype(np.float32)
    Y0 = np.nan_to_num(Y).astype(np.float32)

    idx = rng.permutation(n)
    n_val = max(2, int(round(n * cfg.fraccion_val)))
    va, tr = idx[:n_val], idx[n_val:]

    red = RedOrientadora(2 * X.shape[1] + 1, t, cfg.ocultas, cfg.dropout)
    opt = torch.optim.AdamW(red.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    inp_va, base_va = pre.transformar(X[va])
    inp_va, base_va = torch.from_numpy(inp_va), torch.from_numpy(base_va)[:, None]
    y_va, m_va = torch.from_numpy(Y0[va]), torch.from_numpy(M[va])
    y_tr, m_tr = torch.from_numpy(Y0[tr]), torch.from_numpy(M[tr])

    mejor, mejor_estado, sin_mejora = np.inf, None, 0
    hist = {'train': [], 'val': []}
    for _ in range(cfg.epocas):
        red.train()
        inp, base = pre.transformar(ocultar_notas(X[tr], cfg.p_ocultar, rng))
        inp, base = torch.from_numpy(inp), torch.from_numpy(base)[:, None]
        orden = torch.from_numpy(rng.permutation(len(tr)))
        total = 0.0
        for i in range(0, len(tr), cfg.batch):
            b = orden[i:i + cfg.batch]
            perdida = perdida_enmascarada(base[b] + red(inp[b]), y_tr[b], m_tr[b])
            opt.zero_grad()
            perdida.backward()
            opt.step()
            total += perdida.item() * len(b)
        red.eval()
        with torch.no_grad():
            lv = perdida_enmascarada(base_va + red(inp_va), y_va, m_va).item()
        hist['train'].append(total / len(tr))
        hist['val'].append(lv)
        if lv < mejor - 1e-4:
            mejor, sin_mejora = lv, 0
            mejor_estado = {k: v.detach().clone() for k, v in red.state_dict().items()}
        else:
            sin_mejora += 1
            if sin_mejora >= cfg.paciencia:
                break
    red.load_state_dict(mejor_estado)
    red.eval()
    return red, hist


# ==========================================
# ENSEMBLE (incertidumbre) Y PERSISTENCIA
# ==========================================
class EnsembleRed:
    """Varias redes con semillas y particiones de validación distintas. La media es la
    predicción y la desviación entre miembros es una medida de desacuerdo/incertidumbre."""

    def __init__(self, columnas, pre, redes, cfg, tareas, historiales=None):
        self.columnas, self.pre, self.redes = list(columnas), pre, redes
        self.cfg, self.tareas, self.historiales = cfg, list(tareas), historiales or []

    def predecir(self, X):
        inp, base = self.pre.transformar(np.asarray(X, dtype=float))
        inp = torch.from_numpy(inp)
        with torch.no_grad():
            P = np.stack([base[:, None] + r(inp).numpy() for r in self.redes])  # (k, n, t)
        return np.clip(P.mean(axis=0), 0, 10), P.std(axis=0)

    def a_paquete(self):
        cfg = asdict(self.cfg)
        cfg['ocultas'] = list(cfg['ocultas'])
        return {'columnas': self.columnas, 'tareas': self.tareas, 'cfg': cfg,
                'mu': self.pre.mu.tolist(), 'sd': self.pre.sd.tolist(),
                'estados': [r.state_dict() for r in self.redes]}

    @classmethod
    def desde_paquete(cls, p, base_fn):
        cfg = Config(**{**p['cfg'], 'ocultas': tuple(p['cfg']['ocultas'])})
        pre = Preprocesador(p['columnas'], base_fn)
        pre.mu, pre.sd = np.array(p['mu']), np.array(p['sd'])
        redes = []
        for estado in p['estados']:
            r = RedOrientadora(2 * len(p['columnas']) + 1, len(p['tareas']), cfg.ocultas, cfg.dropout)
            r.load_state_dict(estado)
            r.eval()
            redes.append(r)
        return cls(p['columnas'], pre, redes, cfg, p['tareas'])


class RedesIndependientes:
    """Referencia para medir el beneficio del multi-tarea: un ensemble por tarea, sin compartir nada."""

    def __init__(self, ensembles):
        self.ensembles = ensembles

    def predecir(self, X):
        out = [e.predecir(X) for e in self.ensembles]
        return np.hstack([o[0] for o in out]), np.hstack([o[1] for o in out])


def entrenar_ensemble(X, Y, columnas, cfg, semilla, tareas, base_fn):
    pre = Preprocesador(columnas, base_fn).ajustar(X)
    redes, hists = [], []
    for k in range(cfg.miembros):
        r, h = _entrenar_miembro(X, Y, pre, cfg, semilla * 1000 + k)
        redes.append(r)
        hists.append(h)
    return EnsembleRed(columnas, pre, redes, cfg, tareas, hists)


def entrenar_independientes(X, Y, columnas, cfg, semilla, tareas, base_fn):
    ens = []
    for j, tarea in enumerate(tareas):
        ok = ~np.isnan(Y[:, j])
        ens.append(entrenar_ensemble(X[ok], Y[ok][:, [j]], columnas, cfg, semilla + j, [tarea], base_fn))
    return RedesIndependientes(ens)


# ==========================================
# DATOS
# ==========================================
def preparar_datos(mod, directorio, columna_grupo):
    """Una fila por alumno: notas de ESO (X) y nota media de cada modalidad (Y, NaN si no la cursó)."""
    df = mod.cargar_datos(directorio)
    tabla = mod.construir_tabla_alumnos(df)
    grupos = mod.extraer_grupos(df, columna_grupo)
    cols_eso = [c for c in tabla.columns if mod.RE_ESO.match(c)]
    cols_bach = [c for c in tabla.columns if mod.RE_BACH.match(c)]
    objetivos = {
        'tecnologico': [c for c in cols_bach if mod.codigo_materia(c) in mod.OBJETIVO_TECNOLOGICO],
        'sociales': [c for c in cols_bach if mod.codigo_materia(c) in mod.OBJETIVO_SOCIAL],
    }
    Y = pd.DataFrame({t: (tabla[c].mean(axis=1) if c else np.nan) for t, c in objetivos.items()},
                     index=tabla.index)
    valido = Y.notna().any(axis=1) & tabla[cols_eso].notna().any(axis=1)
    X, Y = tabla.loc[valido, cols_eso], Y[valido]
    X = X.dropna(axis=1, thresh=max(1, int(len(X) * mod.FRACCION_MIN_COLUMNA)))
    ok = X.notna().any(axis=1)
    X, Y = X[ok], Y[ok]
    g = None
    if grupos is not None:
        g = grupos.reindex(X.index)
        if g.isna().any():
            raise ValueError("Hay alumnos sin valor en la columna de grupo.")
        g = g.values
    print(f"Alumnos: {len(X)} | con tecnológico: {int(Y['tecnologico'].notna().sum())}, "
          f"con sociales: {int(Y['sociales'].notna().sum())}, con ambas: {int(Y.notna().all(axis=1).sum())} "
          f"| asignaturas de ESO: {X.shape[1]}")
    return X, Y, g


# ==========================================
# EVALUACIÓN (mismo protocolo para todos los modelos)
# ==========================================
def _mae(y, p):
    return float(np.mean(np.abs(y - p)))


def ic_diferencia(err_a, err_b, rng, n_boot=2000):
    """IC 95 % (bootstrap pareado por alumno) de mean(err_a) - mean(err_b)."""
    d = err_a - err_b
    medias = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return float(d.mean()), float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))


def evaluar(mod, X, Y, grupos, cfg, semilla):
    cols = list(X.columns)
    Xv, Yv = X.values.astype(float), Y.values.astype(float)
    n, t = Yv.shape
    cv, desc = mod.crear_validacion(None if grupos is None else pd.Series(grupos))
    base_fn = mod.base_ponderada
    mediana = lambda: SimpleImputer(strategy='median', keep_empty_features=True)

    nombres = ['Media ponderada de ESO', 'Media ponderada + sesgo medio', 'Ridge', 'Random Forest',
               'Red independiente (1 por modalidad)', 'Red multi-tarea']
    sk = {'Ridge': lambda: Ridge(alpha=100),
          'Random Forest': lambda: RandomForestRegressor(n_estimators=200, random_state=semilla)}
    oof = {k: np.full((n, t), np.nan) for k in nombres}
    folds, delta = [], np.zeros((len(cols), t))

    print(f"\nValidación: {desc}\n")
    for f, (tr, te) in enumerate(cv.split(Xv, groups=grupos), 1):
        t0 = time.time()
        folds.append(te)
        base_tr, base_te = base_fn(Xv[tr], cols), base_fn(Xv[te], cols)
        oof['Media ponderada de ESO'][te] = base_te[:, None]
        for j in range(t):  # referencia exigente: media ponderada + corrección media aprendida en train
            ok_tr = ~np.isnan(Yv[tr, j])
            oof['Media ponderada + sesgo medio'][te, j] = base_te + np.mean(Yv[tr][ok_tr, j] - base_tr[ok_tr])
        for j in range(t):
            r = tr[~np.isnan(Yv[tr, j])]
            for nombre, mk in sk.items():
                m = mod.PredictorConTendencia(mod.crear_pipeline(mk(), cols, mediana()), cols)
                m.fit(pd.DataFrame(Xv[r], columns=cols), Yv[r, j])
                oof[nombre][te, j] = m.predict(pd.DataFrame(Xv[te], columns=cols))

        ind = entrenar_independientes(Xv[tr], Yv[tr], cols, cfg, semilla + f, TAREAS, base_fn)
        oof['Red independiente (1 por modalidad)'][te] = ind.predecir(Xv[te])[0]
        multi = entrenar_ensemble(Xv[tr], Yv[tr], cols, cfg, semilla + f, TAREAS, base_fn)
        pred, _ = multi.predecir(Xv[te])
        oof['Red multi-tarea'][te] = pred

        # Importancia por ocultación: cuánto empeora el MAE al ocultar cada asignatura.
        for c in range(len(cols)):
            Xh = Xv[te].copy()
            Xh[:, c] = np.nan
            ph, _ = multi.predecir(Xh)
            for j in range(t):
                ok = ~np.isnan(Yv[te, j])
                delta[c, j] += _mae(Yv[te][ok, j], ph[ok, j]) - _mae(Yv[te][ok, j], pred[ok, j])
        print(f"   fold {f}/{cv.get_n_splits(Xv, groups=grupos)} listo ({time.time() - t0:.0f} s)", flush=True)
    delta /= len(folds)
    for k in nombres:
        oof[k] = np.clip(oof[k], 0, 10)

    resumen = {}
    for j, tarea in enumerate(TAREAS):
        ok = ~np.isnan(Yv[:, j])
        print(f"\n{'=' * 64}\n {tarea.upper()}  ({int(ok.sum())} alumnos)\n{'=' * 64}")
        resumen[tarea] = {}
        for k in nombres:
            maes, r2s = [], []
            for te in folds:
                s = te[ok[te]]
                if len(s) >= 2:
                    maes.append(_mae(Yv[s, j], oof[k][s, j]))
                    r2s.append(r2_score(Yv[s, j], oof[k][s, j]))
            resumen[tarea][k] = (float(np.mean(maes)), float(np.std(maes)), float(np.mean(r2s)))
            print(f" {k:38s} MAE {np.mean(maes):.3f} ± {np.std(maes):.3f} | R² {np.mean(r2s):.3f}")

        rng = np.random.default_rng(semilla)
        err = {k: np.abs(Yv[ok, j] - oof[k][ok, j]) for k in nombres}
        print("\n Diferencia de MAE (negativo = la red multi-tarea es mejor), IC 95 % bootstrap:")
        for ref in ('Media ponderada + sesgo medio', 'Ridge', 'Random Forest', 'Red independiente (1 por modalidad)'):
            d, lo, hi = ic_diferencia(err['Red multi-tarea'], err[ref], rng)
            veredicto = "mejora" if hi < 0 else ("empeora" if lo > 0 else "sin diferencia clara")
            print(f"   vs {ref:36s} {d:+.3f}  [{lo:+.3f}, {hi:+.3f}]  -> {veredicto}")

        orden = np.argsort(-delta[:, j])[:8]
        print("\n Asignaturas más influyentes (aumento de MAE al ocultarlas):")
        for c in orden:
            print(f"   {mod.obtener_nombre_humano(cols[c]):48s} +{delta[c, j]:.3f}")

    intervalos = {}
    for j, tarea in enumerate(TAREAS):
        ok = ~np.isnan(Yv[:, j])
        res = np.abs(Yv[ok, j] - oof['Red multi-tarea'][ok, j])
        q = mod.cuantiles_conformal(res, mod.NIVELES_INTERVALO)
        intervalos[tarea] = {int(round(k * 100)): float(v) for k, v in q.items()}
        print(f"\n Intervalos conformales ({tarea}): " +
              ", ".join(f"{k}% -> ±{v:.2f}" for k, v in intervalos[tarea].items()))
    return resumen, intervalos


# ==========================================
# CURVAS DE APRENDIZAJE
# ==========================================
def guardar_curvas(ens, ruta):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib no está instalado; se omiten las curvas de aprendizaje.")
        return
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, h in enumerate(ens.historiales):
        ax.plot(h['train'], color="#3b6fb6", alpha=0.55, lw=1, label="entrenamiento" if i == 0 else None)
        ax.plot(h['val'], color="#d9534f", alpha=0.55, lw=1, label="validación" if i == 0 else None)
        ax.axvline(int(np.argmin(h['val'])), color="#d9534f", alpha=0.15, lw=1)
    ax.set_xlabel("época")
    ax.set_ylabel("pérdida Huber")
    ax.set_title("Curvas de aprendizaje de cada red del ensemble\n(líneas verticales: época elegida por parada temprana)",
                 fontsize=10)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ruta, dpi=140)
    plt.close(fig)
    print(f"Curvas de aprendizaje guardadas en {ruta}")


# ==========================================
# INFERENCIA
# ==========================================
def guardar_red(ens, intervalos, resumen, ruta):
    torch.save({'version': VERSION_RED, 'ensemble': ens.a_paquete(),
                'intervalos': intervalos, 'metricas': resumen}, ruta)


def cargar_red(ruta, base_fn):
    """Devuelve (EnsembleRed, intervalos, métricas). `base_fn` = orientador.base_ponderada."""
    p = torch.load(ruta, weights_only=True)
    if p.get('version') != VERSION_RED:
        raise ValueError("Modelo de una versión distinta; reentrena.")
    return EnsembleRed.desde_paquete(p['ensemble'], base_fn), p['intervalos'], p['metricas']


def predecir_alumno(ens, intervalos, notas, nivel=80):
    """`notas`: dict {'E3_MAT': 7.5, ...}; las asignaturas que falten se tratan como no cursadas.
    Devuelve, por modalidad: nota estimada, intervalo y desacuerdo entre las redes del ensemble."""
    X = np.array([[notas.get(c, np.nan) for c in ens.columnas]], dtype=float)
    media, std = ens.predecir(X)
    out = {}
    for j, tarea in enumerate(ens.tareas):
        r = intervalos[tarea][nivel]
        out[tarea] = {'nota': float(media[0, j]),
                      f'intervalo_{nivel}': (max(0.0, float(media[0, j] - r)), min(10.0, float(media[0, j] + r))),
                      'desacuerdo_redes': float(std[0, j])}
    return out


# ==========================================
# EJECUCIÓN
# ==========================================
def main():
    ap = argparse.ArgumentParser(description="Red neuronal multi-tarea (PyTorch) para el orientador")
    ap.add_argument("--datos", default=None, help="Carpeta con los CSV (por defecto, la del script principal)")
    ap.add_argument("--columna-grupo", default=None, help="Columna con el año/promoción, para validar por promoción")
    ap.add_argument("--salida", default=str(AQUI / "red_bachillerato.pt"))
    ap.add_argument("--miembros", type=int, default=Config.miembros)
    ap.add_argument("--epocas", type=int, default=Config.epocas)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--script-base", default=None, help="Ruta del script principal si no está en esta carpeta")
    ap.add_argument("--rapido", action="store_true", help="Prueba rápida: 3 redes y 120 épocas")
    ap.add_argument("--ocultas", default=",".join(map(str, Config.ocultas)),
                    help="Neuronas por capa oculta, separadas por comas (p. ej. 32,16)")
    ap.add_argument("--dropout", type=float, default=Config.dropout)
    ap.add_argument("--weight-decay", type=float, default=Config.weight_decay)
    ap.add_argument("--lr", type=float, default=Config.lr)
    ap.add_argument("--p-ocultar", type=float, default=Config.p_ocultar,
                    help="Probabilidad de ocultar cada nota real durante el entrenamiento")
    args = ap.parse_args()

    mod = cargar_modulo_base(args.script_base)
    directorio = args.datos or os.environ.get("DATOS_BACHILLERATO", mod.DIRECTORIO_DATOS_DEFECTO)
    cfg = Config(ocultas=tuple(int(h) for h in args.ocultas.split(",")), dropout=args.dropout,
                 weight_decay=args.weight_decay, lr=args.lr, p_ocultar=args.p_ocultar,
                 miembros=3 if args.rapido else args.miembros, epocas=120 if args.rapido else args.epocas)
    print(f"Configuración: {cfg}\n")

    X, Y, grupos = preparar_datos(mod, directorio, args.columna_grupo)
    resumen, intervalos = evaluar(mod, X, Y, grupos, cfg, args.semilla)

    print("\nEntrenando el modelo final con todos los alumnos...")
    ens = entrenar_ensemble(X.values.astype(float), Y.values.astype(float), list(X.columns),
                            cfg, args.semilla, TAREAS, mod.base_ponderada)
    guardar_red(ens, intervalos, resumen, args.salida)
    print(f"Modelo guardado en {args.salida}")
    guardar_curvas(ens, str(Path(args.salida).with_name("curvas_aprendizaje.png")))

    # Comprobación rápida de inferencia con el primer alumno (recuperando el modelo del disco).
    ens2, inter2, _ = cargar_red(args.salida, mod.base_ponderada)
    ejemplo = X.iloc[0].dropna().to_dict()
    print("\nEjemplo de predicción (primer alumno):")
    for tarea, r in predecir_alumno(ens2, inter2, ejemplo).items():
        lo, hi = r['intervalo_80']
        print(f"  {tarea:12s} {r['nota']:.2f}  (80 %: {lo:.2f}-{hi:.2f}; desacuerdo entre redes {r['desacuerdo_redes']:.2f})")
    print("\nNota: el modelo guardado contiene solo pesos de la red, no notas de alumnos.")


if __name__ == "__main__":
    main()
