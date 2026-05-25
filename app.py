"""
app.py
Solemne II - FITO9017 Programacion en Python
Analisis de Accidentes de Transito en Chile
Fuente: datos.gob.cl - API REST publica (metodo GET)

Para ejecutar localmente:
    pip install -r requirements.txt
    streamlit run app.py
"""

import streamlit as st
import requests
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
from typing import Optional

# ═══════════════════════════════════════════
#  CONFIGURACION API
# ═══════════════════════════════════════════
CKAN_BASE        = "https://datos.gob.cl/api/3/action"
PACKAGE_SEARCH   = f"{CKAN_BASE}/package_search"
DATASTORE_SEARCH = f"{CKAN_BASE}/datastore_search"

# ═══════════════════════════════════════════
#  PALETA Y ESTILO
# ═══════════════════════════════════════════
PALETA = [
    "#1a3c5e","#e63946","#457b9d","#f4a261",
    "#2a9d8f","#264653","#e9c46a","#6d6875",
    "#b5838d","#e07a5f","#4ecdc4","#95e1d3",
]

plt.rcParams.update({
    "font.family"      : "DejaVu Sans",
    "axes.spines.top"  : False,
    "axes.spines.right": False,
    "axes.grid"        : True,
    "grid.alpha"       : 0.3,
    "grid.linestyle"   : "--",
    "figure.facecolor" : "white",
    "axes.facecolor"   : "#fafafa",
})

def _miles(x, _):
    return f"{int(x):,}"

# ═══════════════════════════════════════════
#  FUNCIONES API (requests + json)
# ═══════════════════════════════════════════

def buscar_resource_id(query="accidentes transito"):
    try:
        r = requests.get(PACKAGE_SEARCH,
                         params={"q": query, "rows": 15},
                         timeout=15)
        r.raise_for_status()
        datos = r.json()
        if not datos.get("success"):
            return None, None
        for pkg in datos["result"].get("results", []):
            for recurso in pkg.get("resources", []):
                if recurso.get("datastore_active"):
                    return recurso["id"], pkg.get("title", "")
    except Exception:
        pass
    return None, None


def obtener_datos(resource_id, limit=10000):
    registros = []
    offset = 0
    while True:
        tam = min(1000, limit - offset)
        if tam <= 0:
            break
        try:
            r = requests.get(
                DATASTORE_SEARCH,
                params={"resource_id": resource_id,
                        "limit": tam, "offset": offset},
                timeout=25
            )
            r.raise_for_status()
            datos = json.loads(r.text)
            if not datos.get("success"):
                break
            resultado = datos["result"]
            lote  = resultado.get("records", [])
            total = resultado.get("total", 0)
            registros.extend(lote)
            offset += len(lote)
            if len(lote) < 1000 or offset >= total:
                break
            time.sleep(0.1)
        except Exception:
            break
    return registros

# ═══════════════════════════════════════════
#  PROCESAMIENTO DE DATOS (pandas)
# ═══════════════════════════════════════════

RENOMBRAR = {
    "año":"anio","year":"anio","a_o":"anio","anio_acc":"anio",
    "región":"region","reg":"region","nombre_region":"region",
    "tipo":"tipo_accidente","tipo_acc":"tipo_accidente",
    "clase_accidente":"tipo_accidente",
    "fallecidos":"muertos","muertos_30":"muertos",
    "graves":"lesionados_graves","lesionados_g":"lesionados_graves",
    "leves":"lesionados_leves","lesionados_l":"lesionados_leves",
    "mes_acc":"mes","mes_num":"mes",
    "causa":"causa_accidente","causa_acc":"causa_accidente",
}

def construir_dataframe(registros):
    if not registros:
        return pd.DataFrame()
    df = pd.DataFrame(registros)
    df.columns = [c.strip().lower().replace(" ","_").replace("-","_")
                  for c in df.columns]
    df.rename(columns={k:v for k,v in RENOMBRAR.items()
                       if k in df.columns}, inplace=True)
    if "_id" in df.columns:
        df.drop(columns=["_id"], inplace=True)
    for col in ["anio","mes","muertos","lesionados_graves","lesionados_leves"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    cols_v = [c for c in ["muertos","lesionados_graves","lesionados_leves"]
              if c in df.columns]
    if cols_v:
        df["total_victimas"] = df[cols_v].sum(axis=1)
    if "mes" in df.columns:
        meses = {1:"Enero",2:"Febrero",3:"Marzo",4:"Abril",
                 5:"Mayo",6:"Junio",7:"Julio",8:"Agosto",
                 9:"Septiembre",10:"Octubre",11:"Noviembre",12:"Diciembre"}
        df["mes_nombre"] = df["mes"].map(meses).fillna("Desconocido")
    for col in ["region","tipo_accidente","causa_accidente"]:
        if col in df.columns:
            df[col] = (df[col].astype(str).str.strip().str.title()
                       .replace({"Nan":"No Especificado","None":"No Especificado"}))
    if "anio" in df.columns:
        df = df[(df["anio"] >= 2000) & (df["anio"] <= 2030)]
    return df.reset_index(drop=True)


def aplicar_filtros(df, anos=None, regiones=None):
    r = df.copy()
    if anos and "anio" in r.columns:
        r = r[r["anio"].isin(anos)]
    if regiones and "region" in r.columns:
        r = r[r["region"].isin(regiones)]
    return r.reset_index(drop=True)


def resumen_kpis(df):
    return {
        "total_accidentes"     : len(df),
        "total_muertos"        : int(df["muertos"].sum())            if "muertos"           in df.columns else 0,
        "total_graves"         : int(df["lesionados_graves"].sum())  if "lesionados_graves" in df.columns else 0,
        "total_leves"          : int(df["lesionados_leves"].sum())   if "lesionados_leves"  in df.columns else 0,
        "total_regiones"       : df["region"].nunique()              if "region"            in df.columns else 0,
        "region_top"           : df["region"].value_counts().idxmax()        if "region"         in df.columns and len(df)>0 else "N/D",
        "anio_top"             : int(df["anio"].value_counts().idxmax())     if "anio"           in df.columns and len(df)>0 else 0,
        "tipo_top"             : df["tipo_accidente"].value_counts().idxmax() if "tipo_accidente" in df.columns and len(df)>0 else "N/D",
        "anos_disponibles"     : sorted(df["anio"].dropna().unique().tolist()) if "anio" in df.columns else [],
    }


def generar_demo():
    np.random.seed(99)
    n = 3000
    regiones = ["Region Metropolitana","Valparaiso","Biobio",
                "La Araucania","Maule","O'Higgins","Los Lagos",
                "Atacama","Antofagasta","Tarapaca","Los Rios",
                "Coquimbo","Aysen","Magallanes"]
    pesos_r  = [0.32,0.13,0.12,0.08,0.07,0.06,0.06,0.04,0.03,0.03,0.02,0.02,0.01,0.01]
    tipos    = ["Colision","Atropello","Volcamiento","Choque con obstaculo","Caida de ocupante"]
    pesos_t  = [0.40,0.24,0.16,0.12,0.08]
    causas   = ["Exceso de velocidad","Imprudencia del conductor",
                "Distraccion","Alcohol","Mal estado de la via"]
    data = {
        "anio"             : np.random.choice(range(2018,2024), n),
        "mes"              : np.random.randint(1,13,n),
        "region"           : np.random.choice(regiones, n, p=pesos_r),
        "tipo_accidente"   : np.random.choice(tipos,    n, p=pesos_t),
        "causa_accidente"  : np.random.choice(causas,   n),
        "muertos"          : np.random.poisson(0.25,n).clip(0,5),
        "lesionados_graves": np.random.poisson(0.70,n).clip(0,8),
        "lesionados_leves" : np.random.poisson(1.40,n).clip(0,12),
    }
    return construir_dataframe(pd.DataFrame(data).to_dict("records"))

# ═══════════════════════════════════════════
#  GRAFICOS (matplotlib)
# ═══════════════════════════════════════════

def g_linea(df):
    if "anio" not in df.columns:
        return None
    serie = df.groupby("anio").agg(accidentes=("anio","count")).reset_index().sort_values("anio")
    fig, ax = plt.subplots(figsize=(10,4.5))
    x, y = serie["anio"].astype(int), serie["accidentes"].astype(int)
    ax.plot(x, y, marker="o", lw=2.8, color=PALETA[0], ms=8,
            markerfacecolor="white", markeredgewidth=2.5, markeredgecolor=PALETA[0], zorder=3)
    ax.fill_between(x, y, alpha=0.12, color=PALETA[0])
    for xi,yi in zip(x,y):
        ax.annotate(f"{yi:,}", (xi,yi), textcoords="offset points",
                    xytext=(0,9), ha="center", fontsize=9, fontweight="bold", color=PALETA[0])
    ax.set_title("Evolucion anual de accidentes de transito", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Ano", fontsize=10)
    ax.set_ylabel("N de accidentes", fontsize=10)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_miles))
    ax.set_xticks(x)
    fig.tight_layout()
    return fig


def g_barras_h(df):
    if "region" not in df.columns:
        return None
    serie = df["region"].value_counts().head(10).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(10, max(5, len(serie)*0.55)))
    colores = [PALETA[i % len(PALETA)] for i in range(len(serie))]
    bars = ax.barh(serie.index.astype(str), serie.values,
                   color=colores, edgecolor="white", lw=0.8, zorder=2)
    ax.bar_label(bars, fmt="%d", padding=5, fontsize=9, color="#333", fontweight="bold")
    ax.set_title("Top 10 regiones con mas accidentes", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("N de accidentes", fontsize=10)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_miles))
    ax.set_xlim(0, serie.values.max()*1.15)
    fig.tight_layout()
    return fig


def g_torta(df, columna, titulo):
    if columna not in df.columns:
        return None
    serie = df[columna].value_counts().head(6)
    if len(serie) > 6:
        top   = serie.head(5)
        otros = pd.Series({"Otros": serie.iloc[5:].sum()})
        serie = pd.concat([top, otros])
    fig, ax = plt.subplots(figsize=(7,5.5))
    colores = PALETA[:len(serie)]
    _, _, autotexts = ax.pie(
        serie.values, labels=None, autopct="%1.1f%%",
        colors=colores, startangle=140, pctdistance=0.78,
        wedgeprops={"edgecolor":"white","linewidth":2},
        explode=[0.03]*len(serie))
    for at in autotexts:
        at.set_fontsize(9); at.set_fontweight("bold"); at.set_color("white")
    patches = [mpatches.Patch(color=c, label=f"{l} ({v:,})")
               for c,l,v in zip(colores, serie.index, serie.values)]
    ax.legend(handles=patches, loc="lower center",
              bbox_to_anchor=(0.5,-0.18), ncol=2, fontsize=8.5, framealpha=0.8)
    ax.set_title(titulo, fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    return fig


def g_apilado(df):
    cols = [c for c in ["muertos","lesionados_graves","lesionados_leves"] if c in df.columns]
    if not cols or "anio" not in df.columns:
        return None
    df_g = df.groupby("anio")[cols].sum().reset_index()
    fig, ax = plt.subplots(figsize=(10,4.5))
    colores_v = ["#e63946","#f4a261","#457b9d"]
    etiquetas = ["Muertos","Lesionados graves","Lesionados leves"]
    bottom = np.zeros(len(df_g))
    for col, color, etq in zip(cols, colores_v, etiquetas):
        ax.bar(df_g["anio"].astype(str), df_g[col],
               bottom=bottom, color=color, label=etq,
               edgecolor="white", lw=0.8, zorder=2)
        bottom += df_g[col].values
    ax.set_title("Victimas por ano", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Ano", fontsize=10)
    ax.set_ylabel("N de victimas", fontsize=10)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_miles))
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    return fig


def g_dispersion(df):
    if "muertos" not in df.columns or "lesionados_graves" not in df.columns:
        return None
    if "region" not in df.columns or len(df) < 2:
        return None
    df_g = df.groupby("region")[["muertos","lesionados_graves"]].sum().reset_index()
    fig, ax = plt.subplots(figsize=(9,5.5))
    for i, row in df_g.iterrows():
        ax.scatter(row["muertos"], row["lesionados_graves"],
                   color=PALETA[i % len(PALETA)], s=140, alpha=0.8,
                   edgecolors="white", lw=0.8, zorder=3, label=row["region"])
    ax.set_xlabel("Muertos", fontsize=10)
    ax.set_ylabel("Lesionados Graves", fontsize=10)
    ax.set_title("Muertos vs Lesionados Graves por region", fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9, ncol=2)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_miles))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_miles))
    fig.tight_layout()
    return fig


def g_mensual(df):
    if "mes" not in df.columns:
        return None
    nombres = ["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Sep","Oct","Nov","Dic"]
    serie = df.groupby("mes").size().reindex(range(1,13), fill_value=0)
    max_val = serie.max()
    fig, ax = plt.subplots(figsize=(11,4))
    colores = [plt.cm.Blues(0.4 + 0.5*v/max_val) for v in serie.values]
    bars = ax.bar(nombres, serie.values, color=colores, edgecolor="white", lw=0.8, zorder=2)
    ax.bar_label(bars, fmt="%d", padding=3, fontsize=9, color="#333", fontweight="bold")
    ax.set_title("Distribucion mensual de accidentes", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Mes", fontsize=10)
    ax.set_ylabel("N de accidentes", fontsize=10)
    ax.set_ylim(0, max_val*1.15)
    fig.tight_layout()
    return fig


def g_causas(df):
    if "causa_accidente" not in df.columns:
        return None
    serie = df["causa_accidente"].value_counts().head(5)
    fig, ax = plt.subplots(figsize=(9,4))
    colores = [PALETA[i % len(PALETA)] for i in range(len(serie))]
    bars = ax.bar(serie.index.astype(str), serie.values,
                  color=colores, edgecolor="white", lw=0.8, zorder=2)
    ax.bar_label(bars, fmt="%d", padding=4, fontsize=9, color="#333", fontweight="bold")
    ax.set_title("Accidentes por causa principal", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("N de accidentes", fontsize=10)
    ax.tick_params(axis="x", rotation=15, labelsize=9)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_miles))
    ax.set_ylim(0, serie.values.max()*1.15)
    fig.tight_layout()
    return fig

# ═══════════════════════════════════════════
#  STREAMLIT - INTERFAZ
# ═══════════════════════════════════════════

st.set_page_config(
    page_title = "Accidentes de Transito Chile",
    page_icon  = "🚦",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  .header {
    background: linear-gradient(135deg, #1a3c5e 0%, #2a6496 100%);
    border-radius: 14px; padding: 28px 32px; margin-bottom: 24px;
    box-shadow: 0 4px 20px rgba(26,60,94,.25);
  }
  .header h1 { color:#fff; font-size:1.9rem; font-weight:800; margin:0 0 4px 0; }
  .header p  { color:rgba(255,255,255,.8); font-size:.9rem; margin:0; }
  .kpi { background:#fff; border-radius:12px; padding:18px; border-left:5px solid #1a3c5e;
         text-align:center; box-shadow:0 2px 12px rgba(0,0,0,.07); }
  .kpi-val   { font-size:2rem; font-weight:800; color:#1a3c5e; line-height:1; }
  .kpi-label { font-size:.8rem; color:#666; margin-top:5px; }
  .kpi.r .kpi-val { color:#e63946; } .kpi.r { border-left-color:#e63946; }
  .kpi.a .kpi-val { color:#f4a261; } .kpi.a { border-left-color:#f4a261; }
  .kpi.t .kpi-val { color:#2a9d8f; } .kpi.t { border-left-color:#2a9d8f; }
  .sec { font-size:1.1rem; font-weight:700; color:#1a3c5e;
         border-bottom:3px solid #e63946; display:inline-block;
         padding-bottom:3px; margin:16px 0 12px 0; }
  .footer { text-align:center; color:#aaa; font-size:.76rem;
            margin-top:36px; padding-top:14px; border-top:1px solid #eee; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ──────────────────────────────────────
with st.sidebar:
    st.markdown("## Configuracion")
    st.markdown("---")
    modo_demo = st.toggle("Modo demostracion",value=False,
                          help="Activa si no hay conexion a datos.gob.cl")
    st.markdown("---")
    st.markdown("### Filtros")


# ── Cabecera ─────────────────────────────────────
st.markdown("""
<div class="header">
  <h1>🚦 Accidentes de Transito en Chile</h1>
  <p>Analisis interactivo · Fuente: datos.gob.cl (API REST publica · metodo GET)</p>
</div>
""", unsafe_allow_html=True)


# ── Carga de datos ───────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def cargar_api():
    rid, titulo = buscar_resource_id("accidentes transito conaset")
    if not rid:
        return pd.DataFrame(), ""
    registros = obtener_datos(rid)
    return construir_dataframe(registros), titulo or "Accidentes de Transito"

@st.cache_data(ttl=86400, show_spinner=False)
def cargar_demo():
    return generar_demo()

df_raw = pd.DataFrame()
fuente = ""

if not modo_demo:
    with st.spinner("Conectando con datos.gob.cl..."):
        try:
            df_raw, fuente = cargar_api()
            if df_raw.empty:
                st.sidebar.warning("Sin datos en la API. Modo demo activo.")
                modo_demo = True
            else:
                st.sidebar.success(f"Datos cargados: {len(df_raw):,} registros")
        except Exception as e:
            st.sidebar.error(f"Error: {e}")
            modo_demo = True

if modo_demo or df_raw.empty:
    df_raw = cargar_demo()
    fuente = "Datos de ejemplo (modo demostracion)"
    st.sidebar.info("Usando datos de ejemplo")

if df_raw.empty:
    st.error("No se pudieron cargar los datos.")
    st.stop()


# ── Filtros ──────────────────────────────────────
with st.sidebar:
    anos_disp, anos_sel = [], []
    if "anio" in df_raw.columns:
        anos_disp = sorted(df_raw["anio"].dropna().unique().tolist())
        anos_sel  = st.multiselect("Ano(s)", anos_disp, default=anos_disp)

    reg_disp, reg_sel = [], []
    if "region" in df_raw.columns:
        reg_disp = sorted(df_raw["region"].dropna().unique().tolist())
        reg_sel  = st.multiselect("Region(es)", reg_disp, default=reg_disp)

    st.markdown("---")
    if st.button("Limpiar filtros"):
        anos_sel = anos_disp
        reg_sel  = reg_disp
    st.markdown("---")
    st.caption("Solemne II - FITO9017\nUniversidad San Sebastian")

df = aplicar_filtros(df_raw,
                     anos=anos_sel if anos_sel else None,
                     regiones=reg_sel if reg_sel else None)

if df.empty:
    st.warning("No hay datos con los filtros seleccionados.")
    st.stop()


# ── KPIs ─────────────────────────────────────────
kpis = resumen_kpis(df)
st.markdown('<p class="sec">Indicadores Clave</p>', unsafe_allow_html=True)

c1,c2,c3,c4,c5 = st.columns(5)
for col, val, lbl, cls in [
    (c1, f"{kpis['total_accidentes']:,}", "Total Accidentes", ""),
    (c2, f"{kpis['total_muertos']:,}",    "Fallecidos",       "r"),
    (c3, f"{kpis['total_graves']:,}",     "Les. Graves",      "a"),
    (c4, f"{kpis['total_leves']:,}",      "Les. Leves",       "t"),
    (c5, f"{kpis['total_regiones']}",     "Regiones",         ""),
]:
    col.markdown(f"""
    <div class="kpi {cls}">
      <div class="kpi-val">{val}</div>
      <div class="kpi-label">{lbl}</div>
    </div>""", unsafe_allow_html=True)

# ── Tabla ─────────────────────────────────────────
with st.expander("Ver tabla de datos"):
    cols_t = [c for c in ["anio","mes","region","tipo_accidente",
                           "muertos","lesionados_graves","lesionados_leves",
                           "total_victimas"] if c in df.columns]
    st.dataframe(df[cols_t].head(1000), use_container_width=True, height=260)
    st.caption(f"Hasta 1.000 de {len(df):,} registros · {fuente}")

st.divider()

# ── Graficos fila 1 ───────────────────────────────
st.markdown('<p class="sec">Analisis Temporal y Geografico</p>', unsafe_allow_html=True)
ca, cb = st.columns(2)
with ca:
    fig = g_linea(df)
    if fig: st.pyplot(fig); plt.close(fig)
with cb:
    fig = g_barras_h(df)
    if fig: st.pyplot(fig); plt.close(fig)

st.divider()

# ── Graficos fila 2 ───────────────────────────────
st.markdown('<p class="sec">Tipo y Causa</p>', unsafe_allow_html=True)
cc, cd = st.columns(2)
with cc:
    fig = g_torta(df, "tipo_accidente", "Distribucion por tipo de accidente")
    if fig: st.pyplot(fig); plt.close(fig)
with cd:
    fig = g_causas(df)
    if fig: st.pyplot(fig); plt.close(fig)

st.divider()

# ── Graficos fila 3 ───────────────────────────────
st.markdown('<p class="sec">Analisis de Victimas</p>', unsafe_allow_html=True)
ce, cf = st.columns(2)
with ce:
    fig = g_apilado(df)
    if fig: st.pyplot(fig); plt.close(fig)
with cf:
    fig = g_dispersion(df)
    if fig:
        st.pyplot(fig); plt.close(fig)
    else:
        fig = g_torta(df, "region", "Distribucion por region")
        if fig: st.pyplot(fig); plt.close(fig)

st.divider()

# ── Grafico mensual ───────────────────────────────
st.markdown('<p class="sec">Estacionalidad Mensual</p>', unsafe_allow_html=True)
fig = g_mensual(df)
if fig: st.pyplot(fig); plt.close(fig)

st.divider()

# ── Conclusiones ──────────────────────────────────
st.markdown('<p class="sec">Conclusiones</p>', unsafe_allow_html=True)
periodo = (f"{min(anos_sel)} - {max(anos_sel)}"
           if anos_sel else "periodo completo")

cg, ch = st.columns([3,2])
with cg:
    st.info(f"""
**Hallazgos del {periodo}:**

- La region con mas accidentes es **{kpis['region_top']}**
- El ano con mas registros fue **{kpis['anio_top']}**
- El tipo de accidente mas frecuente es **{kpis['tipo_top']}**
- Se registraron **{kpis['total_muertos']:,} fallecidos** y **{kpis['total_graves']:,}** lesionados graves
- Total de registros analizados: **{kpis['total_accidentes']:,}**
    """)
with ch:
    st.markdown("**Fuente de datos**")
    st.markdown(f"""
- Portal: datos.gob.cl
- Metodo: API REST GET
- Organismo: CONASET
- *{fuente}*
    """)

st.markdown("""
<div class="footer">
  Solemne II - FITO9017 - Unidad 3 - Universidad San Sebastian
</div>
""", unsafe_allow_html=True)
