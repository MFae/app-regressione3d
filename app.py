import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy import stats

# =============== Utility numeriche ===============
def ensure_numpy_col(v):
    a = np.asarray(v, dtype=float).reshape(-1)
    return a

def add_intercept(x1, x2):
    x1 = ensure_numpy_col(x1)
    x2 = ensure_numpy_col(x2)
    n = x1.shape[0]
    X = np.column_stack([np.ones(n), x1, x2])  # [1, x1, x2]
    return X

def ols_fit(X, y, ridge=0.0):
    # OLS: beta = (X'X + ridge*I)^(-1) X' y
    XT = X.T
    XtX = XT @ X
    if ridge > 0:
        XtX = XtX + ridge * np.eye(XtX.shape[0])
    try:
        XtX_inv = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        # fallback: ridge minimo
        XtX = XtX + 1e-8 * np.eye(XtX.shape[0])
        XtX_inv = np.linalg.inv(XtX)
    beta = XtX_inv @ XT @ y
    yhat = X @ beta
    resid = y - yhat
    return beta, yhat, resid, XtX_inv

def metrics(X, y, beta, yhat, resid, XtX_inv):
    n, p = X.shape  # p=3 (const,x1,x2)
    dof = n - p
    ybar = y.mean()
    sst = np.sum((y - ybar) ** 2)
    sse = np.sum(resid ** 2)
    ssr = sst - sse
    r2 = (ssr / sst) if sst > 0 else 0.0
    r2_adj = 1 - (sse / dof) / (sst / (n - 1)) if sst > 0 and dof > 0 else 0.0

    mse = sse / dof
    se_beta = np.sqrt(np.diag(mse * XtX_inv))
    tvals = np.divide(beta, se_beta, out=np.zeros_like(beta), where=se_beta > 0)
    # p-value a due code
    pvals = 2 * (1 - stats.t.cdf(np.abs(tvals), dof)) if dof > 0 else np.full(beta.shape, np.nan)

    # F-test globale
    if p - 1 > 0 and mse > 0:
        msr = ssr / (p - 1)
        f_stat = msr / mse
        p_f = 1 - stats.f.cdf(f_stat, p - 1, dof)
    else:
        f_stat, p_f = np.nan, np.nan

    return {
        "n": n, "p": p, "dof": dof, "SST": sst, "SSE": sse, "SSR": ssr,
        "R2": r2, "R2_adj": r2_adj, "mse": mse, "se_beta": se_beta,
        "tvals": tvals, "pvals": pvals, "F": f_stat, "pF": p_f
    }

def vif_x1_x2(x1, x2):
    # Per 2 predittori: VIF1=VIF2=1/(1 - corr^2)
    r = np.corrcoef(x1, x2)[0,1]
    denom = max(1e-12, 1 - r**2)
    vif = 1.0 / denom
    return float(vif), float(vif), float(r)

def jarque_bera(resid):
    n = resid.shape[0]
    if n < 3:
        return np.nan, np.nan
    m = resid.mean()
    s2 = np.mean((resid - m) ** 2)
    if s2 <= 0:
        return np.nan, np.nan
    s = np.mean(((resid - m) / np.sqrt(s2)) ** 3)
    k = np.mean(((resid - m) / np.sqrt(s2)) ** 4) - 3
    jb = (n / 6.0) * (s**2 + (k**2)/4.0)
    p = 1 - stats.chi2.cdf(jb, 2)
    return float(jb), float(p)

def breusch_pagan(X, resid):
    # LM = n * R2 of regression e^2 ~ X
    n, p = X.shape
    e2 = (resid ** 2)
    # regress e2 on X via OLS
    beta_bp, yhat_bp, _, _ = ols_fit(X, e2)
    ybar = np.mean(e2)
    sst = np.sum((e2 - ybar) ** 2)
    ssr = np.sum((yhat_bp - ybar) ** 2)
    r2 = ssr / sst if sst > 0 else 0.0
    LM = n * r2
    pval = 1 - stats.chi2.cdf(LM, p - 1)
    return float(LM), float(pval), float(r2)

def durbin_watson(resid):
    num = np.sum(np.diff(resid) ** 2)
    den = np.sum(resid ** 2)
    return float(num / den) if den > 0 else np.nan

def hat_diag(X, XtX_inv):
    # h = diag(X (X'X)^-1 X')
    # calcolo efficiente senza costruire tutta H: h_i = x_i^T XtX_inv x_i
    # X: (n,p)
    A = X @ XtX_inv
    h = np.sum(A * X, axis=1)
    return h

def cooks_distance(resid, mse, h, p):
    # D_i = (e_i^2 / (p * MSE)) * (h_i / (1 - h_i)^2)
    denom = (1 - h)
    denom[denom == 0] = 1e-12
    D = (resid**2 / (p * mse)) * (h / (denom**2))
    return D

def plain_text_conclusions(pF, p1, p2, pJB, pBP, VIF1, VIF2, nCookHi, thrCook):
    lines = []
    if not np.isnan(pF):
        lines.append("• Modello complessivamente significativo" if pF < 0.05 else "• Modello NON globalmente significativo")
    if not np.isnan(p1):
        lines.append("• x1 significativa (p<0,05)" if p1 < 0.05 else "• x1 NON significativa (p≥0,05)")
    if not np.isnan(p2):
        lines.append("• x2 significativa (p<0,05)" if p2 < 0.05 else "• x2 NON significativa (p≥0,05)")
    if not np.isnan(pJB) and pJB < 0.05:
        lines.append("• Residui non normali: cautela nell'uso dei p-value")
    if not np.isnan(pBP) and pBP < 0.05:
        lines.append("• Eteroschedasticità: valuta trasformazioni o errori robusti")
    if VIF1 > 10 or VIF2 > 10:
        lines.append("• Possibile multicollinearità elevata (VIF>10)")
    if nCookHi > 0:
        lines.append(f"• Osservazioni influenti: {nCookHi} (soglia Cook > {thrCook:.3f})")
    if not lines:
        lines.append("• Modello e assunzioni coerenti per l'uso previsto")
    return "\n".join(lines)

# =============== UI Streamlit ===============
st.set_page_config(page_title="Regressione 3D (x1, x2 → y)", layout="wide")

st.title("Regressione lineare a due variabili (piano 3D)")
st.write("Carica un file `.csv` con tre colonne (x1, x2, y). L'app esegue la regressione OLS, valuta l'affidabilità statistica e mostra un grafico 3D del piano di regressione.")

with st.sidebar:
    st.header("Caricamento dati")
    up = st.file_uploader("CSV con dati (x1, x2, y)", type=["csv"])
    delim = st.text_input("Delimitatore (lascia vuoto per auto)", value="")
    decimal_fix = st.checkbox("Converti virgola decimale → punto", value=False)
    st.caption("Se il tuo CSV ha decimali con virgola, abilita la conversione.")
    st.markdown("---")
    st.caption("Suggerimento: prova con almeno 8–10 righe.")

if up is None:
    st.info("➡️ Carica un CSV per iniziare.")
    st.stop()

raw = up.read()
data_bytes = raw

# Prova a leggere CSV
def read_csv_auto(b, delim, decimal_fix):
    content = b.decode("utf-8", errors="replace")
    if decimal_fix:
        # converte 12,34 -> 12.34 (solo numeri)
        content = content.replace(",", ".")
    # delimitatore
    if delim.strip():
        df = pd.read_csv(io.StringIO(content), delimiter=delim.strip())
    else:
        # prova ; poi , poi tab
        for sep in [";", ",", "\t", "|"]:
            try:
                df = pd.read_csv(io.StringIO(content), sep=sep)
                if df.shape[1] >= 3:
                    return df
            except Exception:
                pass
        # ultima spiaggia: pandas auto
        df = pd.read_csv(io.StringIO(content))
    return df

try:
    df = read_csv_auto(data_bytes, delim, decimal_fix)
except Exception as e:
    st.error(f"Errore nel parsing del CSV: {e}")
    st.stop()

st.subheader("Anteprima dati")
st.dataframe(df.head(20), use_container_width=True)

# Mappatura colonne
st.subheader("Seleziona le colonne")
cols = df.columns.tolist()
col_x1 = st.selectbox("Colonna x1", options=cols, index=0 if len(cols) > 0 else None)
col_x2 = st.selectbox("Colonna x2", options=cols, index=1 if len(cols) > 1 else None)
col_y  = st.selectbox("Colonna y",  options=cols, index=2 if len(cols) > 2 else None)

# Pulizia & conversione
try:
    x1 = pd.to_numeric(df[col_x1], errors="coerce").to_numpy()
    x2 = pd.to_numeric(df[col_x2], errors="coerce").to_numpy()
    y  = pd.to_numeric(df[col_y],  errors="coerce").to_numpy()
except Exception as e:
    st.error(f"Errore nella conversione numerica: {e}")
    st.stop()

mask = ~(np.isnan(x1) | np.isnan(x2) | np.isnan(y))
x1, x2, y = x1[mask], x2[mask], y[mask]

if x1.size < 8:
    st.warning("Servono almeno 8 righe numeriche valide.")
    st.stop()

# Controlli base
if np.std(x1) == 0 or np.std(x2) == 0 or np.std(y) == 0:
    st.error("Varianza nulla in x1/x2/y: i dati devono variare (non costanti).")
    st.stop()

# Costruisci X e stima
X = add_intercept(x1, x2)
beta, yhat, resid, XtX_inv = ols_fit(X, y)
b0, b1, b2 = beta

# Metriche
m = metrics(X, y, beta, yhat, resid, XtX_inv)
VIF1, VIF2, corr12 = vif_x1_x2(x1, x2)
JB, pJB = jarque_bera(resid)
LM, pBP, r2_bp = breusch_pagan(X, resid)
DW = durbin_watson(resid)
h = hat_diag(X, XtX_inv)
D = cooks_distance(resid, m["mse"], h, m["p"])
thrCook = 4.0 / m["n"]
nCookHi = int(np.sum(D > thrCook))

# ===== Report sintetico =====
st.subheader("Riepilogo")
c1, c2, c3, c4 = st.columns(4)
c1.metric("R²", f"{m['R2']:.3f}")
c2.metric("R² adj", f"{m['R2_adj']:.3f}")
c3.metric("F-test p", f"{m['pF']:.3g}" if not np.isnan(m["pF"]) else "n/a")
c4.metric("n (righe)", f"{m['n']}")

st.write(f"**Formula piano**:  \n"
         f"**y = {b0:.4g} + {b1:.4g}·x1 + {b2:.4g}·x2**")

st.markdown("**Significatività coefficienti (t, p-value)**")
tab = pd.DataFrame({
    "coef": ["Intercept (b0)", "x1 (b1)", "x2 (b2)"],
    "stima": [b0, b1, b2],
    "SE": list(m["se_beta"]),
    "t": list(m["tvals"]),
    "p-value": list(m["pvals"])
})
st.dataframe(tab.style.format({"stima":"{:.6g}", "SE":"{:.6g}", "t":"{:.3f}", "p-value":"{:.3g}"}), use_container_width=True)

c5, c6, c7 = st.columns(3)
c5.metric("VIF x1", f"{VIF1:.2f}")
c6.metric("VIF x2", f"{VIF2:.2f}")
c7.metric("corr(x1,x2)", f"{corr12:.3f}")

c8, c9, c10 = st.columns(3)
c8.metric("Jarque–Bera p", f"{pJB:.3g}")
c9.metric("Breusch–Pagan p", f"{pBP:.3g}")
c10.metric("Durbin–Watson", f"{DW:.3f}")

st.write(f"**Cook's distance**: osservazioni > soglia {thrCook:.3f} → **{nCookHi}**")

# Conclusioni in linguaggio semplice
st.subheader("Conclusioni (in chiaro)")
st.text(plain_text_conclusions(m["pF"], m["pvals"][1], m["pvals"][2], pJB, pBP, VIF1, VIF2, nCookHi, thrCook))

# ====== Grafico 3D: punti + piano ======
st.subheader("Grafico 3D (piano di regressione)")

# griglia per piano
nx, ny = 40, 40
gx = np.linspace(np.min(x1), np.max(x1), nx)
gy = np.linspace(np.min(x2), np.max(x2), ny)
GX, GY = np.meshgrid(gx, gy)
GZ = b0 + b1 * GX + b2 * GY

fig = go.Figure()

# superficie del piano
fig.add_trace(go.Surface(x=GX, y=GY, z=GZ, opacity=0.6, showscale=False, name="Piano"))
# punti osservati
fig.add_trace(go.Scatter3d(x=x1, y=x2, z=y, mode='markers',
                           marker=dict(size=4), name='Dati'))

fig.update_layout(
    scene=dict(
        xaxis_title="x1",
        yaxis_title="x2",
        zaxis_title="y",
    ),
    margin=dict(l=0, r=0, b=0, t=40),
    height=560,
    title="Piano di regressione + Punti"
)
st.plotly_chart(fig, use_container_width=True)

# ====== Grafici diagnostici ======
st.subheader("Diagnostica rapida")

colA, colB = st.columns(2)
with colA:
    st.markdown("**Actual vs Predicted** (ideale: punti sulla diagonale)")
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=yhat, y=y, mode="markers", name="Dati"))
    # diagonale
    yy = np.linspace(min(y.min(), yhat.min()), max(y.max(), yhat.max()), 100)
    fig1.add_trace(go.Scatter(x=yy, y=yy, mode="lines", name="y=x"))
    fig1.update_layout(xaxis_title="Predicted (yhat)", yaxis_title="Actual (y)")
    st.plotly_chart(fig1, use_container_width=True)

with colB:
    st.markdown("**Residuals vs Fitted** (varianza circa costante)")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=yhat, y=resid, mode="markers", name="Residui"))
    fig2.update_layout(xaxis_title="Fitted (yhat)", yaxis_title="Residui")
    st.plotly_chart(fig2, use_container_width=True)
