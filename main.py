
import inspect
import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Anomalias em Equipamentos O&G", page_icon="🛢️", layout="wide")

MODELO_SEED = 42  # semente dos modelos (independente da semente da simulação)

# compatibilidade entre versões do Streamlit (width="stretch" vs use_container_width)
_LARGURA_PLOTLY = "width" in inspect.signature(st.plotly_chart).parameters
_LARGURA_DF = "width" in inspect.signature(st.dataframe).parameters


def grafico(fig):
    if _LARGURA_PLOTLY:
        st.plotly_chart(fig, width="stretch")
    else:
        st.plotly_chart(fig, use_container_width=True)


def tabela(df):
    if _LARGURA_DF:
        st.dataframe(df, width="stretch")
    else:
        st.dataframe(df, use_container_width=True)


SENSORES_SIM = {
    "vibracao_mm_s": "Vibração (mm/s)",
    "corrente_motor_A": "Corrente do motor (A)",
    "temp_rolamento_C": "Temp. rolamento (°C)",
    "pressao_sucao_bar": "Pressão de sucção (bar)",
    "pressao_descarga_bar": "Pressão de descarga (bar)",
    "rpm": "Rotação (RPM)",
}
FALHAS = [
    "Desgaste de rolamento (gradual)",
    "Cavitação (episódica)",
    "Sobrecarga / desalinhamento (degrau)",
    "Sem falha (equipamento saudável)",
]


# ----------------------------------------------------------------------------
# 1. DADOS
# ----------------------------------------------------------------------------
def simular_bomba(n, ruido, tipo_falha, inicio_pct, severidade, seed):
    """Simula uma bomba centrífuga com leituras a cada 10 minutos."""
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    tempo = pd.date_range("2026-01-01", periods=n, freq="10min")
    carga = 0.55 + 0.12 * np.sin(2 * np.pi * idx / 144)  # ciclo diário de carga

    def r(escala):
        return rng.normal(0, escala * ruido, n)

    df = pd.DataFrame(
        {
            "vibracao_mm_s": 2.0 + 0.6 * carga + r(0.15),
            "corrente_motor_A": 70 + 20 * carga + r(1.5),
            "temp_rolamento_C": 58 + 10 * carga + r(1.0),
            "pressao_sucao_bar": 3.0 + r(0.08),
            "pressao_descarga_bar": 24 + 3 * carga + r(0.4),
            "rpm": 2950 + 15 * np.sin(2 * np.pi * idx / 144) + r(6),
        },
        index=tempo,
    )

    i0 = int(n * inicio_pct)
    falha = np.zeros(n, dtype=int)
    s = severidade

    if tipo_falha.startswith("Desgaste"):
        rampa = np.clip((idx - i0) / max(n - i0, 1), 0, 1) ** 1.6
        df["vibracao_mm_s"] += s * 6.0 * rampa
        df["temp_rolamento_C"] += s * 28 * rampa
        df["corrente_motor_A"] += s * 8 * rampa
        falha[rampa > 0.05] = 1
    elif tipo_falha.startswith("Cavitação"):
        # episódios de ~12 pontos, a repetirem-se após o início da falha
        for ini in range(i0, n - 12, 60):
            j = np.arange(ini, ini + 12)
            df.iloc[j, df.columns.get_loc("pressao_sucao_bar")] -= s * 1.6
            df.iloc[j, df.columns.get_loc("vibracao_mm_s")] += s * 3.5 + rng.normal(0, 0.4, 12)
            df.iloc[j, df.columns.get_loc("pressao_descarga_bar")] += rng.normal(0, s * 1.5, 12)
            falha[j] = 1
    elif tipo_falha.startswith("Sobrecarga"):
        df.iloc[i0:, df.columns.get_loc("corrente_motor_A")] += s * 22
        df.iloc[i0:, df.columns.get_loc("temp_rolamento_C")] += s * 14
        df.iloc[i0:, df.columns.get_loc("vibracao_mm_s")] += s * 1.8
        falha[i0:] = 1

    df["falha_real"] = falha
    return df


def ler_ficheiro(ficheiro):
    nome = ficheiro.name.lower()
    if nome.endswith((".xlsx", ".xls")):
        return pd.read_excel(ficheiro)
    return pd.read_csv(ficheiro, sep=None, engine="python")


def tratar_em_falta(df, metodo):
    if metodo == "Interpolação linear":
        return df.interpolate(limit_direction="both")
    if metodo == "Último valor válido (forward fill)":
        return df.ffill().bfill()
    if metodo == "Mediana da coluna":
        return df.fillna(df.median())
    return df.dropna()


def modelo_csv():
    t = pd.date_range("2026-01-01", periods=5, freq="10min")
    m = pd.DataFrame(
        {
            "timestamp": t,
            "vibracao_mm_s": [2.1, 2.0, 2.2, 2.1, 2.3],
            "corrente_motor_A": [78, 79, 77, 80, 78],
            "temp_rolamento_C": [62, 62, 63, 62, 64],
            "pressao_sucao_bar": [3.0, 3.1, 3.0, 2.9, 3.0],
        }
    )
    return m.to_csv(index=False).encode("utf-8")


# ----------------------------------------------------------------------------
# 2. MODELOS
# ----------------------------------------------------------------------------
def construir_features(df, janela):
    """Valores brutos + desvio-padrão móvel (captura instabilidade, ex.: cavitação)."""
    X = df.copy()
    if janela > 1:
        for c in df.columns:
            X[f"{c}__std"] = df[c].rolling(janela, min_periods=1).std().fillna(0)
    return X


@st.cache_data(show_spinner="A treinar modelos...")
def analisar(dados, n_treino, janela, percentil, seed):
    X = construir_features(dados, janela)
    Xtr = X.iloc[:n_treino]

    scaler = StandardScaler().fit(Xtr)
    Xs = scaler.transform(X)
    Xs_tr = Xs[:n_treino]

    iso = IsolationForest(n_estimators=200, random_state=seed).fit(Xs_tr)
    score_if = -iso.score_samples(Xs)

    ae = MLPRegressor(
        hidden_layer_sizes=(12, 4, 12), activation="relu",
        max_iter=600, random_state=seed, early_stopping=True, n_iter_no_change=20,
    ).fit(Xs_tr, Xs_tr)
    err_feat = (Xs - ae.predict(Xs)) ** 2
    score_ae = err_feat.mean(axis=1)

    # limiar calculado SÓ com dados normais de treino
    lim_if = np.percentile(score_if[:n_treino], percentil)
    lim_ae = np.percentile(score_ae[:n_treino], percentil)

    # contribuição por sensor (agrega a feature bruta e a respetiva std)
    base = [c.split("__")[0] for c in X.columns]
    contrib = pd.DataFrame(err_feat, columns=base, index=dados.index).T.groupby(level=0).sum().T

    return pd.DataFrame(
        {
            "razao_ae": score_ae / lim_ae,
            "razao_if": score_if / lim_if,
        },
        index=dados.index,
    ), contrib


def estado(razao, critico):
    if razao >= critico:
        return "🔴 CRÍTICO"
    if razao >= 1:
        return "🟡 ATENÇÃO"
    return "🟢 NORMAL"



def derivar(X):
    """Diferenças e produtos entre pares de colunas (genérico; cresce de forma quadrática)."""
    out = X.copy()
    cols = list(X.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            out[f"{cols[i]} - {cols[j]}"] = X[cols[i]] - X[cols[j]]
            out[f"{cols[i]} x {cols[j]}"] = X[cols[i]] * X[cols[j]]
    return out


PAPEIS_FISICOS = {
    "ar": ("Temperatura do ar", ("air", "ar_", "ambient")),
    "proc": ("Temperatura de processo", ("process", "processo")),
    "rpm": ("Rotação (rpm)", ("rpm", "rotat", "rotação", "rotacao")),
    "torque": ("Torque", ("torque",)),
    "desgaste": ("Desgaste da ferramenta", ("wear", "desgaste")),
}


def adivinhar_coluna(colunas, palavras):
    for c in colunas:
        if any(p in str(c).lower() for p in palavras):
            return c
    return None


def features_fisicas(df, mapa):
    """Features baseadas em física do equipamento: ΔT, potência mecânica e esforço."""
    g = {k: (df[v].astype(float) if v else None) for k, v in mapa.items()}
    out = pd.DataFrame(index=df.index)
    if g.get("ar") is not None and g.get("proc") is not None:
        out["ΔT processo-ar"] = g["proc"] - g["ar"]
    if g.get("torque") is not None and g.get("rpm") is not None:
        out["Potência (torque x ω)"] = g["torque"] * g["rpm"] * 2 * np.pi / 60
    if g.get("torque") is not None and g.get("desgaste") is not None:
        out["Esforço (torque x desgaste)"] = g["torque"] * g["desgaste"]
    return out


@st.cache_data(show_spinner="A treinar modelos...")
def analisar_tabular(X, y, derivadas, seed=MODELO_SEED):
    """Treina IF e AE só com linhas normais; RF supervisionado serve de referência.
    Devolve scores em bruto: o limiar (percentil) aplica-se depois, sem re-treinar."""
    if derivadas:
        X = derivar(X)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    Xn = Xtr[ytr == 0]  # só linhas normais
    sc = StandardScaler().fit(Xn)
    Zn, Z = sc.transform(Xn), sc.transform(Xte)

    iso = IsolationForest(n_estimators=200, random_state=seed).fit(Zn)
    s_if, s_if_n = -iso.score_samples(Z), -iso.score_samples(Zn)

    ae = MLPRegressor(hidden_layer_sizes=(16, 6, 16), max_iter=1000, random_state=seed).fit(Zn, Zn)
    s_ae = ((Z - ae.predict(Z)) ** 2).mean(axis=1)
    s_ae_n = ((Zn - ae.predict(Zn)) ** 2).mean(axis=1)

    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1)
    rf.fit(Xtr, ytr)

    return {
        "yte": yte.values, "Z": Z, "cols": list(Xte.columns),
        "Isolation Forest": (s_if, s_if_n),
        "Autoencoder": (s_ae, s_ae_n),
        "rf_prob": rf.predict_proba(Xte)[:, 1],
        "rf_imp": pd.Series(rf.feature_importances_, index=Xte.columns),
        "n_treino": len(Xn), "n_teste": len(Xte),
    }


def metricas_limiar(yte, pred):
    tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
    return {
        "recall": recall_score(yte, pred, zero_division=0),
        "prec": precision_score(yte, pred, zero_division=0),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def cartao_modelo(titulo, yte, score, prob_ou_pred, legenda_extra=""):
    """Mostra AUC, recall, precisão, contagens e (opcional) histograma."""
    pred = prob_ou_pred
    m = metricas_limiar(yte, pred)
    st.subheader(titulo)
    m1, m2, m3 = st.columns(3)
    m1.metric("AUC", f"{roc_auc_score(yte, score):.2f}", help="0.5 = aleatório, 1.0 = perfeito")
    m2.metric("Falhas apanhadas", f"{m['recall']:.0%}")
    m3.metric("Alarmes certos", f"{m['prec']:.0%}")
    st.caption(
        f"Falhas detetadas: {m['tp']} | Falhas perdidas: {m['fn']} | "
        f"Falsos alarmes: {m['fp']} | Normais corretos: {m['tn']}" + legenda_extra
    )


def mostrar_tabular(df, rotulo, feats, percentil, derivadas, mapa, usar_fisicas):
    y = df[rotulo].astype(int)
    if y.nunique() < 2 or y.value_counts().min() < 5:
        st.error("A coluna de falha precisa de pelo menos 5 exemplos de cada classe (0 e 1).")
        return

    X = df[feats].astype(float)
    if usar_fisicas:
        extra = features_fisicas(df, mapa)
        if extra.shape[1]:
            X = pd.concat([X, extra], axis=1)
            st.success("Features físicas criadas: " + ", ".join(extra.columns))
        else:
            st.warning("Nenhuma feature física criada: mapeie as colunas na barra lateral.")
    if derivadas and X.shape[1] > 12:
        st.warning(f"{X.shape[1]} variáveis geram {X.shape[1] * (X.shape[1] - 1)} derivadas: pode ser lento e ruidoso.")

    r = analisar_tabular(X, y, derivadas)
    yte = r["yte"]
    st.info(
        f"Treino apenas com **{r['n_treino']}** linhas normais. "
        f"Teste com **{r['n_teste']}** linhas ({int(yte.sum())} falhas reais) que o modelo nunca viu."
    )

    # --- métricas por modelo (limiar = percentil dos scores normais de treino) ---
    cols = st.columns(3)
    limiares = {}
    for col, nome in zip(cols[:2], ["Isolation Forest", "Autoencoder"]):
        score, score_n = r[nome]
        lim = np.percentile(score_n, percentil)
        limiares[nome] = lim
        with col:
            cartao_modelo(nome, yte, score, (score > lim).astype(int))
            fig = go.Figure()
            fig.add_trace(go.Histogram(x=np.log10(score[yte == 0]), name="Normal", opacity=0.6, nbinsx=50))
            fig.add_trace(go.Histogram(x=np.log10(score[yte == 1]), name="Falha real", opacity=0.6, nbinsx=50))
            fig.add_vline(x=np.log10(lim), line_dash="dash", line_color="red", annotation_text="Limiar")
            fig.update_layout(barmode="overlay", height=280, xaxis_title="log10(score de anomalia)",
                              margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.35))
            grafico(fig)
    with cols[2]:
        cartao_modelo("Random Forest (supervisionado)", yte, r["rf_prob"], (r["rf_prob"] >= 0.5).astype(int))
        st.caption("Referência: usa os rótulos de falha no treino, algo que o método não supervisionado dispensa.")
        imp = r["rf_imp"].sort_values().tail(8)
        fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h"))
        fig.update_layout(height=280, xaxis_title="Importância das variáveis (RF)", margin=dict(l=10, r=10, t=10, b=10))
        grafico(fig)

    # --- curva precisão x recall + limiar sugerido ---
    st.subheader("Precisão × Recall e escolha do limiar")
    fig = go.Figure()
    for nome, score in [("Isolation Forest", r["Isolation Forest"][0]),
                        ("Autoencoder", r["Autoencoder"][0]),
                        ("Random Forest", r["rf_prob"])]:
        p, rc, _ = precision_recall_curve(yte, score)
        ap = average_precision_score(yte, score)
        fig.add_trace(go.Scatter(x=rc, y=p, mode="lines", name=f"{nome} (AP={ap:.2f})"))
    for nome in ["Isolation Forest", "Autoencoder"]:
        m = metricas_limiar(yte, (r[nome][0] > limiares[nome]).astype(int))
        fig.add_trace(go.Scatter(x=[m["recall"]], y=[m["prec"]], mode="markers",
                                 marker=dict(size=11, symbol="x"), name=f"{nome}: limiar atual"))
    fig.add_hline(y=yte.mean(), line_dash="dot", line_color="gray", annotation_text="Aleatório")
    fig.update_layout(height=380, xaxis_title="Recall (falhas apanhadas)", yaxis_title="Precisão (alarmes certos)",
                      margin=dict(l=10, r=10, t=10, b=10))
    grafico(fig)

    grelha = np.arange(80, 99.95, 0.5)
    sug = []
    for nome in ["Isolation Forest", "Autoencoder"]:
        score, score_n = r[nome]
        f1 = []
        for p in grelha:
            m = metricas_limiar(yte, (score > np.percentile(score_n, p)).astype(int))
            f1.append(0 if m["prec"] + m["recall"] == 0 else 2 * m["prec"] * m["recall"] / (m["prec"] + m["recall"]))
        sug.append(f"**{nome}**: percentil ≈ {grelha[int(np.argmax(f1))]:.1f} (F1 = {max(f1):.2f})")
    st.caption(
        "Percentil que maximiza o F1 no conjunto de teste, " + " · ".join(sug) + ". "
        "Atenção: escolher o limiar com rótulos do teste é otimista; em produção valide noutro conjunto."
    )

    # --- variáveis que mais se desviam ---
    st.subheader("Que variáveis mais se desviam nas falhas?")
    z = np.abs(r["Z"])
    dev = pd.Series(z[yte == 1].mean(axis=0) / z[yte == 0].mean(axis=0), index=r["cols"]).sort_values().tail(8)
    fig = go.Figure(go.Bar(x=dev.values, y=dev.index, orientation="h"))
    fig.update_layout(height=300, xaxis_title="Desvio médio nas falhas / desvio médio nas linhas normais (1 = igual)",
                      margin=dict(l=10, r=10, t=10, b=10))
    grafico(fig)
    st.caption(
        "Nota: este dataset não tem dimensão temporal (cada linha é uma máquina/ciclo independente), "
        "por isso serve para validar o método, não para mostrar a evolução ao longo do tempo."
    )

# ----------------------------------------------------------------------------
# 3. INTERFACE
# ----------------------------------------------------------------------------
st.title("🛢️ Deteção de Anomalias em Equipamentos — Oil & Gas")
st.caption(
    "Manutenção preditiva: o modelo aprende o comportamento normal do equipamento "
    "e alerta quando os sensores se desviam dele. Sem necessidade de dados de falhas rotulados."
)

with st.sidebar:
    st.header("1. Dados")
    origem = st.radio("Origem", ["Simular bomba centrífuga", "Carregar ficheiro (CSV/Excel)", "Dataset tabular com rótulo de falha"])

    dados, col_tempo_info, tabular = None, None, None
    if origem.startswith("Simular"):
        n = st.slider("Nº de leituras (10 min cada)", 1000, 6000, 3000, 250)
        tipo = st.selectbox("Tipo de falha", FALHAS)
        inicio = st.slider("Início da falha (% da série)", 40, 90, 65) / 100
        sev = st.slider("Severidade", 0.3, 2.0, 1.0, 0.1)
        ruido = st.slider("Ruído dos sensores", 0.5, 3.0, 1.0, 0.1)
        seed = st.number_input("Semente aleatória", value=42, step=1)
        dados = simular_bomba(n, ruido, tipo, inicio, sev, int(seed))
    elif origem.startswith("Dataset tabular"):
        ficheiro_t = st.file_uploader("CSV com sensores + coluna de falha (0/1)", type=["csv", "xlsx", "xls"], key="tab")
        if ficheiro_t is not None:
            df_t = ler_ficheiro(ficheiro_t)
            binarias = [c for c in df_t.columns if df_t[c].dropna().nunique() == 2]
            rotulo = st.selectbox("Coluna de falha (0/1)", binarias, index=0 if binarias else None)
            candidatas = [
                c for c in df_t.select_dtypes("number").columns
                if c != rotulo and df_t[c].nunique() > 2 and df_t[c].nunique() < len(df_t)
            ]
            feats = st.multiselect("Variáveis de sensores", candidatas, default=candidatas)
            fisicas = st.checkbox(
                "Criar features físicas (ΔT, potência, esforço)", value=True,
                help="Captam relações físicas do equipamento (ex.: potência = torque x velocidade angular).",
            )
            mapa = {}
            if fisicas:
                with st.expander("Mapear colunas para as features físicas"):
                    nums = list(df_t.select_dtypes("number").columns)
                    for chave, (nome, palavras) in PAPEIS_FISICOS.items():
                        sugerida = adivinhar_coluna(nums, palavras)
                        opcoes = ["(nenhuma)"] + nums
                        escolha_col = st.selectbox(
                            nome, opcoes, index=opcoes.index(sugerida) if sugerida else 0, key=f"fis_{chave}"
                        )
                        mapa[chave] = None if escolha_col == "(nenhuma)" else escolha_col
                    st.caption("Potência assume torque em Nm e rotação em rpm.")
            deriv = st.checkbox(
                "Criar variáveis derivadas genéricas (todos os pares)", value=False,
                help="Gera muitas variáveis e pode adicionar ruído. Prefira as features físicas.",
            )
            perc_t = st.slider("Percentil do limiar (tabular)", 90.0, 99.5, 95.0, 0.5)
            if rotulo and feats:
                tabular = (df_t, rotulo, feats, perc_t, deriv, mapa, fisicas)
    else:
        st.download_button("⬇️ Descarregar modelo CSV", modelo_csv(), "modelo_dados.csv", "text/csv")
        ficheiro = st.file_uploader("Ficheiro com leituras de sensores", type=["csv", "xlsx", "xls"])
        if ficheiro is not None:
            bruto = ler_ficheiro(ficheiro)
            col_tempo = st.selectbox("Coluna de tempo (opcional)", ["(nenhuma)"] + list(bruto.columns))
            if col_tempo != "(nenhuma)":
                bruto[col_tempo] = pd.to_datetime(bruto[col_tempo], errors="coerce")
                bruto = bruto.dropna(subset=[col_tempo]).sort_values(col_tempo).set_index(col_tempo)
            numericas = bruto.select_dtypes("number").columns.tolist()
            sensores = st.multiselect("Sensores a usar", numericas, default=[c for c in numericas if c != "falha_real"])
            metodo = st.selectbox(
                "Valores em falta",
                ["Interpolação linear", "Último valor válido (forward fill)", "Mediana da coluna", "Remover linhas"],
            )
            if sensores:
                cols = sensores + (["falha_real"] if "falha_real" in bruto.columns else [])
                faltas = bruto[sensores].isna().mean() * 100
                if faltas.sum() > 0:
                    st.caption("% de valores em falta: " + ", ".join(f"{k}: {v:.1f}%" for k, v in faltas.items() if v > 0))
                dados = tratar_em_falta(bruto[cols], metodo)

    st.header("2. Modelo")
    pct_treino = st.slider("Período inicial considerado normal (%)", 10, 70, 40)
    janela = st.slider("Janela móvel (nº de leituras)", 1, 30, 6, help="1 = sem features temporais")
    percentil = st.slider("Percentil do limiar", 95.0, 99.9, 99.5, 0.1)
    critico = st.slider("Razão para estado crítico", 1.5, 10.0, 3.0, 0.5)
    consecutivos = st.slider("Leituras consecutivas para alarme", 1, 10, 4, help="Reduz falsos alarmes")
    modelo = st.selectbox("Detetor", ["Combinado (AE + IF)", "Autoencoder", "Isolation Forest"])

if origem.startswith("Dataset tabular"):
    if tabular is None:
        st.info("👈 Carregue um CSV com colunas de sensores e uma coluna de falha 0/1.")
    else:
        mostrar_tabular(*tabular)
    st.stop()

if dados is None or dados.shape[1] == 0 or len(dados) < 200:
    st.info("👈 Escolha uma origem de dados na barra lateral (mínimo de 200 leituras).")
    st.stop()

sensores_modelo = [c for c in dados.columns if c != "falha_real"]
n_treino = int(len(dados) * pct_treino / 100)
scores, contrib = analisar(dados[sensores_modelo], n_treino, janela, percentil, MODELO_SEED)

if modelo == "Autoencoder":
    razao = scores["razao_ae"]
elif modelo == "Isolation Forest":
    razao = scores["razao_if"]
else:
    razao = scores[["razao_ae", "razao_if"]].mean(axis=1)

excede = (razao >= 1).astype(int)
alarme = excede.rolling(consecutivos).min().fillna(0).astype(bool)

# ---------------- KPIs ----------------
ultimo = razao.iloc[-1]
primeiro_alarme = alarme.iloc[n_treino:][alarme.iloc[n_treino:]].index
k1, k2, k3, k4 = st.columns(4)
k1.metric("Estado atual", estado(ultimo, critico))
k2.metric("Índice de anomalia (último)", f"{ultimo:.2f}x", help="1.0 = limiar. Acima disso, comportamento fora do normal.")
k3.metric("Leituras em alarme", f"{int(alarme.iloc[n_treino:].sum())}")
k4.metric("Primeiro alarme", str(primeiro_alarme[0]) if len(primeiro_alarme) else "—")

if "falha_real" in dados.columns and dados["falha_real"].sum() > 0:
    real = dados["falha_real"].astype(bool)
    ini_falha = real[real].index[0]
    teste = slice(n_treino, None)
    tp = int((alarme.iloc[teste] & real.iloc[teste]).sum())
    fp = int((alarme.iloc[teste] & ~real.iloc[teste]).sum())
    fn = int((~alarme.iloc[teste] & real.iloc[teste]).sum())
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn) if tp + fn else 0
    atraso = None
    apos = alarme.loc[ini_falha:]
    if apos.any():
        atraso = apos[apos].index[0] - ini_falha
    c1, c2, c3 = st.columns(3)
    c1.metric("Precisão", f"{prec:.0%}")
    c2.metric("Recall (falhas detetadas)", f"{rec:.0%}")
    c3.metric("Tempo até ao 1.º alarme após início da falha", str(atraso) if atraso is not None else "não detetada")

aba1, aba2, aba3, aba4 = st.tabs(["📈 Monitorização", "🎯 Índice de anomalia", "🔎 Diagnóstico por sensor", "🗂️ Dados e exportação"])

# ---------------- Aba 1 ----------------
with aba1:
    escolha = st.multiselect("Sensores", sensores_modelo, default=sensores_modelo[:6])
    if escolha:
        fig = make_subplots(rows=len(escolha), cols=1, shared_xaxes=True, vertical_spacing=0.03,
                            subplot_titles=[SENSORES_SIM.get(c, c) for c in escolha])
        for i, c in enumerate(escolha, start=1):
            fig.add_trace(go.Scattergl(x=dados.index, y=dados[c], mode="lines", line=dict(width=1), name=c, showlegend=False), row=i, col=1)
            pts = dados[c][alarme]
            fig.add_trace(go.Scattergl(x=pts.index, y=pts, mode="markers", marker=dict(color="red", size=4), name="Alarme", showlegend=(i == 1)), row=i, col=1)
        fig.add_vrect(x0=dados.index[0], x1=dados.index[n_treino - 1], fillcolor="green", opacity=0.07, line_width=0)
        fig.update_layout(height=180 * len(escolha) + 80, margin=dict(l=10, r=10, t=40, b=10))
        grafico(fig)
        st.caption("Zona verde = período usado para aprender o comportamento normal. Pontos vermelhos = alarmes.")

# ---------------- Aba 2 ----------------
with aba2:
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=razao.index, y=razao, mode="lines", name="Índice de anomalia"))
    fig.add_hline(y=1, line_dash="dash", line_color="orange", annotation_text="Limiar (atenção)")
    fig.add_hline(y=critico, line_dash="dash", line_color="red", annotation_text="Crítico")
    fig.add_vrect(x0=dados.index[0], x1=dados.index[n_treino - 1], fillcolor="green", opacity=0.07, line_width=0)
    if "falha_real" in dados.columns and dados["falha_real"].sum() > 0:
        fig.add_vline(x=dados.index[dados["falha_real"].astype(bool).argmax()], line_color="black", line_dash="dot",
                      annotation_text="Início real da falha")
    fig.update_yaxes(title="Erro / limiar", type="log")
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10))
    grafico(fig)
    st.markdown(
        "O índice é o desvio do comportamento normal dividido pelo limiar aprendido nos dados de treino. "
        "**Abaixo de 1** o equipamento está normal; acima, aumenta a gravidade."
    )

# ---------------- Aba 3 ----------------
with aba3:
    em_alarme = alarme.values[n_treino:]
    pos = n_treino + int(np.argmax(em_alarme)) if em_alarme.any() else len(dados) - 1
    i = st.slider("Instante a analisar (posição na série)", 0, len(dados) - 1, int(pos))
    inst = dados.index[i]
    c = contrib.iloc[max(i - 2, 0): i + 1].mean()
    pesos = (c / c.sum() * 100).sort_values()
    normal_ref = contrib.iloc[:n_treino].mean()
    vezes = (c / normal_ref.replace(0, np.nan)).sort_values()

    st.write(f"**Instante:** {inst} — **Estado:** {estado(razao.iloc[i], critico)} ({razao.iloc[i]:.2f}x)")
    fig = go.Figure(go.Bar(x=pesos.values, y=[SENSORES_SIM.get(k, k) for k in pesos.index], orientation="h"))
    fig.update_layout(height=320, xaxis_title="% da contribuição para o erro", margin=dict(l=10, r=10, t=10, b=10))
    grafico(fig)

    top = pesos.index[-1]
    v = vezes.get(top, np.nan)
    txt_vezes = f", cerca de {v:.1f}x o erro habitual" if np.isfinite(v) else ""
    st.success(
        f"Sensor que mais contribui: **{SENSORES_SIM.get(top, top)}** "
        f"({pesos.iloc[-1]:.0f}% do desvio{txt_vezes}). "
        "É por aqui que a equipa de manutenção deve começar a inspeção."
    )

# ---------------- Aba 4 ----------------
with aba4:
    saida = dados.copy()
    saida["indice_anomalia"] = razao
    saida["alarme"] = alarme.astype(int)
    saida["estado"] = [estado(v, critico) for v in razao]
    tabela(saida.tail(500))
    buf = io.StringIO()
    saida.to_csv(buf)
    st.download_button("⬇️ Exportar resultados (CSV)", buf.getvalue().encode("utf-8"), "resultados_anomalias.csv", "text/csv")