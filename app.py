import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(
    page_title="Bank Marketing Predictor | Grupo 12 - USS",
    layout="wide",
    initial_sidebar_state="expanded",
)

SEED = 12
NUM_FEATURES = [
    "age",
    "balance",
    "day",
    "campaign",
    "pdays",
    "previous",
    "was_previously_contacted",
    "balance_to_age_ratio",
    "total_contacts_intensity",
]
CAT_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
]
REQUIRED_RAW_COLS = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "balance",
    "housing",
    "loan",
    "contact",
    "day",
    "month",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
]


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()
    d["was_previously_contacted"] = (d["pdays"] != -1).astype(int)
    d["balance_to_age_ratio"] = d["balance"] / (d["age"] + 1.0)
    d["total_contacts_intensity"] = d["campaign"] + d["previous"]
    return d


@st.cache_resource(show_spinner="Cargando modelo predictivo del Grupo 12...")
def load_or_train_bundle():
    if os.path.exists("model_bundle.joblib"):
        return joblib.load("model_bundle.joblib")

    if not os.path.exists("bank-full.csv"):
        raise FileNotFoundError(
            "No se encontró ni 'model_bundle.joblib' ni 'bank-full.csv' en el directorio raíz."
        )

    df = pd.read_csv("bank-full.csv", sep=";")
    df_work, _ = train_test_split(df, train_size=0.80, stratify=df["y"], random_state=SEED)
    df_work = df_work.reset_index(drop=True)
    df_clean = df_work.drop(columns=["duration"]).copy()
    df_fe = engineer_features(df_clean)

    X = df_fe.drop(columns=["y"])
    y = (df_fe["y"] == "yes").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )

    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ]
    )

    base_model = Pipeline(
        [("prep", preprocessor), ("clf", DecisionTreeClassifier(max_depth=3, random_state=SEED))]
    )
    base_model.fit(X_train, y_train)

    lr_model = Pipeline(
        [
            ("prep", preprocessor),
            ("clf", LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced", random_state=SEED)),
        ]
    )
    lr_model.fit(X_train, y_train)

    best_rf = Pipeline(
        [
            ("prep", preprocessor),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=14,
                    min_samples_leaf=15,
                    class_weight="balanced",
                    random_state=SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    best_rf.fit(X_train, y_train)

    def _metrics(name, m):
        p = m.predict(X_test)
        pr = m.predict_proba(X_test)[:, 1]
        return {
            "Modelo": name,
            "ROC-AUC": round(roc_auc_score(y_test, pr), 4),
            "PR-AUC": round(average_precision_score(y_test, pr), 4),
            "Precision_yes": round(precision_score(y_test, p), 4),
            "Recall_yes": round(recall_score(y_test, p), 4),
            "F1_yes": round(f1_score(y_test, p), 4),
            "Accuracy": round((p == y_test).mean(), 4),
        }

    y_prob_rf = best_rf.predict_proba(X_test)[:, 1]
    y_pred_rf = (y_prob_rf >= 0.50).astype(int)
    cm = confusion_matrix(y_test, y_pred_rf)
    ohe_names = list(
        best_rf.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(CAT_FEATURES)
    )
    imp = pd.Series(
        best_rf.named_steps["clf"].feature_importances_, index=NUM_FEATURES + ohe_names
    ).sort_values(ascending=False)

    return {
        "model": best_rf,
        "baseline_metrics": _metrics("1. Línea Base (DecisionTree depth=3)", base_model),
        "lr_metrics": _metrics("2. Alternativo 1 (LogisticRegression C=0.1)", lr_model),
        "rf_metrics": _metrics("3. Alternativo 2 (RandomForest depth=14)", best_rf),
        "confusion_matrix": cm.tolist(),
        "feature_importances": imp.head(15).to_dict(),
        "test_probs": y_prob_rf.tolist(),
        "test_y": y_test.tolist(),
        "test_meta": X_test[
            ["age", "job", "marital", "education", "balance", "housing", "loan", "contact", "month", "campaign", "poutcome"]
        ].to_dict(orient="records"),
        "seed": SEED,
    }


try:
    bundle = load_or_train_bundle()
except Exception as exc:
    st.error(f"Error crítico al inicializar el modelo: {exc}")
    st.stop()

model = bundle["model"]
df_test = pd.DataFrame(bundle["test_meta"])
df_test["y_true"] = bundle["test_y"]
df_test["prob_yes"] = bundle["test_probs"]

# --- HEADER & BUSINESS CONTEXT (Req. 9.6) ---
st.title("Priorización Inteligente de Campañas de Depósitos a Plazo")
st.caption(
    "Universidad San Sebastián | Introducción a la Ciencia de Datos — Solemne III | Grupo 12 (Semilla = 12) | Metodología CRISP-DM 1.0"
)

with st.expander("Contexto de Negocio, Fuente de Datos y Hallazgo Operativo (Requisito 9.6)", expanded=True):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            "**Usuario y Decisión (Req. 1.2–1.3):**  \n"
            "Diseñado para el **Jefe de Campañas de Telemarketing Bancario**, con el fin de decidir **a qué clientes priorizar y contactar primero** en campañas salientes de depósitos a plazo fijo."
        )
    with c2:
        st.markdown(
            "**Fuente de Datos (Req. 2.2):**  \n"
            "Repositorio UCI *Bank Marketing* (`bank-full.csv`, Moro et al., 2011; $N = 45.211$ registros reales; muestra estratificada 80% = $36.168$, prueba reservada = $10.851$). Se excluyó `duration` para evitar fuga de información."
        )
    with c3:
        st.markdown(
            "**Hallazgo e Implicación (Req. 7.1–7.2):**  \n"
            "Al contactar solo al **Top 20%** de clientes con mayor probabilidad predicha, la tasa de conversión sube de **11,69% a 34,38% (Lift 2,94x)**, capturando el **58,79%** de todas las suscripciones con un quinto del esfuerzo operativo."
        )

# --- SIDEBAR EXPLORATION CONTROLS (Req. 9.6: >= 2 controls updating charts & KPIs) ---
st.sidebar.header("Controles de Exploración")
st.sidebar.markdown("Ajuste los filtros y el umbral de decisión para simular estrategias de contacto:")

threshold = st.sidebar.slider(
    "1. Umbral de probabilidad de suscripción (corte)",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05,
    help="Clientes con probabilidad >= umbral se clasifican como 'Sí suscribe' (prioritarios para llamada).",
)

contact_options = sorted(df_test["contact"].unique().tolist())
selected_contacts = st.sidebar.multiselect(
    "2. Canal de contacto",
    options=contact_options,
    default=contact_options,
)

poutcome_options = sorted(df_test["poutcome"].unique().tolist())
selected_poutcomes = st.sidebar.multiselect(
    "3. Resultado campaña previa (poutcome)",
    options=poutcome_options,
    default=poutcome_options,
)

age_min, age_max = int(df_test["age"].min()), int(df_test["age"].max())
selected_age = st.sidebar.slider(
    "4. Rango de edad del cliente (años)",
    min_value=age_min,
    max_value=age_max,
    value=(age_min, age_max),
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Repositorio GitHub:** [Ver código fuente](https://github.com/BlackMeett/Desarrollo-de-proyecto-de-dashboard-interactivo)")


if not selected_contacts or not selected_poutcomes:
    st.warning("Seleccione al menos una categoría en 'Canal de contacto' y 'Resultado campaña previa' para visualizar los resultados.")
    st.stop()

df_filtered = df_test[
    (df_test["contact"].isin(selected_contacts))
    & (df_test["poutcome"].isin(selected_poutcomes))
    & (df_test["age"].between(selected_age[0], selected_age[1]))
].copy()

if df_filtered.empty:
    st.warning("Ningún registro del conjunto de prueba coincide con los filtros actuales. Amplíe el rango de filtros.")
    st.stop()

df_filtered["y_pred"] = (df_filtered["prob_yes"] >= threshold).astype(int)

# Dynamic metrics on filtered slice
y_true_f = df_filtered["y_true"].values
y_pred_f = df_filtered["y_pred"].values
y_prob_f = df_filtered["prob_yes"].values

prec_f = precision_score(y_true_f, y_pred_f, zero_division=0)
rec_f = recall_score(y_true_f, y_pred_f, zero_division=0)
f1_f = f1_score(y_true_f, y_pred_f, zero_division=0)
auc_f = roc_auc_score(y_true_f, y_prob_f) if len(np.unique(y_true_f)) > 1 else float("nan")
calls_pct = (y_pred_f.mean()) * 100

tab1, tab2, tab3 = st.tabs(
    [
        "1. Evaluación del Modelo y Exploración",
        "2. Predicción Individual (Formulario)",
        "3. Predicción por Lotes (Carga CSV)",
    ]
)

with tab1:
    st.subheader("Desempeño en Conjunto de Prueba Reservado (N = 10.851)")
    st.markdown(
        "El modelo elegido es **Random Forest Balanceado** (`n_estimators=250`, `max_depth=14`, `min_samples_leaf=15`, `random_state=12`). "
        "Con umbral estándar **0,50** sobre todo el conjunto de prueba obtiene **ROC-AUC = 0,7846**, **PR-AUC = 0,4214**, "
        "**Precisión (Sí) = 34,60%**, **Recall (Sí) = 58,71%** y **F1 (Sí) = 0,4354**."
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Registros Filtrados", f"{len(df_filtered):,}", f"Base: {y_true_f.mean()*100:.1f}% sí")
    k2.metric("ROC-AUC (Segmento)", f"{auc_f:.4f}" if not np.isnan(auc_f) else "N/A", "Ref. Global: 0.7846")
    k3.metric("Precisión Clase 'Sí'", f"{prec_f*100:.2f}%", f"Umbral: {threshold:.2f}")
    k4.metric("Recall Clase 'Sí'", f"{rec_f*100:.2f}%", f"Priorizados: {calls_pct:.1f}%")
    k5.metric("F1-Score Clase 'Sí'", f"{f1_f:.4f}", "Balance Prec/Rec")

    col_left, col_right = st.columns(2)

    with col_left:
        cm_dyn = confusion_matrix(y_true_f, y_pred_f, labels=[0, 1])
        fig_cm = px.imshow(
            cm_dyn,
            text_auto=True,
            x=["Predicho: No (0)", "Predicho: Sí (1)"],
            y=["Real: No (0)", "Real: Sí (1)"],
            color_continuous_scale="Blues",
            labels=dict(x="Clasificación del Modelo", y="Estado Real del Cliente", color="Clientes"),
            title=f"Matriz de Confusión Dinámica (Umbral = {threshold:.2f})",
        )
        fig_cm.update_layout(height=390, coloraxis_showscale=False)
        st.plotly_chart(fig_cm, use_container_width=True)
        st.caption(
            "Interpretación: Los Verdaderos Positivos (abajo-derecha) son clientes captados eficientemente. "
            "Bajar el umbral aumenta el Recall (captura más suscriptores) a costa de realizar más llamadas (Falsos Positivos)."
        )

    with col_right:
        imp_dict = bundle["feature_importances"]
        df_imp = pd.DataFrame(
            {"Variable": list(imp_dict.keys()), "Importancia (%)": [v * 100 for v in imp_dict.values()]}
        ).sort_values("Importancia (%)", ascending=True)
        fig_imp = px.bar(
            df_imp.tail(12),
            x="Importancia (%)",
            y="Variable",
            orientation="h",
            color="Importancia (%)",
            color_continuous_scale="Teal",
            title="Top 12 Variables Explicativas (Importancia Gini - Random Forest)",
        )
        fig_imp.update_layout(height=390, coloraxis_showscale=False, yaxis_title="Atributo")
        st.plotly_chart(fig_imp, use_container_width=True)
        st.caption(
            "Limitación: La importancia Gini mide contribución a la reducción de impureza, no causalidad directa. "
            "Los datos históricos (2008–2010) reflejan tasas de interés europeas de ese período."
        )

    st.markdown("---")
    st.subheader("Comparativa de Modelos (Conjunto de Prueba, Umbral 0,50) y Distribución de Probabilidades")
    col_t1, col_t2 = st.columns([1.15, 1])
    with col_t1:
        df_comp = pd.DataFrame(
            [bundle["baseline_metrics"], bundle["lr_metrics"], bundle["rf_metrics"]]
        )
        st.dataframe(df_comp, use_container_width=True, hide_index=True)
        st.info(
            "**Decisión de Selección (Req. 5.3):** Se selecciona **Random Forest Balanceado** porque logra el mayor "
            "ROC-AUC (**0,7846**), PR-AUC (**0,4214**) y F1 (**0,4354**), superando ampliamente a la Línea Base (ROC-AUC 0,6318)."
        )
    with col_t2:
        df_filtered["Estado Real"] = df_filtered["y_true"].map({0: "No suscribe (0)", 1: "Sí suscribe (1)"})
        fig_hist = px.histogram(
            df_filtered,
            x="prob_yes",
            color="Estado Real",
            nbins=30,
            barmode="overlay",
            opacity=0.65,
            color_discrete_map={"No suscribe (0)": "#4A6FE3", "Sí suscribe (1)": "#10B981"},
            labels={"prob_yes": "Probabilidad predicha de suscripción"},
            title="Distribución de Probabilidades Predichas en Segmento Filtrado",
        )
        fig_hist.add_vline(x=threshold, line_dash="dash", line_color="red", annotation_text=f"Corte {threshold:.2f}")
        fig_hist.update_layout(height=320)
        st.plotly_chart(fig_hist, use_container_width=True)

with tab2:
    st.subheader("Simulador de Contacto Individual (Requisito 9.3 y 9.4)")
    st.markdown("Ingrese las características disponibles **antes de realizar la llamada** para evaluar si conviene priorizar al cliente:")

    with st.form("single_client_form"):
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            age_in = st.number_input("Edad (años)", min_value=18, max_value=100, value=42, step=1)
            job_in = st.selectbox(
                "Ocupación (job)",
                ["management", "technician", "entrepreneur", "blue-collar", "unknown", "retired", "admin.", "services", "self-employed", "unemployed", "housemaid", "student"],
            )
            marital_in = st.selectbox("Estado civil (marital)", ["married", "single", "divorced"])
            education_in = st.selectbox("Nivel educacional (education)", ["tertiary", "secondary", "primary", "unknown"])
            balance_in = st.number_input("Saldo promedio anual (€)", min_value=-20000, max_value=200000, value=1850, step=100)

        with fc2:
            default_in = st.selectbox("¿Crédito en mora? (default)", ["no", "yes"])
            housing_in = st.selectbox("¿Crédito hipotecario? (housing)", ["no", "yes"])
            loan_in = st.selectbox("¿Préstamo personal? (loan)", ["no", "yes"])
            contact_in = st.selectbox("Canal de contacto (contact)", ["cellular", "telephone", "unknown"])
            day_in = st.number_input("Día del mes previsto (1–31)", min_value=1, max_value=31, value=15, step=1)

        with fc3:
            month_in = st.selectbox(
                "Mes de contacto (month)",
                ["may", "jun", "jul", "aug", "oct", "nov", "dec", "jan", "feb", "mar", "apr", "sep"],
            )
            campaign_in = st.number_input("Contactos en esta campaña (campaign)", min_value=1, max_value=60, value=1, step=1)
            pdays_in = st.number_input("Días desde contacto previo (-1 = nunca)", min_value=-1, max_value=900, value=-1, step=1)
            previous_in = st.number_input("Contactos en campañas previas (previous)", min_value=0, max_value=100, value=0, step=1)
            poutcome_in = st.selectbox("Resultado campaña previa (poutcome)", ["unknown", "success", "failure", "other"])

        submitted = st.form_submit_button("Evaluar Cliente")

    if submitted:
        # Explicit validation checks (Req. 9.4)
        errors = []
        if age_in < 18 or age_in > 100:
            errors.append("La edad debe estar entre 18 y 100 años.")
        if pdays_in == -1 and previous_in > 0:
            errors.append("Inconsistencia detectada: si 'pdays' es -1 (nunca contactado), 'previous' debe ser 0.")
        if pdays_in >= 0 and previous_in == 0:
            errors.append("Inconsistencia detectada: si 'pdays' >= 0, 'previous' debe ser al menos 1.")

        if errors:
            for err in errors:
                st.error(f"Dato inválido: {err} Corrija el campo y vuelva a presionar 'Evaluar Cliente'.")
        else:
            raw_row = pd.DataFrame(
                [
                    {
                        "age": int(age_in),
                        "job": job_in,
                        "marital": marital_in,
                        "education": education_in,
                        "default": default_in,
                        "balance": float(balance_in),
                        "housing": housing_in,
                        "loan": loan_in,
                        "contact": contact_in,
                        "day": int(day_in),
                        "month": month_in,
                        "campaign": int(campaign_in),
                        "pdays": int(pdays_in),
                        "previous": int(previous_in),
                        "poutcome": poutcome_in,
                    }
                ]
            )
            fe_row = engineer_features(raw_row)
            prob_pred = float(model.predict_proba(fe_row)[0, 1])
            pred_class = 1 if prob_pred >= threshold else 0

            res_col1, res_col2 = st.columns([1, 1.4])
            with res_col1:
                if pred_class == 1:
                    st.success(f"### PRIORIZAR LLAMADA (Clase: Sí suscribe)")
                else:
                    st.warning(f"### BAJA PRIORIDAD (Clase: No suscribe)")
                st.metric("Probabilidad Estimada de Suscripción", f"{prob_pred*100:.2f}%", f"Umbral activo: {threshold*100:.0f}%")
            with res_col2:
                st.markdown("**Variables derivadas calculadas automáticamente (Ingeniería IA, Req. 3.4):**")
                st.json(
                    {
                        "was_previously_contacted": int(fe_row["was_previously_contacted"].iloc[0]),
                        "balance_to_age_ratio": round(float(fe_row["balance_to_age_ratio"].iloc[0]), 2),
                        "total_contacts_intensity": int(fe_row["total_contacts_intensity"].iloc[0]),
                    }
                )

with tab3:
    st.subheader("Evaluación Masiva mediante Archivo CSV (Requisito 9.3 y 9.4)")
    st.markdown(
        "Suba un archivo `.csv` (separado por `;` o `,`) que contenga las **15 columnas predictoras** sin `duration`. "
        "Puede descargar una plantilla de ejemplo con 5 registros reales del conjunto de prueba:"
    )

    if all(c in df_test.columns for c in REQUIRED_RAW_COLS):
        sample_df = df_test[REQUIRED_RAW_COLS].head(5)
    elif os.path.exists("bank-full.csv"):
        sample_df = pd.read_csv("bank-full.csv", sep=";")[REQUIRED_RAW_COLS].head(5)
    else:
        sample_df = pd.DataFrame([
            {"age": 58, "job": "management", "marital": "married", "education": "tertiary", "default": "no", "balance": 2143, "housing": "yes", "loan": "no", "contact": "cellular", "day": 5, "month": "may", "campaign": 1, "pdays": -1, "previous": 0, "poutcome": "unknown"},
            {"age": 44, "job": "technician", "marital": "single", "education": "secondary", "default": "no", "balance": 29, "housing": "yes", "loan": "no", "contact": "cellular", "day": 15, "month": "aug", "campaign": 2, "pdays": 180, "previous": 2, "poutcome": "success"},
            {"age": 33, "job": "entrepreneur", "marital": "married", "education": "secondary", "default": "no", "balance": 2, "housing": "yes", "loan": "yes", "contact": "unknown", "day": 8, "month": "may", "campaign": 1, "pdays": -1, "previous": 0, "poutcome": "unknown"},
            {"age": 62, "job": "retired", "marital": "married", "education": "tertiary", "default": "no", "balance": 4520, "housing": "no", "loan": "no", "contact": "cellular", "day": 20, "month": "oct", "campaign": 1, "pdays": 92, "previous": 3, "poutcome": "success"},
            {"age": 29, "job": "admin.", "marital": "single", "education": "tertiary", "default": "no", "balance": 610, "housing": "no", "loan": "no", "contact": "cellular", "day": 12, "month": "jun", "campaign": 3, "pdays": -1, "previous": 0, "poutcome": "unknown"},
        ])
    sample_csv = sample_df.to_csv(sep=";", index=False).encode("utf-8")
    st.download_button(
        label="Descargar CSV de ejemplo (5 registros)",
        data=sample_csv,
        file_name="ejemplo_clientes_bank.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Seleccione archivo CSV de clientes", type=["csv"])
    if uploaded_file is not None:
        try:
            raw_bytes = uploaded_file.getvalue()
            if len(raw_bytes) == 0:
                st.error("El archivo CSV está vacío. Suba un archivo con encabezados y al menos una fila.")
            else:
                text_preview = raw_bytes.decode("utf-8", errors="replace")
                sep = ";" if text_preview.splitlines()[0].count(";") >= text_preview.splitlines()[0].count(",") else ","
                df_up = pd.read_csv(uploaded_file, sep=sep)

                if df_up.empty:
                    st.error("El archivo no contiene filas de datos.")
                else:
                    missing_cols = [c for c in REQUIRED_RAW_COLS if c not in df_up.columns]
                    if missing_cols:
                        st.error(
                            f"Faltan las siguientes columnas obligatorias en el CSV: `{', '.join(missing_cols)}`. "
                            "Descargue el CSV de ejemplo arriba para verificar los nombres exactos."
                        )
                    else:
                        df_sub = df_up[REQUIRED_RAW_COLS].copy()
                        if df_sub.isnull().any().any():
                            null_cols = df_sub.columns[df_sub.isnull().any()].tolist()
                            st.error(
                                f"Se detectaron valores nulos/vacíos en las columnas: `{', '.join(null_cols)}`. "
                                "Complete los valores o use `'unknown'` en variables categóricas antes de subir."
                            )
                        else:
                            num_check = ["age", "balance", "day", "campaign", "pdays", "previous"]
                            for nc in num_check:
                                df_sub[nc] = pd.to_numeric(df_sub[nc], errors="raise")

                            df_sub_fe = engineer_features(df_sub)
                            probs_batch = model.predict_proba(df_sub_fe)[:, 1]
                            preds_batch = np.where(probs_batch >= threshold, "yes", "no")

                            df_out = df_up.copy()
                            df_out["prob_suscripcion_%"] = np.round(probs_batch * 100, 2)
                            df_out["prediccion_clase"] = preds_batch
                            df_out["prioridad"] = np.where(probs_batch >= threshold, "Alta (Llamar)", "Baja")

                            st.success(
                                f"Se procesaron **{len(df_out):,} registros** correctamente. "
                                f"Clientes priorizados ('yes' con umbral {threshold:.2f}): **{(preds_batch == 'yes').sum():,}**."
                            )
                            st.dataframe(df_out, use_container_width=True)
                            out_csv = df_out.to_csv(sep=";", index=False).encode("utf-8")
                            st.download_button(
                                label="Descargar Resultados Predichos (.csv)",
                                data=out_csv,
                                file_name="predicciones_grupo12.csv",
                                mime="text/csv",
                            )
        except ValueError as ve:
            st.error(
                f"Error de formato numérico en el archivo CSV ({ve}). "
                "Verifique que columnas como `age`, `balance`, `day`, `campaign`, `pdays` y `previous` contengan solo números."
            )
        except Exception as ex:
            st.error(f"No se pudo procesar el archivo CSV: {ex}. Verifique la codificación UTF-8 y el separador (`;` o `,`).")
