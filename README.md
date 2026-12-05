# Dashboard Interactivo: Predicción de Suscripción a Depósitos a Plazo (Bank Marketing)

**Asignatura:** Introducción a la Ciencia de Datos — Universidad San Sebastián  
**Evaluación:** Solemne III (Unidad 3: Publicación de Modelos de Ciencia de Datos y Casos de Estudio)  
**Grupo:** 12 (`random_state = 12`)  
**Dataset:** UCI Machine Learning Repository — *Bank Marketing* (`bank-full.csv`, Moro et al., 2011)

---

## 1. Descripción del Proyecto
Esta aplicación web interactiva desarrollada en **Python con Streamlit y Plotly** comunica los resultados de un modelo de **clasificación supervisada (Random Forest Balanceado)** entrenado siguiendo la metodología **CRISP-DM 1.0** para apoyar al **Jefe de Campañas de Telemarketing Bancario** en la priorización de llamadas salientes de depósitos a plazo fijo.

* **Prevención de fuga de información:** Se excluyó explícitamente la variable `duration` (duración de llamada), ya que solo se conoce una vez finalizada la gestión telefónica.
* **Ingeniería de características:** Incorpora 3 atributos derivados (`was_previously_contacted`, `balance_to_age_ratio`, `total_contacts_intensity`).
* **Desempeño en prueba reservada ($N = 10.851$):** `ROC-AUC = 0.7846`, `PR-AUC = 0.4214`, `Precisión (Sí) = 34.60%` (Lift 2,94x en el Top 20%), `Recall (Sí) = 58.71%` y `F1 (Sí) = 0.4354`.

---

## 2. Estructura del Repositorio
```text
├── app.py                                 # Aplicación web interactiva en Streamlit + Plotly
├── bank-full.csv                          # Dataset original UCI (45.211 registros)
├── model_bundle.joblib                    # Modelo Random Forest entrenado y métricas de prueba
├── Solemne3_Grupo12_BankMarketing.ipynb   # Cuaderno Jupyter ejecutado con semilla = 12
├── requirements.txt                       # Dependencias de Python
└── README.md                              # Instrucciones de instalación y despliegue
```

---

## 3. Ejecución Local (Requisito 9.5)

1. **Clonar el repositorio y entrar a la carpeta:**
   ```bash
   git clone https://github.com/BlackMeett/Desarrollo-de-proyecto-de-dashboard-interactivo
   cd Desarrollo-de-proyecto-de-dashboard-interactivo
   ```
2. **Crear entorno virtual (opcional pero recomendado) e instalar dependencias:**
   ```bash
   python -m venv venv
   source venv/bin/activate        # En Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. **Ejecutar la aplicación Streamlit:**
   ```bash
   streamlit run app.py
   ```
4. Abrir en el navegador la dirección local indicada (por defecto `http://localhost:8501`).

---

## 4. Despliegue en Streamlit Community Cloud (Requisito 9.1)

1. Subir todos los archivos de este repositorio a un repositorio público en **GitHub**.
2. Ingresar a [share.streamlit.io](https://share.streamlit.io/) e iniciar sesión con GitHub.
3. Seleccionar **New app**, elegir el repositorio, rama `main` y archivo principal `app.py`.
4. Presionar **Deploy** y copiar la URL pública generada en la portada del informe escrito.
