# ============================================================
# Serie de Fourier en senos de medio intervalo — f(x) = x, 0 < x < pi
# App interactiva con Streamlit
# Asignatura: Ecuaciones Diferenciales — ISC
#
# Ejecutar con:  streamlit run Fourier.py
# Requiere:      pip install streamlit numpy matplotlib pandas
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Serie de Fourier en senos", layout="wide")

st.title("Serie de Fourier en senos de medio intervalo")
st.markdown(
    r"""
Aproximación de la utilización del CPU modelada por $f(x) = x$ en $0 < x < \pi$
mediante su **serie de senos de medio intervalo**:

$$f(x) \approx S_N(x) = \sum_{n=1}^{N} \frac{2(-1)^{n+1}}{n}\,\sin(nx)$$
"""
)

# ---------------- Entradas (barra lateral) ----------------
st.sidebar.header("Parámetros de entrada")

# Número de términos de la serie
N = st.sidebar.slider("Número de términos (N)", min_value=1, max_value=100, value=10)

# Intervalo de evaluación
col_a, col_b = st.sidebar.columns(2)
x_min = col_a.number_input("x mínimo", value=0.0, step=0.5)
x_max = col_b.number_input("x máximo", value=float(np.pi), step=0.5)

# Número de puntos para la gráfica
puntos = st.sidebar.slider("Puntos para la gráfica", min_value=50, max_value=2000, value=500, step=50)

if x_max <= x_min:
    st.error("El límite superior del intervalo debe ser mayor que el inferior.")
    st.stop()


# ---------------- Cálculo ----------------
def coeficiente_bn(n: int) -> float:
    """b_n = 2(-1)^(n+1)/n, obtenido de b_n = (2/pi) * integral de x*sin(nx) en (0, pi)."""
    return 2.0 * (-1) ** (n + 1) / n


def serie_senos(x: np.ndarray, n_terminos: int) -> np.ndarray:
    """Suma parcial S_N(x) de la serie de senos."""
    s = np.zeros_like(x)
    for n in range(1, n_terminos + 1):
        s += coeficiente_bn(n) * np.sin(n * x)
    return s


x = np.linspace(x_min, x_max, puntos)
f_original = x  # f(x) = x (valida dentro de (0, pi); fuera se compara con la recta)
aproximacion = serie_senos(x, N)

# ---------------- Gráfica comparativa ----------------
col1, col2 = st.columns([2, 1])

with col1:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x, f_original, "k", lw=2, label="f(x) = x (original)")
    ax.plot(x, aproximacion, "tab:blue", lw=1.6, label=f"S_{N}(x) — {N} términos")
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title("Función original vs. aproximación de Fourier")
    st.pyplot(fig)

    # Error de aproximación
    error = np.abs(f_original - aproximacion)
    fig2, ax2 = plt.subplots(figsize=(9, 2.5))
    ax2.plot(x, error, "tab:red", lw=1.2)
    ax2.set_title("Error absoluto |f(x) − S_N(x)|")
    ax2.grid(alpha=0.3)
    st.pyplot(fig2)

with col2:
    st.subheader("Coeficientes calculados")
    tabla = pd.DataFrame(
        {
            "n": range(1, N + 1),
            "b_n": [coeficiente_bn(n) for n in range(1, N + 1)],
        }
    )
    st.dataframe(tabla.style.format({"b_n": "{:.6f}"}), height=380, use_container_width=True)

    st.metric("Error máximo en el intervalo", f"{np.max(np.abs(f_original - aproximacion)):.4f}")
    st.metric("Error promedio", f"{np.mean(np.abs(f_original - aproximacion)):.4f}")

st.markdown(
    """
**Observación:** al aumentar N la aproximación mejora en el interior del intervalo,
pero cerca de x = π persiste una oscilación que no desaparece (fenómeno de Gibbs),
porque la extensión impar periódica de f presenta una discontinuidad de salto en ese punto.
"""
)
