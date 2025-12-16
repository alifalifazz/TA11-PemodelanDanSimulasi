import streamlit as st
import numpy as np
from scipy.integrate import solve_ivp
import time
import pandas as pd
import matplotlib.pyplot as plt

st.title("Simulasi Sistem Kaku - Robertson Reaction")

# Input user
solver = st.selectbox("Pilih Solver", ["RK45", "Radau"])
t_end = st.number_input("Waktu Akhir Simulasi", value=100.0)

y0 = [1.0, 0.0, 0.0]

def robertson(t, y):
    y1, y2, y3 = y
    return [
        -0.04*y1 + 1e4*y2*y3,
        0.04*y1 - 1e4*y2*y3 - 3e7*y2**2,
        3e7*y2**2
    ]

if st.button("Run Simulation"):
    start = time.time()
    
    sol = solve_ivp(
        robertson,
        (0, t_end),
        y0,
        method=solver
    )
    
    runtime = time.time() - start
    
    st.write("Status:", sol.message)
    st.write("Waktu Komputasi (detik):", runtime)
    st.write("Jumlah Evaluasi Fungsi:", sol.nfev)
    
    # Plot
    fig, ax = plt.subplots()
    ax.plot(sol.t, sol.y[0], label="y1")
    ax.plot(sol.t, sol.y[1], label="y2")
    ax.plot(sol.t, sol.y[2], label="y3")
    ax.set_xlabel("Time")
    ax.set_ylabel("Concentration")
    ax.legend()
    st.pyplot(fig)
