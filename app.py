"""
Streamlit Dashboard: Module 1.4 — Gas Transmission Network Optimization
"""
import streamlit as st
import numpy as np
from scipy.optimize import minimize, differential_evolution, minimize_scalar
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Gas Network Optimization", layout="wide",
                   page_icon="⛽")

st.markdown("""
<style>
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #4361ee, #3a0ca3);
        padding: 18px; border-radius: 12px;
    }
    [data-testid="stMetric"] label { color: #e0e0ff !important; }
    [data-testid="stMetric"] [data-testid="stMetricValue"] { color: #ffffff !important; font-size: 1.6rem !important; }
    h1 {color: #f7a400; text-align: center;}
    h2, h3 {color: #4361ee;}
</style>
""", unsafe_allow_html=True)

st.title("⛽ Gas Transmission Network Optimization")
st.markdown("**Module 1.4** — Optimize compressor placement, pressures & pipe diameters")

# ── Sidebar ────────────────────────────────────────────────────
st.sidebar.header("⚙️ Gas Properties")
kappa = st.sidebar.slider("Heat capacity ratio κ", 1.1, 1.5, 1.3, 0.01)
Z = st.sidebar.slider("Compressibility Z", 0.7, 1.0, 0.9, 0.01)
G = st.sidebar.slider("Specific gravity G", 0.5, 0.9, 0.65, 0.01)
eta_c = st.sidebar.slider("Compressor efficiency ηc", 0.6, 0.95, 0.80, 0.01)
T_s = 300.0; T_b = 288.15; p_b = 101325.0; R_gas = 8.314; M_gas = 0.018; C_W = 137.2

st.sidebar.header("💰 Economics")
Ce = st.sidebar.slider("Energy cost ($/kWh)", 0.02, 0.20, 0.08, 0.01)
H_op = st.sidebar.number_input("Operating hours/yr", 4000, 8760, 8000, 200)
c_pipe = st.sidebar.number_input("Pipe cost coeff ($/m^n+1)", 200, 3000, 800, 100)
n_p = st.sidebar.slider("Pipe cost exponent nₚ", 1.0, 2.5, 1.5, 0.1)
c1_cost = st.sidebar.number_input("Compressor cost rate c₁ ($/kW)", 500, 5000, 1500, 100)
c_f = st.sidebar.number_input("Fixed compressor cost cf ($)", 100000, 5000000, 500000, 50000)
c2_cost = st.sidebar.number_input("Variable comp. cost c₂ ($/kW)", 500, 5000, 1200, 100)
i_rate = st.sidebar.slider("Interest rate", 0.03, 0.15, 0.08, 0.01)
n_life = st.sidebar.slider("Plant life (years)", 10, 40, 25)

CRF = i_rate * (1 + i_rate)**n_life / ((1 + i_rate)**n_life - 1)

st.sidebar.header("🌐 Network")
p_in = st.sidebar.number_input("Supply pressure (MPa)", 3.0, 15.0, 7.0, 0.5) * 1e6

col_a, col_b, col_c = st.sidebar.columns(3)
with col_a:
    st.markdown("**Branch 1**")
    Q1 = st.number_input("Q₁ (m³/s)", 1.0, 50.0, 15.0, 1.0)
    L1 = st.number_input("L₁ (km)", 10, 500, 150, 10)
    po1 = st.number_input("p_out₁ (MPa)", 1.0, 10.0, 3.5, 0.5)
with col_b:
    st.markdown("**Branch 2**")
    Q2 = st.number_input("Q₂ (m³/s)", 1.0, 50.0, 10.0, 1.0)
    L2 = st.number_input("L₂ (km)", 10, 500, 100, 10)
    po2 = st.number_input("p_out₂ (MPa)", 1.0, 10.0, 3.0, 0.5)
with col_c:
    st.markdown("**Branch 3**")
    Q3 = st.number_input("Q₃ (m³/s)", 1.0, 50.0, 8.0, 1.0)
    L3 = st.number_input("L₃ (km)", 10, 500, 80, 10)
    po3 = st.number_input("p_out₃ (MPa)", 1.0, 10.0, 3.5, 0.5)

Q_br = [Q1, Q2, Q3]
L_tot = [L1 * 1e3, L2 * 1e3, L3 * 1e3]
p_out = [po1 * 1e6, po2 * 1e6, po3 * 1e6]

r_min, r_max = 1.2, 4.0
p_min_b, p_max_b = 1e6, 10e6
D_min, D_max = 0.2, 1.5

K_W = G * T_s * Z / C_W**2 * (p_b / T_b)**2

# ── Helpers ────────────────────────────────────────────────────
def comp_work(Q, p_s, p_d):
    if p_d <= p_s: return 0.0
    Kc = (kappa / (kappa - 1)) * Z * R_gas * T_s / (eta_c * M_gas)
    m_dot = p_b * Q * M_gas / (R_gas * T_b)
    return max(Kc * m_dot * ((p_d / p_s)**((kappa - 1) / kappa) - 1) / 1000, 0)

def wey_p_out(p1, Q, D, L):
    p2sq = p1**2 - K_W * Q**2 * L / D**(16/3)
    return np.sqrt(max(p2sq, 0))

def opt_branch(Q, Ltot, pin, pout, N, scenario):
    nseg = N + 1
    def obj(x):
        D = x[0]; pds = x[1:1+N]
        pipe_c = CRF * c_pipe * D**n_p * Ltot
        tw = 0.0; tc = 0.0; pcur = pin; Ls = Ltot / nseg
        for k in range(N):
            pe = wey_p_out(pcur, Q, D, Ls)
            if pe <= 0 or pds[k] < pe: return 1e15
            rat = pds[k] / pe
            if rat < r_min or rat > r_max: return 1e15
            wk = comp_work(Q, pe, pds[k]); tw += wk
            tc += CRF * c1_cost * wk if scenario == 1 else CRF * (c_f + c2_cost * wk)
            pcur = pds[k]
        pf = wey_p_out(pcur, Q, D, Ls)
        if pf <= 0: return 1e15
        pen = 1e6 * max(0, pout - pf)**2 / pout**2
        return pipe_c + Ce * H_op * tw + tc + pen

    bds = [(D_min, D_max)] + [(p_min_b, p_max_b)] * N
    res = differential_evolution(obj, bds, seed=42, maxiter=300, tol=1e-9, polish=True)
    return res.fun, {'D': res.x[0], 'p_d': res.x[1:1+N], 'N': N, 'cost': res.fun}

# ── Run Optimization ───────────────────────────────────────────
st.markdown("---")

if st.button("🚀 Run Optimization", type="primary", width="stretch"):
    progress = st.progress(0, "Optimizing...")
    results = {1: [], 2: []}
    totals = {1: 0.0, 2: 0.0}

    for sc in [1, 2]:
        for b in range(3):
            best_c = 1e15; best_d = None; costs_N = []
            for N in range(5):
                if N == 0:
                    def po_fn(D, bb=b):
                        pf = wey_p_out(p_in, Q_br[bb], D, L_tot[bb])
                        if pf <= 0: return 1e15
                        pc = CRF * c_pipe * D**n_p * L_tot[bb]
                        return pc + 1e6 * max(0, p_out[bb] - pf)**2 / p_out[bb]**2
                    r0 = minimize_scalar(po_fn, bounds=(D_min, D_max), method='bounded')
                    pch = wey_p_out(p_in, Q_br[b], r0.x, L_tot[b])
                    cc = r0.fun if pch >= p_out[b] * 0.99 else 1e15
                    dd = {'D': r0.x, 'p_d': [], 'N': 0, 'cost': cc}
                else:
                    cc, dd = opt_branch(Q_br[b], L_tot[b], p_in, p_out[b], N, sc)
                costs_N.append(cc)
                if cc < best_c: best_c = cc; best_d = dd
            totals[sc] += best_c
            results[sc].append({'branch': b+1, 'detail': best_d, 'costs_N': costs_N})
            progress.progress((sc - 1) * 50 + (b + 1) * 16, "Optimizing...")

    progress.progress(100, "Done!")
    st.session_state['results'] = results
    st.session_state['totals'] = totals

if 'results' in st.session_state:
    results = st.session_state['results']
    totals = st.session_state['totals']

    # Summary metrics
    st.markdown("## 📊 Results")
    m1, m2, m3 = st.columns(3)
    m1.metric("Scenario 1 Total", f"${totals[1]:,.0f}/yr")
    m2.metric("Scenario 2 Total", f"${totals[2]:,.0f}/yr")
    diff = (totals[2] - totals[1]) / totals[1] * 100
    m3.metric("Difference", f"{diff:+.1f}%")

    # Detailed tables
    tab1, tab2 = st.tabs(["Scenario 1 (Proportional)", "Scenario 2 (Fixed + Prop.)"])
    for sc, tab in zip([1, 2], [tab1, tab2]):
        with tab:
            for r in results[sc]:
                d = r['detail']
                st.markdown(f"### Branch {r['branch']}")
                c1c, c2c, c3c = st.columns(3)
                c1c.metric("Compressors", d['N'])
                c2c.metric("Diameter (m)", f"{d['D']:.4f}")
                c3c.metric("Cost ($/yr)", f"${d['cost']:,.0f}" if d['cost'] < 1e14 else "Infeasible")

    # Cost vs N_comp plots
    st.markdown("## 📈 Cost vs Number of Compressors")
    fig = make_subplots(rows=1, cols=3,
                        subplot_titles=[f"Branch {i+1}" for i in range(3)],
                        horizontal_spacing=0.08)
    colors = {'1': '#4361ee', '2': '#e94560'}

    for b in range(3):
        for sc in [1, 2]:
            cN = results[sc][b]['costs_N']
            vals = [c if c < 1e14 else None for c in cN]
            fig.add_trace(go.Scatter(
                x=list(range(len(vals))), y=vals,
                mode='lines+markers', name=f'Sc.{sc}',
                line=dict(color=colors[str(sc)], width=2),
                marker=dict(size=8),
                showlegend=(b == 0)
            ), row=1, col=b+1)
        fig.update_xaxes(title_text="N_comp", row=1, col=b+1)
        fig.update_yaxes(title_text="$/yr" if b == 0 else "", row=1, col=b+1)

    fig.update_layout(height=420, template='plotly_dark', margin=dict(t=50, b=40))
    st.plotly_chart(fig, width="stretch")

    # Comparison bar chart
    st.markdown("## ⚖️ Scenario Comparison by Branch")
    branches = [f"Branch {i+1}" for i in range(3)]
    s1_costs = [r['detail']['cost'] for r in results[1]]
    s2_costs = [r['detail']['cost'] for r in results[2]]

    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=branches, y=s1_costs, name='Scenario 1',
                          marker_color='#4361ee'))
    fig2.add_trace(go.Bar(x=branches, y=s2_costs, name='Scenario 2',
                          marker_color='#e94560'))
    fig2.update_layout(barmode='group', template='plotly_dark', height=400,
                       yaxis_title='Annual Cost ($/yr)',
                       title='Per-Branch Cost: Scenario 1 vs 2')
    st.plotly_chart(fig2, width="stretch")

st.markdown("---")
st.markdown("*Module 1.4 — Sanoj Kumar (2022CH11454) | CLL782 Optimization Project*")
