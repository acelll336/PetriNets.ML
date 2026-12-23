import io
import itertools
import os
from collections import Counter

import graphviz
import numpy as np
import pandas as pd
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Pastikan path Graphviz di Windows terbaca otomatis
os.environ["PATH"] += os.pathsep + r"C:\Program Files\Graphviz\bin"

# ==============================================================================
# KONFIGURASI HALAMAN & CUSTOM CSS
# ==============================================================================
st.set_page_config(
    page_title="ClaimFlow • Process Mining Studio",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-hero {
            background: linear-gradient(135deg, #1e3a8a 0%, #4f46e5 55%, #06b6d4 100%);
            padding: 1.4rem 1.8rem;
            border-radius: 16px;
            color: white;
            margin-bottom: 1.2rem;
            box-shadow: 0 8px 24px rgba(30, 58, 138, 0.18);
        }
        .main-hero h1 {
            margin: 0;
            font-size: 1.9rem;
            font-weight: 800;
            letter-spacing: -0.02em;
        }
        .main-hero p {
            margin: 0.35rem 0 0 0;
            font-size: 0.98rem;
            opacity: 0.92;
        }
        .kpi-card {
            border-radius: 14px;
            padding: 1rem 1.2rem;
            color: white;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08);
            margin-bottom: 0.8rem;
        }
        .kpi-label {
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            opacity: 0.9;
            margin-bottom: 0.2rem;
        }
        .kpi-value {
            font-size: 1.75rem;
            font-weight: 800;
            line-height: 1.1;
        }
        .kpi-blue   { background: linear-gradient(135deg, #2563eb, #3b82f6); }
        .kpi-indigo { background: linear-gradient(135deg, #4f46e5, #7c3aed); }
        .kpi-teal   { background: linear-gradient(135deg, #0d9488, #14b8a6); }
        .kpi-amber  { background: linear-gradient(135deg, #d97706, #f59e0b); }
        .section-badge {
            display: inline-block;
            background: #eef2ff;
            color: #4338ca;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            margin-bottom: 0.4rem;
        }
        div[data-testid="stTabs"] button[aria-selected="true"] {
            color: #4f46e5 !important;
            border-bottom-color: #4f46e5 !important;
            font-weight: 700 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# HELPER: EKSTRAKSI TRACE & VARIANTS
# ==============================================================================
def build_event_log_summary(df: pd.DataFrame, col_case: str, col_act: str, col_time: str):
    work_df = df[[col_case, col_act, col_time]].copy()
    work_df[col_case] = work_df[col_case].astype(str)
    work_df[col_act] = work_df[col_act].astype(str)
    work_df[col_time] = pd.to_datetime(work_df[col_time], errors="coerce")

    work_df = work_df.dropna(subset=[col_case, col_act, col_time])
    work_df = work_df.sort_values(by=[col_case, col_time]).reset_index(drop=True)

    traces = work_df.groupby(col_case)[col_act].apply(tuple)
    variant_counts = Counter(traces)

    variants_df = pd.DataFrame(
        [
            {
                "Trace / Variant": " → ".join(v),
                "Jumlah Kasus": c,
                "Persentase (%)": round(c / len(traces) * 100, 2),
            }
            for v, c in variant_counts.most_common()
        ]
    )
    return work_df, traces, variant_counts, variants_df


def style_footprint(val):
    if val == "→":
        return "background-color: #dcfce7; color: #166534; font-weight: 700;"
    if val == "←":
        return "background-color: #fef3c7; color: #92400e; font-weight: 700;"
    if val == "∥":
        return "background-color: #dbeafe; color: #1e40af; font-weight: 700;"
    return "background-color: #f3f4f6; color: #6b7280;"


# ==============================================================================
# ALGORITMA 1: ALPHA MINER (MANUAL IMPLEMENTATION)
# ==============================================================================
def run_alpha_miner(variant_counts: Counter):
    T_L = sorted({act for trace in variant_counts for act in trace})
    T_I = sorted({trace[0] for trace in variant_counts if len(trace) > 0})
    T_O = sorted({trace[-1] for trace in variant_counts if len(trace) > 0})

    direct_follows = Counter()
    for trace, freq in variant_counts.items():
        for i in range(len(trace) - 1):
            direct_follows[(trace[i], trace[i + 1])] += freq

    footprint = pd.DataFrame("#", index=T_L, columns=T_L)
    for a in T_L:
        for b in T_L:
            ab = direct_follows.get((a, b), 0) > 0
            ba = direct_follows.get((b, a), 0) > 0
            if ab and not ba:
                footprint.loc[a, b] = "→"
            elif not ab and ba:
                footprint.loc[a, b] = "←"
            elif ab and ba:
                footprint.loc[a, b] = "∥"
            else:
                footprint.loc[a, b] = "#"

    def is_valid_set(subset):
        return all(footprint.loc[x, y] == "#" for x in subset for y in subset)

    subsets = []
    max_subset_size = min(len(T_L), 4)
    for r in range(1, max_subset_size + 1):
        for comb in itertools.combinations(T_L, r):
            if is_valid_set(comb):
                subsets.append(set(comb))

    X_L = []
    for A in subsets:
        for B in subsets:
            if A.isdisjoint(B) and all(footprint.loc[a, b] == "→" for a in A for b in B):
                X_L.append((frozenset(A), frozenset(B)))

    Y_L = []
    for A, B in X_L:
        is_max = True
        for A2, B2 in X_L:
            if (A, B) != (A2, B2) and A.issubset(A2) and B.issubset(B2):
                is_max = False
                break
        if is_max and (A, B) not in Y_L:
            Y_L.append((A, B))

    places = ["P_start"]
    arcs = [("P_start", a) for a in T_I]

    place_mapping = []
    for idx, (A, B) in enumerate(Y_L, start=1):
        p_name = f"P{idx}"
        places.append(p_name)
        place_mapping.append(
            {
                "Place": p_name,
                "Input (A)": ", ".join(sorted(A)),
                "Output (B)": ", ".join(sorted(B)),
            }
        )
        for a in A:
            arcs.append((a, p_name))
        for b in B:
            arcs.append((p_name, b))

    places.append("P_end")
    for b in T_O:
        arcs.append((b, "P_end"))

    return {
        "T_L": T_L,
        "T_I": T_I,
        "T_O": T_O,
        "footprint": footprint,
        "X_L": X_L,
        "Y_L": Y_L,
        "place_mapping": pd.DataFrame(place_mapping),
        "places": places,
        "transitions": T_L,
        "arcs": arcs,
        "start_place": "P_start",
        "end_place": "P_end",
    }


# ==============================================================================
# ALGORITMA 2: HEURISTIC MINER (MANUAL + FOOTPRINT MATRIX)
# ==============================================================================
def run_heuristic_miner(variant_counts: Counter, dep_threshold: float = 0.5, min_count: int = 1):
    T_L = sorted({act for trace in variant_counts for act in trace})
    T_I = sorted({trace[0] for trace in variant_counts if len(trace) > 0})
    T_O = sorted({trace[-1] for trace in variant_counts if len(trace) > 0})

    freq_matrix = pd.DataFrame(0, index=T_L, columns=T_L, dtype=int)
    for trace, freq in variant_counts.items():
        for i in range(len(trace) - 1):
            freq_matrix.loc[trace[i], trace[i + 1]] += freq

    dep_matrix = pd.DataFrame(0.0, index=T_L, columns=T_L)
    causal_edges = []

    for a in T_L:
        for b in T_L:
            ab = freq_matrix.loc[a, b]
            ba = freq_matrix.loc[b, a]
            if a == b:
                dep = ab / (ab + 1) if ab > 0 else 0.0
            else:
                dep = (ab - ba) / (ab + ba + 1) if (ab + ba) > 0 else 0.0
            dep_matrix.loc[a, b] = round(dep, 4)

            if ab >= min_count and dep >= dep_threshold:
                causal_edges.append(
                    {"From": a, "To": b, "Frequency": int(ab), "Dependency": round(dep, 4)}
                )

    # Footprint Matrix versi Heuristic Miner berdasarkan relasi yang lolos threshold
    selected_pairs = {(e["From"], e["To"]) for e in causal_edges}
    footprint = pd.DataFrame("#", index=T_L, columns=T_L)
    for a in T_L:
        for b in T_L:
            ab = (a, b) in selected_pairs
            ba = (b, a) in selected_pairs
            if ab and not ba:
                footprint.loc[a, b] = "→"
            elif not ab and ba:
                footprint.loc[a, b] = "←"
            elif ab and ba:
                footprint.loc[a, b] = "∥"
            else:
                footprint.loc[a, b] = "#"

    places = ["P_start"]
    arcs = [("P_start", a) for a in T_I]

    for idx, edge in enumerate(causal_edges, start=1):
        p_name = f"P{idx}"
        places.append(p_name)
        arcs.append((edge["From"], p_name))
        arcs.append((p_name, edge["To"]))

    places.append("P_end")
    for b in T_O:
        arcs.append((b, "P_end"))

    causal_df = pd.DataFrame(causal_edges)
    if not causal_df.empty:
        causal_df = causal_df.sort_values(
            by=["Frequency", "Dependency"], ascending=False
        ).reset_index(drop=True)

    return {
        "T_L": T_L,
        "T_I": T_I,
        "T_O": T_O,
        "freq_matrix": freq_matrix,
        "dep_matrix": dep_matrix,
        "footprint": footprint,
        "causal_df": causal_df,
        "places": places,
        "transitions": T_L,
        "arcs": arcs,
        "start_place": "P_start",
        "end_place": "P_end",
    }


# ==============================================================================
# VISUALISASI PETRI NET (GAYA KLASIK: LINGKARAN & BATANG VERTIKAL HITAM)
# ==============================================================================
def render_petri_net(places, transitions, arcs, start_place=None, end_place=None, use_short_labels=False):
    dot = graphviz.Digraph(format="png")
    dot.attr(rankdir="LR", bgcolor="white", nodesep="0.55", ranksep="0.7", dpi="220")

    legend_map = {}
    for idx, t in enumerate(transitions, start=1):
        if use_short_labels:
            legend_map[t] = f"T{idx}"
        else:
            # Pecah teks panjang jadi beberapa baris agar muat rapi di dalam kotak
            words = str(t).split()
            if len(words) > 2:
                mid = len(words) // 2
                legend_map[t] = " ".join(words[:mid]) + "\n" + " ".join(words[mid:])
            else:
                legend_map[t] = str(t)

    # 1. Places (Lingkaran)
    for p in places:
        if p == start_place:
            dot.node(
                name=f"P_{p}",
                label="•",
                xlabel="start",
                shape="circle",
                style="filled",
                fillcolor="white",
                color="black",
                penwidth="1.8",
                fixedsize="true",
                width="0.52",
                fontsize="20",
                fontname="Arial",
            )
        elif p == end_place:
            dot.node(
                name=f"P_{p}",
                label="",
                xlabel="finish",
                shape="circle",
                style="filled",
                fillcolor="white",
                color="black",
                penwidth="1.8",
                fixedsize="true",
                width="0.52",
                fontsize="11",
                fontname="Arial",
            )
        else:
            # Lingkaran penghubung tanpa nama/label
            dot.node(
                name=f"P_{p}",
                label="",
                shape="circle",
                style="filled",
                fillcolor="white",
                color="black",
                penwidth="1.5",
                fixedsize="true",
                width="0.45",
            )

    # 2. Transitions (Kotak dengan nama aktivitas di dalamnya)
    for t in transitions:
        dot.node(
            name=f"T_{t}",
            label=legend_map[t],
            shape="box",
            style="filled",
            fillcolor="white",
            color="black",
            penwidth="1.5",
            fontsize="10",
            fontname="Arial",
            margin="0.12,0.08",
        )

    # 3. Arcs (Panah penghubung)
    for src, dst in arcs:
        src_node = f"P_{src}" if src in places else f"T_{src}"
        dst_node = f"P_{dst}" if dst in places else f"T_{dst}"
        dot.edge(src_node, dst_node, color="black", arrowsize="0.75")

    return dot, legend_map

# ==============================================================================
# HELPER: EKSPOR PDF (REPORTLAB)
# ==============================================================================
def df_to_rl_table(df: pd.DataFrame, max_rows: int = 25):
    show_df = df.head(max_rows).copy()
    data = [show_df.columns.tolist()] + show_df.astype(str).values.tolist()
    tbl = Table(data, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#312e81")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2ff")]),
            ]
        )
    )
    return tbl


def generate_pdf_report(method: str, summary_info: dict, png_bytes: bytes, result: dict, legend_map: dict):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.2 * cm,
        bottomMargin=1.2 * cm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleStyle", parent=styles["Heading1"], fontSize=16, spaceAfter=8, textColor=colors.HexColor("#1e3a8a"))
    h2_style = ParagraphStyle("H2Style", parent=styles["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4, textColor=colors.HexColor("#4f46e5"))
    normal_style = styles["Normal"]

    elements = []
    elements.append(Paragraph(f"Laporan Hasil Process Mining — {method}", title_style))
    elements.append(
        Paragraph(
            f"<b>Total Events:</b> {summary_info['rows']:,} | "
            f"<b>Total Kasus (case_id):</b> {summary_info['cases']:,} | "
            f"<b>Aktivitas Unik:</b> {summary_info['activities']} | "
            f"<b>Total Varian:</b> {summary_info['variants']:,}",
            normal_style,
        )
    )
    elements.append(Spacer(1, 0.35 * cm))

    elements.append(Paragraph("1. Visualisasi Petri Net", h2_style))
    img_buf = io.BytesIO(png_bytes)
    img = RLImage(img_buf)
    max_w, max_h = 25 * cm, 9.5 * cm
    ratio = min(max_w / img.imageWidth, max_h / img.imageHeight, 1.0)
    img.drawWidth = img.imageWidth * ratio
    img.drawHeight = img.imageHeight * ratio
    elements.append(img)
    elements.append(Spacer(1, 0.3 * cm))

    if any(k != v.replace("\n", " ") for k, v in legend_map.items()):
        leg_df = pd.DataFrame([{"Kode": v.replace("\n", " "), "Nama Aktivitas": k} for k, v in legend_map.items()])
        elements.append(Paragraph("Legenda Transisi:", normal_style))
        elements.append(df_to_rl_table(leg_df, max_rows=30))
        elements.append(Spacer(1, 0.3 * cm))

    elements.append(Paragraph("2. Ringkasan Himpunan & Perhitungan", h2_style))
    elements.append(Paragraph(f"<b>T_L (Semua Aktivitas):</b> {', '.join(result['T_L'])}", normal_style))
    elements.append(Paragraph(f"<b>T_I (Aktivitas Awal):</b> {', '.join(result['T_I'])}", normal_style))
    elements.append(Paragraph(f"<b>T_O (Aktivitas Akhir):</b> {', '.join(result['T_O'])}", normal_style))
    elements.append(Spacer(1, 0.25 * cm))

    if method == "Alpha Miner":
        elements.append(Paragraph("Footprint Matrix", h2_style))
        fp_df = result["footprint"].reset_index().rename(columns={"index": "Activity"})
        elements.append(df_to_rl_table(fp_df, max_rows=20))
        elements.append(Spacer(1, 0.3 * cm))
        if not result["place_mapping"].empty:
            elements.append(Paragraph("Himpunan Y_L & Pemetaan Place (P_L)", h2_style))
            elements.append(df_to_rl_table(result["place_mapping"], max_rows=25))
    else:
        elements.append(Paragraph("Direct Follows Matrix (Frekuensi)", h2_style))
        fq_df = result["freq_matrix"].reset_index().rename(columns={"index": "Activity"})
        elements.append(df_to_rl_table(fq_df, max_rows=20))
        elements.append(Spacer(1, 0.3 * cm))

        elements.append(Paragraph("Dependency Measure Matrix", h2_style))
        dp_df = result["dep_matrix"].reset_index().rename(columns={"index": "Activity"})
        elements.append(df_to_rl_table(dp_df, max_rows=20))
        elements.append(Spacer(1, 0.3 * cm))

        elements.append(Paragraph("Footprint Matrix (Berdasarkan Threshold)", h2_style))
        fp_df = result["footprint"].reset_index().rename(columns={"index": "Activity"})
        elements.append(df_to_rl_table(fp_df, max_rows=20))
        elements.append(Spacer(1, 0.3 * cm))

        if not result["causal_df"].empty:
            elements.append(Paragraph("Relasi Kausal Terpilih (Lolos Threshold)", h2_style))
            elements.append(df_to_rl_table(result["causal_df"], max_rows=25))

    doc.build(elements)
    buffer.seek(0)
    return buffer.getvalue()


# ==============================================================================
# UI UTAMA
# ==============================================================================
st.markdown(
    """
    <div class="main-hero">
        <h1>⚡ ClaimFlow • Process Mining Studio</h1>
        <p>Ekstraksi Petri Net klasik interaktif dengan <b>Alpha Miner</b> & <b>Heuristic Miner</b>, dilengkapi tahapan perhitungan lengkap, ekspor PDF, dan analitik bisnis.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### 📂 1. Upload Event Log")
    uploaded_file = st.file_uploader("Pilih file CSV / XLSX", type=["csv", "xlsx"])

    st.markdown("---")
    st.markdown("### ⚙️ 2. Metode Ekstraksi")
    method = st.radio("Pilih Algoritma:", ["Alpha Miner", "Heuristic Miner"], horizontal=True)

    if method == "Heuristic Miner":
        st.caption("Geser parameter untuk melihat perubahan graph & matriks secara langsung:")
        dep_threshold = st.slider("Dependency Threshold", 0.0, 1.0, 0.5, 0.05)
        min_count = st.number_input("Minimum Frequency (count)", min_value=1, value=10, step=10)
    else:
        dep_threshold, min_count = 0.5, 1

    st.markdown("---")
    st.markdown("### 🎨 3. Opsi Diagram")
    use_short_labels = st.toggle("Gunakan kode pendek (T1, T2, ...)", value=True)

if uploaded_file is None:
    st.info("👈 Upload dataset event-log (misal: `Insurance_claims_event_log.csv`) di sidebar sebelah kiri untuk mulai eksplorasi.")
    st.stop()

# Baca file
try:
    if uploaded_file.name.endswith(".csv"):
        raw_df = pd.read_csv(uploaded_file)
    else:
        raw_df = pd.read_excel(uploaded_file)
except Exception as e:
    st.error(f"Gagal membaca file: {e}")
    st.stop()

# Validasi & Mapping kolom wajib
cols = raw_df.columns.tolist()
lower_map = {c.lower(): c for c in cols}

auto_case = next((lower_map[k] for k in ["case_id", "case id", "case"] if k in lower_map), None)
auto_act = next((lower_map[k] for k in ["activity_name", "activity", "event", "event_name"] if k in lower_map), None)
auto_time = next((lower_map[k] for k in ["timestamp", "time", "event_time", "date"] if k in lower_map), None)

with st.expander("🔍 Mapping & Validasi Kolom Wajib", expanded=not (auto_case and auto_act and auto_time)):
    c1, c2, c3 = st.columns(3)
    options = ["-- Tidak Ada --"] + cols
    col_case = c1.selectbox("Kolom Case ID", options, index=options.index(auto_case) if auto_case else 0)
    col_act = c2.selectbox("Kolom Event / Activity", options, index=options.index(auto_act) if auto_act else 0)
    col_time = c3.selectbox("Kolom Timestamp", options, index=options.index(auto_time) if auto_time else 0)

if "-- Tidak Ada --" in (col_case, col_act, col_time):
    st.warning("⚠️ Dataset tidak sesuai spesifikasi! Harus memiliki kolom `case_id`, `event/activity`, dan `timestamp`. Proses dihentikan.")
    st.stop()

if len({col_case, col_act, col_time}) < 3:
    st.warning("⚠️ Kolom Case ID, Activity, dan Timestamp harus berbeda satu sama lain. Proses dihentikan.")
    st.stop()

test_time = pd.to_datetime(raw_df[col_time].head(100), errors="coerce")
if test_time.isna().all():
    st.warning(f"⚠️ Kolom `{col_time}` tidak berisi format timestamp yang valid. Proses dihentikan.")
    st.stop()

# Filter interaktif opsional di sidebar berdasarkan kolom kategori tambahan
filtered_df = raw_df
extra_filters = [c for c in ["type_of_policy", "type_of_accident", "user_type"] if c in raw_df.columns]
if extra_filters:
    with st.sidebar:
        st.markdown("---")
        st.markdown("### 🔎 4. Filter Bisnis (Opsional)")
        for fcol in extra_filters:
            uniq_vals = sorted(raw_df[fcol].dropna().astype(str).unique().tolist())
            selected = st.multiselect(f"Filter `{fcol}`", uniq_vals, default=uniq_vals)
            if selected and len(selected) < len(uniq_vals):
                filtered_df = filtered_df[filtered_df[fcol].astype(str).isin(selected)]

if filtered_df.empty:
    st.warning("Tidak ada data yang cocok dengan filter saat ini. Coba longgarkan filter di sidebar.")
    st.stop()

# Proses Event Log
with st.spinner("Memproses event-log..."):
    work_df, traces, variant_counts, variants_df = build_event_log_summary(filtered_df, col_case, col_act, col_time)

summary_info = {
    "rows": len(work_df),
    "cases": len(traces),
    "activities": work_df[col_act].nunique(),
    "variants": len(variant_counts),
}

# KPI Cards Berwarna
k1, k2, k3, k4 = st.columns(4)
k1.markdown(f'<div class="kpi-card kpi-blue"><div class="kpi-label">Total Events</div><div class="kpi-value">{summary_info["rows"]:,}</div></div>', unsafe_allow_html=True)
k2.markdown(f'<div class="kpi-card kpi-indigo"><div class="kpi-label">Total Cases</div><div class="kpi-value">{summary_info["cases"]:,}</div></div>', unsafe_allow_html=True)
k3.markdown(f'<div class="kpi-card kpi-teal"><div class="kpi-label">Aktivitas Unik</div><div class="kpi-value">{summary_info["activities"]}</div></div>', unsafe_allow_html=True)
k4.markdown(f'<div class="kpi-card kpi-amber"><div class="kpi-label">Total Variants</div><div class="kpi-value">{summary_info["variants"]:,}</div></div>', unsafe_allow_html=True)

# Jalankan Algoritma
if method == "Alpha Miner":
    result = run_alpha_miner(variant_counts)
else:
    result = run_heuristic_miner(variant_counts, dep_threshold=dep_threshold, min_count=min_count)

dot, legend_map = render_petri_net(
    result["places"],
    result["transitions"],
    result["arcs"],
    start_place=result["start_place"],
    end_place=result["end_place"],
    use_short_labels=use_short_labels,
)

# ==============================================================================
# TABS
# ==============================================================================
tab_net, tab_calc, tab_biz = st.tabs(["📊 Petri Net & Export PDF", "🧮 Proses & Perhitungan", "💼 Business Insights"])

with tab_net:
    st.markdown(f'<span class="section-badge">{method}</span>', unsafe_allow_html=True)
    st.subheader(f"Visualisasi Petri Net Klasik — {method}")
    try:
        png_bytes = dot.pipe(format="png")
        st.image(png_bytes, width="stretch")

        c_leg, c_btn = st.columns([2, 1])
        with c_leg:
            if use_short_labels:
                st.markdown("**Legenda Transisi:**")
                leg_df = pd.DataFrame([{"Kode": v.replace("\n", " "), "Nama Aktivitas": k} for k, v in legend_map.items()])
                st.dataframe(leg_df, width="stretch", hide_index=True)

        with c_btn:
            st.markdown("**Unduh Laporan:**")
            pdf_bytes = generate_pdf_report(method, summary_info, png_bytes, result, legend_map)
            st.download_button(
                label="📥 Export ke PDF Lengkap",
                data=pdf_bytes,
                file_name=f"petri_net_{method.lower().replace(' ', '_')}.pdf",
                mime="application/pdf",
                type="primary",
                width="stretch",
            )
    except Exception as e:
        st.error(f"Gagal merender Graphviz. Pastikan Graphviz terinstal di Windows. Detail: {e}")

with tab_calc:
    st.subheader(f"Tahapan Perhitungan — {method}")

    c_set1, c_set2, c_set3 = st.columns(3)
    c_set1.info(f"**$T_L$ (Semua Aktivitas):**\n{', '.join(result['T_L'])}")
    c_set2.success(f"**$T_I$ (Aktivitas Awal):**\n{', '.join(result['T_I'])}")
    c_set3.warning(f"**$T_O$ (Aktivitas Akhir):**\n{', '.join(result['T_O'])}")

    with st.expander("1. Top Trace Variants (Urutan Aktivitas Unik)", expanded=True):
        st.dataframe(variants_df.head(20), width="stretch", hide_index=True)

    if method == "Alpha Miner":
        st.markdown("#### 2. Footprint Matrix")
        st.caption("Keterangan: `→` Causality (hijau) | `←` Inverse Causality (kuning) | `∥` Parallel (biru) | `#` Choice / Unrelated (abu-abu)")
        st.dataframe(result["footprint"].style.map(style_footprint), width="stretch")

        st.markdown("#### 3. Himpunan Maksimal $Y_L$ & Pemetaan Place ($P_L$)")
        st.dataframe(result["place_mapping"], width="stretch", hide_index=True)
    else:
        st.markdown("#### 2. Direct Follows Matrix (Frekuensi $|a >_W b|$)")
        st.dataframe(result["freq_matrix"].style.background_gradient(cmap="Blues"), width="stretch")

        st.markdown("#### 3. Dependency Measure Matrix ($|a \\Rightarrow_W b|$)")
        st.dataframe(result["dep_matrix"].style.background_gradient(cmap="RdYlGn", vmin=-1, vmax=1).format("{:.4f}"), width="stretch")

        st.markdown("#### 4. Footprint Matrix (Berdasarkan Threshold)")
        st.caption("Keterangan: `→` Causality (hijau) | `←` Inverse Causality (kuning) | `∥` Parallel (biru) | `#` Choice / Unrelated (abu-abu)")
        st.dataframe(result["footprint"].style.map(style_footprint), width="stretch")

        st.markdown("#### 5. Relasi Kausal Terpilih (Lolos Threshold)")
        st.dataframe(result["causal_df"], width="stretch", hide_index=True)

with tab_biz:
    st.subheader("Business Insights & Bottleneck Analysis")

    work_df["next_act"] = work_df.groupby(col_case)[col_act].shift(-1)
    work_df["next_time"] = work_df.groupby(col_case)[col_time].shift(-1)
    work_df["duration_hours"] = (work_df["next_time"] - work_df[col_time]).dt.total_seconds() / 3600.0

    trans_df = work_df.dropna(subset=["next_act", "duration_hours"])
    bottleneck = (
        trans_df.groupby([col_act, "next_act"])["duration_hours"]
        .agg(["count", "mean", "median", "max"])
        .reset_index()
        .sort_values(by="mean", ascending=False)
    )
    bottleneck.columns = ["Dari Aktivitas", "Ke Aktivitas", "Jumlah Transisi", "Rata-rata (Jam)", "Median (Jam)", "Maks (Jam)"]
    bottleneck[["Rata-rata (Jam)", "Median (Jam)", "Maks (Jam)"]] = bottleneck[["Rata-rata (Jam)", "Median (Jam)", "Maks (Jam)"]].round(2)
    bottleneck["Transisi"] = bottleneck["Dari Aktivitas"] + " → " + bottleneck["Ke Aktivitas"]

    st.markdown("#### 1. Top Bottleneck (Rata-rata Durasi Antar Aktivitas)")
    st.bar_chart(bottleneck.head(10).set_index("Transisi")["Rata-rata (Jam)"], color="#4f46e5")
    st.dataframe(bottleneck.drop(columns=["Transisi"]).head(15), width="stretch", hide_index=True)

    if "user_type" in filtered_df.columns:
        st.markdown("#### 2. Perbandingan Performa `RPA` vs `Human`")
        merged = filtered_df[[col_case, "user_type"]].drop_duplicates()
        merged[col_case] = merged[col_case].astype(str)
        case_dur = (
            work_df.groupby(col_case)[col_time]
            .agg(["min", "max"])
            .assign(total_days=lambda x: (x["max"] - x["min"]).dt.total_seconds() / 86400.0)
            .reset_index()
        )
        perf = case_dur.merge(merged, on=col_case, how="left")
        summary_perf = perf.groupby("user_type")["total_days"].agg(["count", "mean", "median"]).reset_index()
        summary_perf.columns = ["Tipe User", "Jumlah Kasus", "Rata-rata Cycle Time (Hari)", "Median (Hari)"]
        summary_perf[["Rata-rata Cycle Time (Hari)", "Median (Hari)"]] = summary_perf[["Rata-rata Cycle Time (Hari)", "Median (Hari)"]].round(2)

        cb1, cb2 = st.columns(2)
        with cb1:
            st.bar_chart(summary_perf.set_index("Tipe User")["Rata-rata Cycle Time (Hari)"], color="#0d9488")
        with cb2:
            st.dataframe(summary_perf, width="stretch", hide_index=True)
