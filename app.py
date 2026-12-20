"""Binary Search iteratif vs rekursif pada data cuaca harian (Streamlit).

Jalankan:  streamlit run app.py
Kebutuhan: pip install streamlit pandas numpy
"""
import random
import statistics
import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Binary Search Data Cuaca", layout="wide")


# ---------------------------------------------------------------- algoritma
def bs_iter(a, t):
    """Iteratif: O(log n) waktu, O(1) memori."""
    lo, hi = 0, len(a) - 1
    while lo <= hi:
        mid = lo + ((hi - lo) >> 1)
        v = a[mid]
        if v == t:
            return mid
        if v < t:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


def bs_rec(a, t, lo, hi):
    """Rekursif: O(log n) waktu, O(log n) memori (call stack)."""
    if lo > hi:
        return -1
    mid = lo + ((hi - lo) >> 1)
    v = a[mid]
    if v == t:
        return mid
    if v < t:
        return bs_rec(a, t, mid + 1, hi)
    return bs_rec(a, t, lo, mid - 1)


def count_steps(a, t):
    lo, hi, c = 0, len(a) - 1, 0
    while lo <= hi:
        c += 1
        mid = lo + ((hi - lo) >> 1)
        if a[mid] == t:
            return c
        if a[mid] < t:
            lo = mid + 1
        else:
            hi = mid - 1
    return c


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def make_data(n, key, seed=0):
    """Data sintetis berurutan menaik (prasyarat Binary Search)."""
    rng = np.random.default_rng(n * 31 + (1 if key == "suhu" else 2) + seed * 7919)
    if key == "suhu":
        x = np.round(rng.normal(27, 2.5, n), 1)
    else:
        rain = np.round(np.minimum(250, rng.exponential(12, n)), 1)
        x = np.where(rng.random(n) < 0.55, 0.0, rain)
    x.sort()
    return x.tolist()  # list Python: indeksnya lebih cepat daripada numpy


def make_targets(a, q, scn, seed):
    r = random.Random(seed)
    if scn == "Terburuk":
        return [a[-1] + 1] * q  # tidak ada -> penyempitan sampai habis
    if scn == "Terbaik":
        return [a[(len(a) - 1) >> 1]] * q  # tepat di tengah -> 1 langkah
    return r.choices(a, k=q)  # rata-rata: target acak dari data


def time_iter(a, T):
    s, t0 = 0, time.perf_counter_ns()
    for t in T:
        s += bs_iter(a, t)
    return (time.perf_counter_ns() - t0) / len(T) / 1000  # mikrodetik


def time_rec(a, T):
    hi, s, t0 = len(a) - 1, 0, time.perf_counter_ns()
    for t in T:
        s += bs_rec(a, t, 0, hi)
    return (time.perf_counter_ns() - t0) / len(T) / 1000


def median3(fn, a, T):
    return statistics.median([fn(a, T) for _ in range(3)])


def parse_sizes(text, cap):
    out = set()
    for tok in text.replace(";", ",").replace(" ", ",").split(","):
        if tok.strip().isdigit() and 1 <= int(tok) <= cap:
            out.add(int(tok))
    return sorted(out)


# ---------------------------------------------------------------- tampilan
st.title("Binary Search pada data cuaca harian")
st.caption("Bandingkan running time versi iteratif dan rekursif. Kompleksitas teoretis keduanya O(log n).")

with st.sidebar:
    st.header("Pengaturan")
    algo = st.radio("Algoritma", ["Iteratif", "Rekursif", "Keduanya"], index=2)
    key = st.selectbox("Data terurut berdasarkan", ["suhu", "hujan"],
                       format_func=lambda k: "Suhu harian (°C)" if k == "suhu" else "Curah hujan harian (mm)")
    up = st.file_uploader("Opsional: unggah CSV data cuaca (BMKG/Kaggle)", type="csv")
    col = None
    pool = None
    if up is not None:
        df_up = pd.read_csv(up)
        nums = df_up.select_dtypes("number").columns.tolist()
        if nums:
            col = st.selectbox("Kolom yang dipakai", nums)
            pool = df_up[col].dropna().tolist()
            st.caption(f"{len(pool):,} baris terbaca. Ukuran n diambil sebagai sampel dari kolom ini.")
        else:
            st.warning("CSV tidak punya kolom numerik.")
    cap = len(pool) if pool else 2_000_000
    sizes_txt = st.text_input("Ukuran input (n), pisahkan koma", "1, 10, 100, 1000, 10000, 100000")
    scn = st.selectbox("Skenario pencarian", ["Rata-rata", "Terburuk", "Terbaik"])
    q = st.number_input("Jumlah pencarian per pengukuran", 500, 200_000, 5000, step=500)
    run = st.button("Jalankan", type="primary")


def get_array(n):
    if pool:
        s = random.Random(n).sample(pool, n) if n <= len(pool) else pool
        return sorted(s)
    return make_data(n, key)


if run:
    sizes = parse_sizes(sizes_txt, cap)
    if not sizes:
        st.error(f"Isi minimal satu n berupa bilangan bulat 1 sampai {cap:,}.")
    else:
        rows, bar = [], st.progress(0.0, text="Mengukur...")
        for i, n in enumerate(sizes):
            a = get_array(n)
            T = make_targets(a, int(q), scn, n + 5)
            S = make_targets(a, 1000, scn, n + 9)
            row = {"n": n,
                   "Langkah rata-rata": round(sum(count_steps(a, t) for t in S) / len(S), 2),
                   "floor(log2 n)+1": n.bit_length()}
            if algo != "Rekursif":
                row["Iteratif (µs)"] = median3(time_iter, a, T)
            if algo != "Iteratif":
                row["Rekursif (µs)"] = median3(time_rec, a, T)
            if algo == "Keduanya":
                row["Rekursif / iteratif"] = row["Rekursif (µs)"] / row["Iteratif (µs)"]
            rows.append(row)
            bar.progress((i + 1) / len(sizes), text=f"Selesai n = {n:,}")
        bar.empty()
        st.session_state["res"] = (pd.DataFrame(rows), scn, int(q))

tab1, tab2 = st.tabs(["Perbandingan running time", "Uji satu pencarian"])

with tab1:
    if "res" not in st.session_state:
        st.info("Atur parameter di sidebar lalu klik Jalankan.")
    else:
        df, scn_r, q_r = st.session_state["res"]
        series = [c for c in ("Iteratif (µs)", "Rekursif (µs)") if c in df.columns]
        long = df.melt(id_vars="n", value_vars=series, var_name="Algoritma", value_name="µs")
        chart = (alt.Chart(long).mark_line(point=True)
                 .encode(x=alt.X("n:O", sort=None, title="ukuran input n"),
                         y=alt.Y("µs:Q", title="mikrodetik per pencarian"),
                         color=alt.Color("Algoritma:N", scale=alt.Scale(
                             domain=["Iteratif (µs)", "Rekursif (µs)"], range=["#0e7c86", "#6b4fbb"])),
                         tooltip=["n", "Algoritma", alt.Tooltip("µs:Q", format=".3f")])
                 .properties(height=340))
        st.subheader("Grafik running time")
        st.altair_chart(chart, width="stretch")
        st.subheader("Tabel perbandingan")
        st.dataframe(df.style.format({c: "{:.3f}" for c in df.columns if "µs" in c or "/" in c}),
                     width="stretch", hide_index=True)
        st.caption(f"Skenario {scn_r.lower()}, {q_r:,} pencarian per titik, median dari 3 kali ukur. "
                   "Angka absolut bergantung pada perangkat; yang penting pola kenaikannya terhadap n.")
        st.download_button("Unduh CSV", df.to_csv(index=False).encode(), "running-time-binary-search.csv", "text/csv")

with tab2:
    st.write("Lihat langkah demi langkah Binary Search pada data kecil.")
    c1, c2 = st.columns(2)
    dn = c1.number_input("Ukuran data contoh (n ≤ 40)", 1, 40, 15)
    seed = c2.number_input("Seed data", 0, 999, 1)
    arr = make_data(int(dn), key, int(seed))
    st.code("   ".join(f"[{i}] {v}" for i, v in enumerate(arr)), language=None)
    target = st.number_input("Nilai yang dicari", value=float(arr[int(len(arr) * 0.7)]), step=0.1, format="%.1f")
    if st.button("Cari"):
        lo, hi, log, c = 0, len(arr) - 1, [], 0
        while lo <= hi:
            c += 1
            mid = lo + ((hi - lo) >> 1)
            v = arr[mid]
            arah = "sama, ketemu" if v == target else "lebih kecil, cari kanan" if v < target else "lebih besar, cari kiri"
            log.append(f"langkah {c}: lo={lo} hi={hi} mid={mid} a[mid]={v} {arah}")
            if v == target:
                break
            lo, hi = (mid + 1, hi) if v < target else (lo, mid - 1)
        if lo > hi:
            log.append(f"lo={lo} > hi={hi}: nilai tidak ada")
        ri, rr = bs_iter(arr, target), bs_rec(arr, target, 0, len(arr) - 1)
        st.write(f"Iteratif: **{'tidak ditemukan' if ri < 0 else f'indeks {ri}'}**, "
                 f"Rekursif: **{'tidak ditemukan' if rr < 0 else f'indeks {rr}'}**, langkah: **{c}**")
        st.code("\n".join(log), language=None)
