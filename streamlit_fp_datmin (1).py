
import os
import importlib.util
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("kode1", os.path.join(BASE, "FP-DM-C-04-KODEPROGRAM-1.py"))
kode = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kode)

st.set_page_config(page_title="FP Data Mining - Kelompok 4", layout="wide")


# ---------------------------------------------------------------- data (di-cache)
@st.cache_data(show_spinner="Memuat dan membersihkan data...")
def load_data():
    raw = kode.load_raw(os.path.join(BASE, "FP-DM-C-04-DATASET.csv"))
    info = kode.data_understanding(raw)
    d = kode.data_cleaning(raw)
    y = kode.data_selection(d, kode.TAHUN)
    p, meta = kode.build_matrix(y)
    B, medians = kode.transform_to_transactions(p)
    return raw, info, d, y, p, meta, B, medians


@st.cache_data(show_spinner="Menjalankan Apriori...")
def mine(min_support, min_conf, min_lift):
    _, _, _, _, _, _, B, _ = load_data()
    F = kode.apriori(B, min_support)
    R = kode.association_rules(F, min_conf)
    R = R[R["lift"] > min_lift].sort_values(["lift", "confidence", "support"], ascending=False).reset_index(drop=True)
    kandidat = F.attrs.get("kandidat", {})
    return F, R, kandidat


@st.cache_data(show_spinner="Menghitung sensitivitas parameter...")
def get_sensitivity():
    _, _, _, _, _, _, B, _ = load_data()
    return kode.sensitivity(B)


@st.cache_data(show_spinner="Menguji stabilitas aturan pada tahun 2021-2024...")
def get_stability(min_support, min_conf):
    _, _, d, _, _, _, B, _ = load_data()
    F, R, _ = mine(min_support, min_conf, 1.0)
    return kode.stability_across_years(d, R), R


def fmt_set(s):
    return " + ".join(sorted(s))


raw, info, d, y, p, meta, B, medians = load_data()

# ---------------------------------------------------------------- navigasi
st.sidebar.title("FP Data Mining - Kelompok 4")
st.sidebar.caption("Analisis Asosiasi Konsumsi Pangan Kabupaten/Kota 2025")
halaman = st.sidebar.radio(
    "Halaman",
    ["Ringkasan", "Data Understanding & EDA", "Data Preparation", "Apriori & Aturan Asosiasi", "Evaluasi", "Profil Wilayah"],
)

# ================================================================ 1. RINGKASAN
if halaman == "Ringkasan":
    st.title("Analisis Asosiasi Konsumsi per Jenis Pangan Penduduk Indonesia, Tingkat Kabupaten dan Kota, 2025")
    st.write("Final Project Data Mining - Program Studi Sistem Informasi, UPN \"Veteran\" Jawa Timur.")
    st.write("Sumber data: Badan Pangan Nasional melalui portal Satu Data Indonesia (data.go.id).")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baris data mentah", f"{info['jumlah_baris_mentah']:,}")
    c2.metric("Kabupaten/kota (2025)", p.shape[0])
    c3.metric("Provinsi", y["Provinsi"].nunique())
    c4.metric("Item transaksi", B.shape[1])
    st.subheader("Alur pengerjaan")
    st.markdown(
        "1. **Data Understanding**: struktur data, kualitas data, statistik deskriptif.\n"
        "2. **Data Preparation**: selection (tahun 2025), cleaning, transformation (Tinggi/Rendah berdasarkan median), pembentukan transaksi.\n"
        "3. **Modeling**: Apriori (frequent itemset) dan pembentukan aturan asosiasi (support, confidence, lift).\n"
        "4. **Evaluation**: sensitivitas parameter, uji chi-square, stabilitas aturan pada tahun 2021-2024."
    )
    st.subheader("Parameter model")
    st.write(f"Minimum support = {kode.MIN_SUPPORT}, minimum confidence = {kode.MIN_CONFIDENCE}, lift > {kode.MIN_LIFT}.")

# ================================================================ 2. EDA
elif halaman == "Data Understanding & EDA":
    st.header("Data Understanding dan Exploratory Data Analysis")
    st.subheader("Kondisi data mentah")
    st.dataframe(pd.DataFrame({
        "Indikator": ["Jumlah baris", "Jumlah kolom", "Baris rusak (#REF!)", "Varian penulisan Kelompok_Bahan_Pangan",
                      "Varian penulisan Komoditas", "Nilai konsumsi tidak valid ( - , spasi, kosong)"],
        "Nilai": [info["jumlah_baris_mentah"], info["jumlah_kolom"], info["baris_rusak_REF"],
                  info["varian_kelompok_mentah"], info["varian_komoditas_mentah"], info["nilai_tidak_valid"]]}))
    st.subheader("Statistik deskriptif komoditas, 2025")
    st.dataframe(p.describe().T[["mean", "50%", "std", "min", "max"]].round(2).rename(columns={"50%": "median"}))

    st.subheader("Sebaran konsumsi per komoditas (boxplot)")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot([p[c].values for c in kode.ITEMS], showfliers=False)
    ax.set_xticklabels(kode.ITEMS, rotation=90)
    ax.set_yscale("log")
    ax.set_ylabel("Rata-rata konsumsi (skala log)")
    ax.set_title("Distribusi konsumsi per komoditas, 2025")
    fig.tight_layout()
    st.pyplot(fig)

    st.subheader("Distribusi komoditas")
    kom = st.selectbox("Pilih komoditas", kode.ITEMS, index=0)
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.hist(p[kom], bins=30, color="#2b6e8f")
        ax.axvline(medians[kom], color="red", linestyle="--", label=f"median = {medians[kom]:.2f}")
        ax.set_xlabel("Rata-rata konsumsi"); ax.set_ylabel("Jumlah kab/kota"); ax.legend()
        st.pyplot(fig)
    with c2:
        tmp = p[[kom]].join(meta)
        st.write("10 kabupaten/kota dengan konsumsi tertinggi")
        st.dataframe(tmp.sort_values(kom, ascending=False).head(10).reset_index(drop=True))

    st.subheader("Rata-rata konsumsi per provinsi")
    pv = p[[kom]].join(meta).groupby("Provinsi")[kom].mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.barh(pv.index, pv.values, color="#2b6e8f")
    ax.tick_params(axis="y", labelsize=7); ax.set_xlabel("Rata-rata konsumsi")
    st.pyplot(fig)

    st.subheader("Korelasi Spearman antar komoditas")
    cm = p.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cm))); ax.set_xticklabels(cm.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(cm))); ax.set_yticklabels(cm.index, fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    st.pyplot(fig)

# ================================================================ 3. PREPARATION
elif halaman == "Data Preparation":
    st.header("Data Preparation")
    n_raw = info["jumlah_baris_mentah"]
    tabel = pd.DataFrame({
        "Tahap": ["Data mentah", "Hapus baris rusak (#REF!)", "Pilih tahun 2025", "Pilih 26 komoditas rinci", "Pivot: kab/kota x komoditas"],
        "Jumlah baris / bentuk": [n_raw, len(d), len(y), int(y["komoditas"].isin(kode.ITEMS).sum()), f"{p.shape[0]} x {p.shape[1]}"],
    })
    st.dataframe(tabel)
    st.write(f"Missing value tahun 2025: {int(y['konsumsi'].isna().sum())}; baris duplikat: "
             f"{int(y.duplicated(['Kode_Wilayah', 'komoditas']).sum())}.")
    st.subheader("Batas Tinggi/Rendah (median per komoditas)")
    st.dataframe(medians.rename("median").to_frame())
    st.subheader("Matriks transaksi (contoh 15 baris pertama)")
    st.dataframe(B.astype(int).head(15))

# ================================================================ 4. APRIORI
elif halaman == "Apriori & Aturan Asosiasi":
    st.header("Apriori dan Aturan Asosiasi")
    c1, c2, c3 = st.columns(3)
    ms = c1.slider("Minimum support", 0.20, 0.50, kode.MIN_SUPPORT, 0.01)
    mc = c2.slider("Minimum confidence", 0.50, 0.95, kode.MIN_CONFIDENCE, 0.01)
    ml = c3.slider("Minimum lift (lebih besar dari)", 1.0, 2.0, kode.MIN_LIFT, 0.05)
    F, R, kandidat = mine(ms, mc, ml)

    c1, c2, c3 = st.columns(3)
    c1.metric("Frequent itemset", len(F))
    c2.metric("Level itemset tertinggi", int(F["k"].max()))
    c3.metric("Jumlah aturan", len(R))

    lv = F["k"].value_counts().sort_index()
    st.dataframe(pd.DataFrame({"Level": [f"L{k}" for k in lv.index],
                               "Kandidat": [kandidat.get(k, np.nan) for k in lv.index],
                               "Frequent itemset": lv.values}))

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar([f"L{k}" for k in lv.index], lv.values, color="#2b6e8f")
    for i, v in enumerate(lv.values):
        ax.text(i, v, str(v), ha="center", va="bottom")
    ax.set_title(f"Frequent itemset per level (min support = {ms})")
    fig.tight_layout()
    st.pyplot(fig)

    st.subheader("Frequent itemset")
    Ft = F.assign(itemset=F["itemsets"].map(fmt_set)).sort_values("support", ascending=False)
    k_sel = st.selectbox("Level", sorted(F["k"].unique()), index=min(1, F["k"].nunique() - 1))
    st.dataframe(Ft[Ft["k"] == k_sel][["itemset", "count", "support"]].reset_index(drop=True))

    st.subheader("Aturan asosiasi")
    semua_item = sorted(B.columns)
    filt = st.multiselect("Tampilkan aturan yang memuat item", semua_item)
    Rt = R.copy()
    Rt["antecedent"] = Rt["antecedents"].map(fmt_set)
    Rt["consequent"] = Rt["consequents"].map(fmt_set)
    if filt:
        mask = Rt.apply(lambda r: all(i in (r["antecedents"] | r["consequents"]) for i in filt), axis=1)
        Rt = Rt[mask]
    st.write(f"{len(Rt)} aturan ditampilkan.")
    st.dataframe(Rt[["antecedent", "consequent", "support", "confidence", "lift", "leverage", "conviction"]].round(3).reset_index(drop=True))

    if len(R):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sc = ax.scatter(R["support"], R["confidence"], c=R["lift"], cmap="viridis", s=18)
        fig.colorbar(sc, label="Lift"); ax.set_xlabel("Support"); ax.set_ylabel("Confidence")
        st.pyplot(fig)

# ================================================================ 5. EVALUASI
elif halaman == "Evaluasi":
    st.header("Evaluasi")
    st.subheader("Sensitivitas terhadap minimum support dan minimum confidence")
    st.dataframe(get_sensitivity().round(3))

    st.subheader("Uji chi-square independensi (tiap aturan)")
    F, R, _ = mine(kode.MIN_SUPPORT, kode.MIN_CONFIDENCE, kode.MIN_LIFT)
    chi = [kode.chi2_rule(B, A, C) for A, C in zip(R["antecedents"], R["consequents"])]
    R = R.assign(chi2=[c[0] for c in chi], p_value=[c[1] for c in chi])
    alpha = 0.05 / len(R)
    st.write(f"Ambang Bonferroni = 0.05 / {len(R)} = {alpha:.2e}. "
             f"Aturan signifikan: {int((R['p_value'] < alpha).sum())} dari {len(R)}.")

    st.subheader("Stabilitas aturan pada tahun 2021-2024")
    S, _R = get_stability(kode.MIN_SUPPORT, kode.MIN_CONFIDENCE)
    c1, c2 = st.columns(2)
    c1.metric("Aturan dengan lift > 1 pada 4 tahun pembanding", f"{int((S['tahun_lift>1'] == 4).sum())} / {len(S)}")
    c2.metric("Aturan dengan confidence >= 0.70 pada 4 tahun pembanding", f"{int((S['tahun_conf>=0.70'] == 4).sum())} / {len(S)}")
    st.dataframe(S.round(3))

# ================================================================ 6. PROFIL WILAYAH
elif halaman == "Profil Wilayah":
    st.header("Profil konsumsi Tinggi per wilayah kepulauan")
    pilihan = st.multiselect("Komoditas", kode.ITEMS,
                             default=["beras", "singkong", "sagu", "ikan", "daging unggas", "telur", "kedelai", "terigu"])
    if pilihan:
        prof = kode.profil_wilayah(B, meta, pilihan)
        st.dataframe(prof)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        w = 0.8 / len(prof.index)
        for i, wil in enumerate(prof.index):
            ax.bar(np.arange(len(prof.columns)) + i * w, prof.loc[wil].values, w, label=wil)
        ax.set_xticks(np.arange(len(prof.columns)) + 0.4 - w / 2)
        ax.set_xticklabels(prof.columns, rotation=30, ha="right")
        ax.set_ylabel("Proporsi kab/kota berstatus Tinggi"); ax.legend(fontsize=7, ncol=3)
        st.pyplot(fig)
