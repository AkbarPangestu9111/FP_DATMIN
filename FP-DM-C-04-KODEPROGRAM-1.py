# -*- coding: utf-8 -*-
"""
FINAL PROJECT DATA MINING - KELOMPOK 4
Analisis Asosiasi pada Data Rata-Rata Konsumsi per Jenis Pangan Penduduk Indonesia
Tingkat Kabupaten dan Kota Tahun 2025 (Algoritma Apriori)

Alur:  1. Data Understanding  2. Data Preparation (selection, cleaning, transformation, transaksi)
       3. Modeling (Apriori + association rules)  4. Evaluation (sensitivitas, stabilitas lintas tahun, uji chi-square)
Dependensi: pandas, numpy, matplotlib, scipy  (Apriori diimplementasikan sendiri pada fungsi apriori())
Jalankan  : python FP-DM-C-04-KODEPROGRAM-1.py   (dataset: FP-DM-C-04-DATASET.csv di folder yang sama)
"""
import os
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency

DATA_PATH = "FP-DM-C-04-DATASET.csv"
OUT_DIR = "output"
FIG_DIR = os.path.join(OUT_DIR, "fig")
TAHUN = 2025
MIN_SUPPORT = 0.30
MIN_CONFIDENCE = 0.70
MIN_LIFT = 1.0
os.makedirs(FIG_DIR, exist_ok=True)

# Struktur hierarki dataset: kelompok -> komoditas rinci (baris kelompok di dataset adalah total dari komoditas rinci)
KELOMPOK = {
    "padi-padian": ["beras", "jagung", "terigu"],
    "umbi-umbian": ["singkong", "ubi jalar", "kentang", "sagu", "umbi lainnya"],
    "pangan hewani": ["daging ruminansia", "daging unggas", "telur", "susu", "ikan"],
    "minyak dan lemak": ["minyak kelapa", "minyak sawit", "minyak lainnya"],
    "buah/biji berminyak": ["kelapa", "kemiri"],
    "kacang-kacangan": ["kedelai", "kacang tanah", "kacang hijau", "kacang lain"],
    "gula": ["gula pasir", "gula merah"],
    "sayur dan buah": ["sayur", "buah"],
}
ITEMS = [k for v in KELOMPOK.values() for k in v]          # 26 komoditas rinci
KOM2KEL = {k: g for g, v in KELOMPOK.items() for k in v}


# =============================================================== 1. LOAD & DATA UNDERSTANDING
def load_raw(path=DATA_PATH):
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str)


def data_understanding(raw):
    info = {}
    info["jumlah_baris_mentah"] = len(raw)
    info["jumlah_kolom"] = raw.shape[1]
    info["baris_rusak_REF"] = int((raw["No"] == "#REF!").sum())
    info["baris_kosong_tahun"] = int(raw["Tahun"].isna().sum())
    info["varian_kelompok_mentah"] = int(raw["Kelompok_Bahan_Pangan"].nunique())
    info["varian_komoditas_mentah"] = int(raw["Komoditas"].nunique())
    valid = raw[raw["No"] != "#REF!"]
    konsumsi = pd.to_numeric(valid["Konsumsi_Pangan"].str.strip().replace({"-": np.nan}), errors="coerce")
    info["nilai_tidak_valid"] = int(konsumsi.isna().sum())          # '-', spasi, dan sel kosong
    info["tahun_nilai_tidak_valid"] = valid.loc[konsumsi.isna(), "Tahun"].value_counts().to_dict()
    info["baris_per_tahun"] = valid["Tahun"].value_counts().sort_index().to_dict()
    return info


# =============================================================== 2. DATA PREPARATION
def data_cleaning(raw):
    d = raw[raw["No"] != "#REF!"].dropna(subset=["Tahun"]).copy()          # buang baris rusak (#REF!)
    for c in ["Provinsi", "Kabupaten_Kota", "Kelompok_Bahan_Pangan", "Komoditas"]:
        d[c] = d[c].str.strip().str.replace(r"\s+", " ", regex=True)       # spasi ganda / spasi tepi
    d["kelompok"] = d["Kelompok_Bahan_Pangan"].str.lower()                 # samakan huruf besar/kecil
    d["komoditas"] = d["Komoditas"].str.lower()
    d["Tahun"] = d["Tahun"].astype(int)
    d["Kode_Wilayah"] = d["Kode_Wilayah"].astype(float).astype(int)
    d["konsumsi"] = pd.to_numeric(
        d["Konsumsi_Pangan"].str.strip().replace({"-": np.nan, "": np.nan}), errors="coerce")
    return d


def data_selection(d, tahun=TAHUN):
    return d[d["Tahun"] == tahun].copy()


def build_matrix(y):
    """Pivot: baris = kabupaten/kota (transaksi), kolom = 26 komoditas rinci (item)."""
    y = y[y["komoditas"].isin(ITEMS)]
    p = y.pivot_table(index="Kode_Wilayah", columns="komoditas", values="konsumsi", aggfunc="first")[ITEMS]
    meta = y.drop_duplicates("Kode_Wilayah").set_index("Kode_Wilayah")[["Provinsi", "Kabupaten_Kota"]]
    return p, meta.loc[p.index]


def transform_to_transactions(p, medians=None):
    """Diskretisasi: nilai > median komoditas = Tinggi, selain itu = Rendah. Hasil: matriks boolean 52 item."""
    medians = p.median() if medians is None else medians
    tinggi = (p > medians).add_suffix("_Tinggi")
    rendah = (p <= medians).add_suffix("_Rendah")
    return pd.concat([tinggi, rendah], axis=1), medians


# =============================================================== 3. MODELING: APRIORI
def apriori(B, min_support):
    """Apriori level-wise: L1 -> kandidat (join + prune) -> hitung support -> ulangi sampai kosong."""
    n = len(B)
    cols = list(B.columns)
    M = B.values
    idx = {c: i for i, c in enumerate(cols)}
    min_count = int(np.ceil(min_support * n - 1e-9))
    cnt = M.sum(axis=0)
    level = [(c,) for i, c in enumerate(sorted(cols)) if cnt[idx[c]] >= min_count]
    result = [(frozenset(c), int(cnt[idx[c[0]]])) for c in level]
    kandidat = {1: len(cols)}
    k = 1
    while level:
        k += 1
        prev = set(level)
        cand = set()
        for a, b in combinations(level, 2):
            if a[:-1] == b[:-1]:                                            # join
                c = a + (b[-1],)
                if all(tuple(x for x in c if x != y) in prev for y in c):   # prune (sifat anti-monotone)
                    cand.add(c)
        kandidat[k] = len(cand)
        nxt = []
        for c in sorted(cand):
            m = M[:, idx[c[0]]].copy()
            for it in c[1:]:
                m &= M[:, idx[it]]
            s = int(m.sum())
            if s >= min_count:
                nxt.append((c, s))
        result += [(frozenset(c), s) for c, s in nxt]
        level = [c for c, _ in nxt]
    F = pd.DataFrame({"itemsets": [r[0] for r in result], "count": [r[1] for r in result]})
    F["support"] = F["count"] / n
    F["k"] = F["itemsets"].map(len)
    F.attrs["kandidat"] = kandidat          # jumlah kandidat itemset per level (setelah join + prune)
    return F


def association_rules(F, min_confidence):
    sup = dict(zip(F["itemsets"], F["support"]))
    rows = []
    for s, ssup, k in zip(F["itemsets"], F["support"], F["k"]):
        if k < 2:
            continue
        for r in range(1, k):
            for a in combinations(sorted(s), r):
                A = frozenset(a)
                C = s - A
                conf = ssup / sup[A]
                if conf >= min_confidence:
                    rows.append((A, C, sup[A], sup[C], ssup, conf, conf / sup[C]))
    R = pd.DataFrame(rows, columns=["antecedents", "consequents", "antecedent_support",
                                    "consequent_support", "support", "confidence", "lift"])
    R["leverage"] = R["support"] - R["antecedent_support"] * R["consequent_support"]
    R["conviction"] = np.where(R["confidence"] < 1, (1 - R["consequent_support"]) / (1 - R["confidence"]), np.inf)
    R["rule"] = R["antecedents"].map(lambda s: " + ".join(sorted(s))) + "  =>  " + \
                R["consequents"].map(lambda s: " + ".join(sorted(s)))
    return R


def hubungan_item(B, item):
    """Support gabungan, confidence, dan lift item terpilih terhadap semua item komoditas lain (tanpa ambang minimum)."""
    a = B[item]
    dasar = item.rsplit("_", 1)[0]
    rows = []
    for c in B.columns:
        if c.rsplit("_", 1)[0] == dasar:
            continue
        sup_ac = (a & B[c]).mean()
        conf = sup_ac / a.mean()
        rows.append((c, sup_ac, conf, conf / B[c].mean()))
    return pd.DataFrame(rows, columns=["item", "support", "confidence", "lift"]).sort_values("lift", ascending=False)


def chi2_rule(B, A, C):
    """Uji chi-square independensi antecedent vs consequent (tabel kontingensi 2x2)."""
    a = B[list(A)].all(axis=1)
    c = B[list(C)].all(axis=1)
    tab = pd.crosstab(a, c).reindex(index=[False, True], columns=[False, True], fill_value=0)
    chi2, p, _, _ = chi2_contingency(tab.values, correction=False)
    return chi2, p


# =============================================================== 4. EVALUATION
def sensitivity(B, supports=(0.20, 0.25, 0.30, 0.35), confs=(0.60, 0.70, 0.80, 0.90)):
    rows = []
    for s in supports:
        F = apriori(B, s)
        R = association_rules(F, 0.0)
        for c in confs:
            r = R[(R["confidence"] >= c) & (R["lift"] > 1)]
            rows.append({"min_support": s, "min_confidence": c, "frequent_itemset": len(F),
                         "jumlah_rule_lift_gt_1": len(r), "rata_rata_lift": r["lift"].mean() if len(r) else np.nan})
    return pd.DataFrame(rows)


def stability_across_years(d, rules_df):
    """Rule hasil tahun 2025 diuji ulang pada tahun 2021-2024 (median tiap tahun dihitung dari tahun itu sendiri)."""
    out = {}
    for th in [2021, 2022, 2023, 2024]:
        p, _ = build_matrix(data_selection(d, th))
        Bt, _ = transform_to_transactions(p.dropna())
        res = []
        for A, C in zip(rules_df["antecedents"], rules_df["consequents"]):
            a = Bt[list(A)].all(axis=1)
            c = Bt[list(C)].all(axis=1)
            sup_ac = (a & c).mean()
            conf = sup_ac / a.mean() if a.mean() > 0 else 0
            res.append((conf, conf / c.mean() if c.mean() > 0 else 0))
        out[th] = res
    S = rules_df[["rule", "support", "confidence", "lift"]].copy()
    for th in out:
        S[f"conf_{th}"] = [x[0] for x in out[th]]
        S[f"lift_{th}"] = [x[1] for x in out[th]]
    S["tahun_conf>=0.70"] = (S[[f"conf_{t}" for t in out]] >= MIN_CONFIDENCE).sum(axis=1)
    S["tahun_lift>1"] = (S[[f"lift_{t}" for t in out]] > 1).sum(axis=1)
    return S


# =============================================================== PROFIL WILAYAH (untuk pembahasan)
WILAYAH = {
    "Jawa-Bali": ["DKI Jakarta", "Jawa Barat", "Jawa Tengah", "DI Yogyakarta", "Jawa Timur", "Banten", "Bali"],
    "Sumatera": ["Aceh", "Sumatera Utara", "Sumatera Barat", "Riau", "Jambi", "Sumatera Selatan", "Bengkulu",
                 "Lampung", "Bangka Belitung", "Kepulauan Riau"],
    "Kalimantan": ["Kalimantan Barat", "Kalimantan Tengah", "Kalimantan Selatan", "Kalimantan Timur", "Kalimantan Utara"],
    "Sulawesi": ["Sulawesi Utara", "Sulawesi Tengah", "Sulawesi Selatan", "Sulawesi Tenggara", "Gorontalo", "Sulawesi Barat"],
    "Nusa Tenggara": ["Nusa Tenggara Barat", "Nusa Tenggara Timur"],
    "Maluku-Papua": ["Maluku", "Maluku Utara", "Papua Barat", "Papua Barat Daya", "Papua Selatan", "Papua Pegunungan",
                     "Papua", "Papua Tengah"],
}
PROV2WIL = {pv: w for w, lst in WILAYAH.items() for pv in lst}


def profil_wilayah(B, meta, items):
    """Proporsi kabupaten/kota berstatus Tinggi untuk komoditas terpilih pada tiap wilayah kepulauan."""
    X = B[[f"{i}_Tinggi" for i in items]].copy()
    X.columns = items
    X["wilayah"] = meta["Provinsi"].map(PROV2WIL)
    return X.groupby("wilayah").mean().round(2).reindex(list(WILAYAH.keys()))


def komposisi_pola(B, meta, pola):
    """Sebaran wilayah kepulauan dari kabupaten/kota yang memenuhi seluruh item pada sebuah pola (itemset)."""
    wil = meta["Provinsi"].map(PROV2WIL)
    hasil = {}
    for nama, items in pola.items():
        m = B[list(items)].all(axis=1)
        n_pola = wil[m].value_counts().reindex(list(WILAYAH.keys()), fill_value=0)
        n_total = wil.value_counts().reindex(list(WILAYAH.keys()))
        hasil[nama] = pd.DataFrame({"jumlah": n_pola, "persen_wilayah": (n_pola / n_total * 100).round(0)})
    return pd.concat(hasil, names=["pola", "wilayah"])


POLA_UTAMA = {
    "unggas_R + telur_R + kedelai_R": ["daging unggas_Rendah", "telur_Rendah", "kedelai_Rendah"],
    "unggas_T + telur_T": ["daging unggas_Tinggi", "telur_Tinggi"],
    "kedelai_T + terigu_T": ["kedelai_Tinggi", "terigu_Tinggi"],
    "sagu_T + ikan_T + kedelai_R": ["sagu_Tinggi", "ikan_Tinggi", "kedelai_Rendah"],
    "singkong_T + ubi jalar_T": ["singkong_Tinggi", "ubi jalar_Tinggi"],
}


# =============================================================== VISUALISASI
def make_figures(p, meta, B, F, R):
    plt.rcParams.update({"font.family": "serif", "font.size": 9})
    # (a) distribusi konsumsi per komoditas (boxplot)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot([p[c].values for c in ITEMS], showfliers=False)
    ax.set_xticklabels(ITEMS, rotation=90)
    ax.set_yscale("log"); ax.set_ylabel("Rata-rata konsumsi (skala log)"); ax.set_title("Distribusi konsumsi per komoditas, 2025")
    fig.tight_layout(); fig.savefig(f"{FIG_DIR}/01_boxplot_komoditas.png", dpi=200); plt.close(fig)
    # (b) rata-rata konsumsi per komoditas
    fig, ax = plt.subplots(figsize=(8, 5))
    m = p.mean().sort_values()
    ax.barh(m.index, m.values, color="#2b6e8f"); ax.set_xscale("log")
    ax.set_xlabel("Rata-rata konsumsi (skala log)"); ax.set_title("Rata-rata konsumsi komoditas, 2025")
    fig.tight_layout(); fig.savefig(f"{FIG_DIR}/02_rata_rata_komoditas.png", dpi=200); plt.close(fig)
    # (c) heatmap korelasi Spearman antar komoditas
    fig, ax = plt.subplots(figsize=(8, 7))
    cm = p.corr(method="spearman")
    im = ax.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(ITEMS))); ax.set_xticklabels(ITEMS, rotation=90)
    ax.set_yticks(range(len(ITEMS))); ax.set_yticklabels(ITEMS)
    fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title("Korelasi Spearman antar komoditas, 2025")
    fig.tight_layout(); fig.savefig(f"{FIG_DIR}/03_korelasi.png", dpi=200); plt.close(fig)
    # (d) jumlah frequent itemset per level
    fig, ax = plt.subplots(figsize=(5, 3.5))
    c = F["k"].value_counts().sort_index()
    ax.bar([f"L{k}" for k in c.index], c.values, color="#2b6e8f")
    for i, v in enumerate(c.values):
        ax.text(i, v, str(v), ha="center", va="bottom")
    ax.set_title(f"Frequent itemset (min support = {MIN_SUPPORT})")
    fig.tight_layout(); fig.savefig(f"{FIG_DIR}/04_frequent_itemset.png", dpi=200); plt.close(fig)
    # (e) scatter support-confidence-lift
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sc = ax.scatter(R["support"], R["confidence"], c=R["lift"], cmap="viridis", s=18)
    fig.colorbar(sc, label="Lift"); ax.set_xlabel("Support"); ax.set_ylabel("Confidence")
    ax.set_title("Sebaran aturan asosiasi")
    fig.tight_layout(); fig.savefig(f"{FIG_DIR}/05_scatter_rules.png", dpi=200); plt.close(fig)
    # (f) top 15 rule berdasarkan lift
    fig, ax = plt.subplots(figsize=(9, 5))
    t = R.sort_values(["lift", "confidence"], ascending=False).head(15).iloc[::-1]
    ax.barh(t["rule"], t["lift"], color="#c0562e")
    ax.set_xlabel("Lift"); ax.set_title("15 aturan asosiasi dengan lift tertinggi")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout(); fig.savefig(f"{FIG_DIR}/06_top_rules.png", dpi=200); plt.close(fig)


def fig_profil(prof):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    w = 0.8 / len(prof.index)
    for i, wil in enumerate(prof.index):
        ax.bar(np.arange(len(prof.columns)) + i * w, prof.loc[wil].values, w, label=wil)
    ax.set_xticks(np.arange(len(prof.columns)) + 0.4 - w / 2)
    ax.set_xticklabels(prof.columns, rotation=30, ha="right")
    ax.set_ylabel("Proporsi kab/kota berstatus Tinggi"); ax.legend(fontsize=7, ncol=3)
    ax.set_title("Profil konsumsi Tinggi per wilayah kepulauan")
    fig.tight_layout(); fig.savefig(f"{FIG_DIR}/07_profil_wilayah.png", dpi=200); plt.close(fig)


def main():
    raw = load_raw()
    du = data_understanding(raw)
    print("DATA UNDERSTANDING:", du)

    d = data_cleaning(raw)
    y = data_selection(d, TAHUN)
    print("Setelah cleaning:", len(d), "baris | tahun", TAHUN, ":", len(y), "baris,",
          y["Kode_Wilayah"].nunique(), "kab/kota,", y["Provinsi"].nunique(), "provinsi")
    print("Missing value 2025:", int(y["konsumsi"].isna().sum()), "| duplikat:",
          int(y.duplicated(["Kode_Wilayah", "komoditas"]).sum()))

    p, meta = build_matrix(y)
    B, medians = transform_to_transactions(p)
    print("Matriks transaksi:", B.shape)

    F = apriori(B, MIN_SUPPORT)
    print("Frequent itemset per level:", F["k"].value_counts().sort_index().to_dict())
    R_all = association_rules(F, 0.0)
    R = R_all[(R_all["confidence"] >= MIN_CONFIDENCE) & (R_all["lift"] > MIN_LIFT)].copy()
    R = R.sort_values(["lift", "confidence", "support"], ascending=False).reset_index(drop=True)
    print("Jumlah rule (conf>=%.2f, lift>1): %d" % (MIN_CONFIDENCE, len(R)))

    chi = [chi2_rule(B, A, C) for A, C in zip(R["antecedents"], R["consequents"])]
    R["chi2"] = [c[0] for c in chi]
    R["p_value"] = [c[1] for c in chi]
    R["signifikan_bonferroni"] = R["p_value"] < 0.05 / len(R)

    sens = sensitivity(B)
    stab = stability_across_years(d, R)

    # simpan tabel
    p.round(2).to_csv(f"{OUT_DIR}/matriks_konsumsi_2025.csv")
    B.astype(int).to_csv(f"{OUT_DIR}/matriks_transaksi_2025.csv")
    medians.rename("median").to_csv(f"{OUT_DIR}/median_per_komoditas.csv")
    F.assign(itemsets=F["itemsets"].map(lambda s: " + ".join(sorted(s)))).to_csv(f"{OUT_DIR}/frequent_itemset.csv", index=False)
    R.drop(columns=["antecedents", "consequents"]).to_csv(f"{OUT_DIR}/association_rules.csv", index=False)
    sens.to_csv(f"{OUT_DIR}/sensitivitas.csv", index=False)
    stab.to_csv(f"{OUT_DIR}/stabilitas_lintas_tahun.csv", index=False)
    make_figures(p, meta, B, F, R)
    prof = profil_wilayah(B, meta, ["beras", "singkong", "sagu", "ikan", "daging unggas", "telur", "kedelai", "terigu"])
    prof.to_csv(f"{OUT_DIR}/profil_wilayah.csv")
    fig_profil(prof)
    print("Kandidat per level:", F.attrs["kandidat"])
    komposisi_pola(B, meta, POLA_UTAMA).to_csv(f"{OUT_DIR}/komposisi_pola_wilayah.csv")
    hubungan_item(B, "beras_Tinggi").to_csv(f"{OUT_DIR}/hubungan_beras_tinggi.csv", index=False)

    print(R[["rule", "support", "confidence", "lift"]].head(10).to_string())
    print(sens.to_string())
    print("Rule stabil (lift>1 pada 4 tahun pembanding):", int((stab["tahun_lift>1"] == 4).sum()), "dari", len(stab))
    print("Rule signifikan (Bonferroni):", int(R["signifikan_bonferroni"].sum()), "dari", len(R))


if __name__ == "__main__":
    main()
