import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

st.set_page_config(page_title="Klasifikasi Aktivitas Manusia (HAR)", page_icon="🏃", layout="wide")

DATA_FILE = "test.csv"  # letakkan file CSV di folder yang sama dengan app ini
TARGET = "Activity"
ID_COL = "subject"  # ID peserta, bukan fitur sensor

WARNA = {
    "LAYING": "#6366F1",
    "SITTING": "#F59E0B",
    "STANDING": "#10B981",
    "WALKING": "#EF4444",
    "WALKING_UPSTAIRS": "#EC4899",
    "WALKING_DOWNSTAIRS": "#0EA5E9",
}
IKON = {"LAYING": "🛌", "SITTING": "🪑", "STANDING": "🧍", "WALKING": "🚶",
        "WALKING_UPSTAIRS": "🔼", "WALKING_DOWNSTAIRS": "🔽"}
# ---------------------------------------------------------------- TEMA WARNA
# Ganti satu baris ini untuk mengubah seluruh warna aplikasi:
# "Mint", "Langit", "Krem", "Lavender", atau "Gelap"
TEMA_AKTIF = "Mint"

TEMA = {
    "Mint": dict(
        bg="#ECFDF5", sb1="#D1FAE5", sb2="#A7F3D0", garis="#A7F3D0", kartu="#FFFFFF",
        teks="#1E293B", judul="#064E3B", redup="#4B6358", primer="#059669", aksen="#34D399",
        skala="Greens", h1="#059669", h2="#0D9488", h3="#0EA5E9", plotly="plotly_white"),
    "Langit": dict(
        bg="#F0F9FF", sb1="#E0F2FE", sb2="#BAE6FD", garis="#BAE6FD", kartu="#FFFFFF",
        teks="#1E293B", judul="#0C4A6E", redup="#475569", primer="#2563EB", aksen="#60A5FA",
        skala="Blues", h1="#2563EB", h2="#4F46E5", h3="#7C3AED", plotly="plotly_white"),
    "Krem": dict(
        bg="#FFFBEB", sb1="#FEF3C7", sb2="#FDE68A", garis="#FDE68A", kartu="#FFFFFF",
        teks="#292524", judul="#78350F", redup="#78716C", primer="#D97706", aksen="#FBBF24",
        skala="Oranges", h1="#F59E0B", h2="#EA580C", h3="#DB2777", plotly="plotly_white"),
    "Lavender": dict(
        bg="#F6F8FC", sb1="#EEF2FF", sb2="#E0E7FF", garis="#DDE3F5", kartu="#FFFFFF",
        teks="#1E293B", judul="#1E1B4B", redup="#64748B", primer="#4F46E5", aksen="#A78BFA",
        skala="Purples", h1="#4F46E5", h2="#7C3AED", h3="#EC4899", plotly="plotly_white"),
    "Gelap": dict(  # butuh .streamlit/config.toml dengan base = "dark" (lihat catatan)
        bg="#0F172A", sb1="#1E293B", sb2="#172033", garis="#334155", kartu="#1E293B",
        teks="#E2E8F0", judul="#F8FAFC", redup="#94A3B8", primer="#818CF8", aksen="#A78BFA",
        skala="Purples", h1="#4F46E5", h2="#7C3AED", h3="#EC4899", plotly="plotly_dark"),
}[TEMA_AKTIF]
PRIMER = TEMA["primer"]

# ---------------------------------------------------------------- STYLE
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input {font-family: 'Inter', sans-serif !important;}
.stApp {background: __BG__; color: __TEKS__;}
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px;}
footer, #MainMenu {visibility: hidden;}
[data-testid="stHeader"] {background: transparent;}

[data-testid="stSidebar"] {background: linear-gradient(180deg, __SB1__ 0%, __SB2__ 100%);
    border-right: 1px solid __GARIS__;}
[data-testid="stSidebar"] * {color: __TEKS__;}
[data-testid="stSidebar"] h3 {color: __JUDUL__;}

.hero {background: linear-gradient(135deg, __H1__ 0%, __H2__ 55%, __H3__ 100%);
    border-radius: 24px; padding: 38px 40px; margin-bottom: 26px;
    box-shadow: 0 12px 32px rgba(0,0,0,.18); position: relative; overflow: hidden;}
.hero::after {content:""; position:absolute; right:-60px; top:-60px; width:240px; height:240px;
    background: rgba(255,255,255,.12); border-radius: 50%;}
.hero h1 {margin:0; font-size: 2.1rem; font-weight: 800; color:#fff !important; line-height:1.2;}
.hero p {margin:10px 0 0 0; font-size: 1.02rem; color:#fff !important; opacity:.92; max-width: 720px;}
.badge {display:inline-block; background: rgba(255,255,255,.22); color:#fff !important; padding: 4px 12px;
    border-radius: 999px; font-size:.78rem; font-weight:600; margin-bottom:12px;}

.phead {margin-bottom: 18px;}
.phead h1 {font-size: 1.9rem; font-weight: 800; margin:0; color:__JUDUL__;}
.phead p {color:__REDUP__; margin:4px 0 0 0;}

.kartu {background:__KARTU__; padding:22px; border-radius:18px; border:1px solid __GARIS__;
    box-shadow:0 2px 10px rgba(15,23,42,.06); height:100%; transition:.2s;}
.kartu:hover {transform: translateY(-3px); box-shadow:0 10px 24px rgba(0,0,0,.12);}
.kartu .ikon {font-size:1.7rem; margin-bottom:8px;}
.kartu h4 {margin:0 0 6px 0; font-size:1.02rem; color:__JUDUL__;}
.kartu p {margin:0; color:__REDUP__; font-size:.9rem;}
.seksi {font-size:1.2rem; font-weight:700; color:__JUDUL__; margin: 26px 0 12px 0;}
.anggota {display:flex; align-items:center; gap:12px; background:__KARTU__; padding:14px 18px;
    border-radius:14px; border:1px solid __GARIS__; margin-bottom:10px;}
.avatar {width:42px; height:42px; border-radius:50%; background:linear-gradient(135deg,__H1__,__H3__);
    color:#fff; display:flex; align-items:center; justify-content:center; font-weight:700;}
.anggota b {color:__JUDUL__;} .anggota span {color:__REDUP__; font-size:.85rem;}

[data-testid="stMetric"] {background:__KARTU__; padding:16px 20px; border-radius:16px;
    border:1px solid __GARIS__; box-shadow:0 2px 10px rgba(15,23,42,.06);}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {color:__REDUP__; font-weight:500;}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {color:__PRIMER__; font-weight:800;}

.stTabs [data-baseweb="tab-list"] {gap:6px;}
.stTabs [data-baseweb="tab"] {background:__KARTU__; border-radius:10px 10px 0 0; padding:8px 18px;}
.stTabs [aria-selected="true"] {color:__PRIMER__; font-weight:700;}
.stButton>button, .stDownloadButton>button, [data-testid="stFormSubmitButton"]>button {
    border-radius: 12px; font-weight: 600; padding: 8px 22px;}
[data-testid="stDataFrame"] {border-radius: 14px; overflow: hidden; border:1px solid __GARIS__;}
[data-testid="stForm"] {background:__KARTU__; border-radius:18px; border:1px solid __GARIS__; padding:20px;}
</style>
"""
for _k, _v in TEMA.items():
    CSS = CSS.replace(f"__{_k.upper()}__", str(_v))
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- HELPER UI
def hero(judul, sub, badge="Tugas Machine Learning"):
    st.markdown(f'<div class="hero"><div class="badge">{badge}</div><h1>{judul}</h1><p>{sub}</p></div>',
                unsafe_allow_html=True)


def header(judul, sub=""):
    st.markdown(f'<div class="phead"><h1>{judul}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


def seksi(teks):
    st.markdown(f'<div class="seksi">{teks}</div>', unsafe_allow_html=True)


def kartu(ikon, judul, isi):
    return f'<div class="kartu"><div class="ikon">{ikon}</div><h4>{judul}</h4><p>{isi}</p></div>'


def tema(fig, h=380):
    fig.update_layout(template=TEMA["plotly"], height=h, margin=dict(l=10, r=10, t=40, b=10),
                      font=dict(family="Inter"), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=1.12, x=0))
    return fig


def tampil(fig, h=380):
    st.plotly_chart(tema(fig, h), width="stretch")


# ---------------------------------------------------------------- DATA & MODEL
if not os.path.exists(DATA_FILE):
    st.error(f"File **{DATA_FILE}** tidak ditemukan. Letakkan di folder yang sama dengan file aplikasi ini.")
    st.stop()


@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE)


@st.cache_data
def siapkan_data():
    df = load_data()
    le = LabelEncoder()
    y = le.fit_transform(df[TARGET])
    X = df.drop(columns=[TARGET, ID_COL], errors="ignore")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler().fit(X_tr)
    return X, y, X_tr, X_te, y_tr, y_te, scaler, le


@st.cache_resource
def latih_model():
    X, y, X_tr, X_te, y_tr, y_te, scaler, le = siapkan_data()
    Xs_tr, Xs_te = scaler.transform(X_tr), scaler.transform(X_te)

    # 1) Baseline
    base = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1).fit(Xs_tr, y_tr)
    acc_base = accuracy_score(y_te, base.predict(Xs_te))

    # 2) Random Forest + PCA (95% varians)
    pca = PCA(n_components=0.95, random_state=42).fit(Xs_tr)
    rf_pca = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1).fit(
        pca.transform(Xs_tr), y_tr)
    acc_pca = accuracy_score(y_te, rf_pca.predict(pca.transform(Xs_te)))

    # 3) Random Forest + GridSearchCV (grid dibuat kecil agar tidak terlalu lama)
    grid = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        {"n_estimators": [100, 200], "max_depth": [None, 20], "min_samples_split": [2, 5]},
        cv=3, scoring="f1_macro", n_jobs=1).fit(X_tr, y_tr)
    best = grid.best_estimator_
    pred = best.predict(X_te)

    return dict(
        acc_base=acc_base, acc_pca=acc_pca, n_pca=pca.n_components_,
        acc_best=accuracy_score(y_te, pred), best=best, best_params=grid.best_params_,
        cv_score=grid.best_score_, pred=pred,
        laporan=pd.DataFrame(classification_report(
            y_te, pred, target_names=le.classes_, output_dict=True)).T.round(3),
        cm=confusion_matrix(y_te, pred),
        imp=pd.Series(best.feature_importances_, index=X.columns).sort_values(ascending=False),
    )


# ---------------------------------------------------------------- HALAMAN
def beranda():
    hero("Klasifikasi Aktivitas Manusia dari Sensor Ponsel",
         "Dashboard interaktif berbasis machine learning untuk mengenali aktivitas (berjalan, duduk, "
         "berbaring, dll.) dari data akselerometer dan giroskop, mulai dari eksplorasi data sampai prediksi massal.")

    seksi("📌 Tentang Proyek")
    st.write("Proyek ini memprediksi **aktivitas fisik** seseorang (6 kelas) berdasarkan 561 fitur yang "
             "diekstraksi dari sinyal sensor ponsel (dataset *Human Activity Recognition Using Smartphones*). "
             "Teknologi ini dipakai pada aplikasi kesehatan, olahraga, dan pemantauan lansia.")

    seksi("🧭 Alur Website")
    c = st.columns(4)
    alur = [("🔍", "1. Pengantar", "Tentang dataset dan eksplorasi data (EDA)."),
            ("⚙️", "2. Pengolahan", "Preprocessing dan reduksi dimensi dengan PCA."),
            ("🤖", "3. Modelling", "Pelatihan, optimasi, dan evaluasi model."),
            ("🚀", "4. Penerapan", "Prediksi satu sampel, prediksi massal, dan kesimpulan.")]
    for col, (i, j, d) in zip(c, alur):
        col.markdown(kartu(i, j, d), unsafe_allow_html=True)

    seksi("🏆 Hasil Utama")
    with st.spinner("Menyiapkan model (pertama kali agak lama)..."):
        m = latih_model()
    c = st.columns(4)
    c[0].metric("Jumlah Data", f"{len(load_data()):,}")
    c[1].metric("Akurasi Baseline", f"{m['acc_base']*100:.2f}%")
    c[2].metric("Akurasi Setelah Optimasi", f"{m['acc_best']*100:.2f}%",
                f"{(m['acc_best']-m['acc_base'])*100:+.2f}%")
    c[3].metric("Komponen PCA (95%)", m["n_pca"])

    seksi("👥 Anggota Kelompok")
    c = st.columns(3)
    for col, (n, nim) in zip(c, [("Dzaky Athaya Shaputra", "241011402358"),
                                 ("M Dafa Marsya Robby", "241011400527"),
                                 ("Alvien Dwiki Nafriza", "241011400538")]):
        col.markdown(f'<div class="anggota"><div class="avatar">{n[0]}</div>'
                     f'<div><b>{n}</b><br><span>{nim}</span></div></div>', unsafe_allow_html=True)


def tentang_dataset():
    df = load_data()
    header("Tentang Dataset", "Mengenal data yang dipakai dalam proyek ini")

    c = st.columns(3)
    c[0].markdown(kartu("📖", "Latar Belakang",
        "Sensor akselerometer dan giroskop pada ponsel merekam gerakan penggunanya. Data direkam dari "
        "para peserta yang melakukan aktivitas sehari-hari dengan ponsel di pinggang."), unsafe_allow_html=True)
    c[1].markdown(kartu("⚠️", "Masalah",
        "Sinyal sensor mentah sulit dibaca manusia. Diperlukan model yang dapat mengubah 561 fitur "
        "numerik menjadi label aktivitas secara otomatis."), unsafe_allow_html=True)
    c[2].markdown(kartu("🎯", "Tujuan",
        "Membangun model yang mengklasifikasikan 6 aktivitas dengan akurat dan menyajikannya "
        "dalam website interaktif."), unsafe_allow_html=True)

    st.write("")
    t1, t2, t3 = st.tabs(["🧬 Struktur Fitur", "🗂️ Data Mentah", "📊 Distribusi Aktivitas"])

    with t1:
        fitur = df.drop(columns=[TARGET, ID_COL])
        info = pd.DataFrame({"Tipe Data": fitur.dtypes.astype(str), "Min": fitur.min().round(3),
                             "Maks": fitur.max().round(3), "Rata-rata": fitur.mean().round(3),
                             "Missing": fitur.isna().sum()})
        info.index.name = "Fitur"
        st.dataframe(info, width="stretch", height=380)
        st.caption(f"{fitur.shape[1]} fitur sensor. Kolom `{ID_COL}` (ID peserta) dan `{TARGET}` (label) tidak dihitung sebagai fitur.")
        st.download_button("⬇️ Download struktur fitur (CSV)",
                           info.reset_index().to_csv(index=False).encode("utf-8-sig"),
                           "struktur_fitur.csv", "text/csv", key="dl_struktur")

    with t2:
        tampil_kolom = list(df.columns[:6]) + [ID_COL, TARGET]
        st.dataframe(df[tampil_kolom].head(50), width="stretch", height=380)
        st.caption(f"Menampilkan 6 fitur pertama dan 2 kolom terakhir dari 50 baris awal "
                   f"({df.shape[0]:,} baris × {df.shape[1]} kolom total)")
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Download dataset lengkap (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                           "dataset_har.csv", "text/csv", key="dl_full")
        d2.download_button("⬇️ Download 50 baris pertama (CSV)", df.head(50).to_csv(index=False).encode("utf-8-sig"),
                           "dataset_sampel_50.csv", "text/csv", key="dl_sample")

    with t3:
        dist = df[TARGET].value_counts().reset_index()
        dist.columns = [TARGET, "Jumlah"]
        dist["Persen (%)"] = (dist["Jumlah"] / dist["Jumlah"].sum() * 100).round(2)
        fig_pie = tema(px.pie(dist, names=TARGET, values="Jumlah", hole=.55,
                              color=TARGET, color_discrete_map=WARNA), 380)
        fig_bar = tema(px.bar(dist, x=TARGET, y="Jumlah", color=TARGET, text="Jumlah",
                              color_discrete_map=WARNA), 380)
        c1, c2 = st.columns(2)
        c1.plotly_chart(fig_pie, width="stretch")
        c2.plotly_chart(fig_bar, width="stretch")
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Download tabel distribusi (CSV)", dist.to_csv(index=False).encode("utf-8-sig"),
                           "distribusi_aktivitas.csv", "text/csv", key="dl_dist")
        d2.download_button("⬇️ Download grafik (HTML interaktif)",
                           fig_bar.to_html(include_plotlyjs="cdn").encode(),
                           "grafik_distribusi.html", "text/html", key="dl_grafik")


def eda():
    df = load_data()
    X = df.drop(columns=[TARGET, ID_COL])
    header("Eksplorasi Data (EDA)", "Pola dan hubungan antar fitur")

    t1, t2, t3, t4 = st.tabs(["📋 Statistik", "📈 Distribusi", "🧩 Fitur vs Aktivitas", "🔗 Fitur Paling Membedakan"])
    with t1:
        st.dataframe(X.describe().T.round(3), width="stretch", height=420)
    with t2:
        fitur = st.selectbox("Pilih fitur", list(X.columns), index=0, key="eda_dist")
        tampil(px.histogram(df, x=fitur, color=TARGET, barmode="overlay", opacity=.65,
                            color_discrete_map=WARNA, marginal="box"), 460)
    with t3:
        fitur = st.selectbox("Pilih fitur", list(X.columns), index=3, key="eda_box")
        tampil(px.box(df, x=TARGET, y=fitur, color=TARGET, color_discrete_map=WARNA), 460)
    with t4:
        f_skor, _ = f_classif(X, df[TARGET])
        top = (pd.Series(f_skor, index=X.columns).sort_values(ascending=False).head(15)
               .sort_values().reset_index())
        top.columns = ["Fitur", "Skor F (ANOVA)"]
        st.caption("Semakin tinggi skor F, semakin berbeda nilai fitur tersebut antar aktivitas.")
        tampil(px.bar(top, x="Skor F (ANOVA)", y="Fitur", orientation="h",
                      color="Skor F (ANOVA)", color_continuous_scale=TEMA["skala"]), 520)
        seksi("Korelasi antar 10 fitur teratas")
        kor = X[top["Fitur"].tail(10)].corr().round(2)
        tampil(px.imshow(kor, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1), 520)


def preprocessing():
    X, y, X_tr, X_te, y_tr, y_te, scaler, le = siapkan_data()
    df = load_data()
    header("Preprocessing", "Menyiapkan data sebelum dilatih")

    seksi("1️⃣ Pengecekan Data")
    c = st.columns(3)
    c[0].metric("Missing Value", int(df.isna().sum().sum()))
    c[1].metric("Data Duplikat", int(df.duplicated().sum()))
    c[2].metric("Jumlah Fitur", X.shape[1])
    st.caption(f"Kolom `{ID_COL}` dibuang dari fitur karena hanya ID peserta, bukan hasil pengukuran sensor.")

    c1, c2 = st.columns(2)
    with c1:
        seksi("2️⃣ Encoding Target")
        st.dataframe(pd.DataFrame({"Label": le.classes_, "Kode": range(len(le.classes_))}),
                     hide_index=True, width="stretch")
    with c2:
        seksi("3️⃣ Split Data (80:20, stratified)")
        a, b = st.columns(2)
        a.metric("Data Latih", len(X_tr))
        b.metric("Data Uji", len(X_te))

    seksi("4️⃣ Standarisasi (StandardScaler)")
    st.write("Fitur distandarisasi (rata-rata 0, standar deviasi 1) memakai data latih saja "
             "supaya tidak terjadi data leakage. Contoh 5 baris dan 8 fitur pertama:")
    st.dataframe(pd.DataFrame(scaler.transform(X_tr)[:5, :8], columns=X.columns[:8]).round(3),
                 width="stretch")

    seksi("5️⃣ Keseimbangan Kelas pada Data Latih")
    st.write("Distribusi kelas relatif seimbang, sehingga tidak diperlukan resampling.")
    dist = pd.Series(le.inverse_transform(y_tr)).value_counts().reset_index()
    dist.columns = [TARGET, "Jumlah"]
    tampil(px.bar(dist, x=TARGET, y="Jumlah", color=TARGET, text="Jumlah", color_discrete_map=WARNA), 320)


def pca_page():
    X, y, X_tr, X_te, y_tr, y_te, scaler, le = siapkan_data()
    header("Reduksi Dimensi (PCA)", "Meringkas 561 fitur tanpa kehilangan banyak informasi")
    Xs = scaler.transform(X_tr)
    pca = PCA().fit(Xs)
    kum = np.cumsum(pca.explained_variance_ratio_)
    n95 = int(np.argmax(kum >= 0.95) + 1)

    c = st.columns(3)
    c[0].metric("Fitur Asli", X.shape[1])
    c[1].metric("Komponen (95% varians)", n95)
    c[2].metric("Pengurangan", f"{(1 - n95 / X.shape[1]) * 100:.0f}%")

    t1, t2 = st.tabs(["📉 Explained Variance", "🔵 Visualisasi 2D"])
    with t1:
        fig = go.Figure(go.Scatter(x=list(range(1, len(kum) + 1)), y=kum, mode="lines",
                                   line=dict(color=PRIMER, width=3), name="Varians kumulatif"))
        fig.add_hline(y=.95, line_dash="dash", line_color="#EF4444", annotation_text="95%")
        fig.add_vline(x=n95, line_dash="dash", line_color="#10B981", annotation_text=f"{n95} komponen")
        fig.update_layout(xaxis_title="Jumlah Komponen", yaxis_title="Varians Kumulatif")
        tampil(fig, 420)
    with t2:
        p2 = PCA(n_components=2).fit_transform(Xs)
        dfp = pd.DataFrame({"PC1": p2[:, 0], "PC2": p2[:, 1], TARGET: le.inverse_transform(y_tr)})
        tampil(px.scatter(dfp, x="PC1", y="PC2", color=TARGET, opacity=.6, color_discrete_map=WARNA), 480)


def modelling():
    header("Modelling & Evaluasi", "Perbandingan model, optimasi, dan performa akhir")
    with st.spinner("Melatih model (pertama kali agak lama)..."):
        m = latih_model()
    le = siapkan_data()[-1]

    seksi("⚖️ Perbandingan Model")
    hasil = pd.DataFrame({
        "Model": ["RF Baseline", f"RF + PCA ({m['n_pca']})", "RF + GridSearchCV"],
        "Akurasi": [m["acc_base"] * 100, m["acc_pca"] * 100, m["acc_best"] * 100]}).round(2)
    fig = px.bar(hasil, x="Model", y="Akurasi", text="Akurasi", color="Model",
                 color_discrete_sequence=["#94A3B8", TEMA["aksen"], PRIMER])
    fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig.update_layout(showlegend=False, yaxis_range=[0, 105])
    tampil(fig, 340)

    seksi("🛠️ Teknik Optimasi")
    c1, c2 = st.columns([2, 1])
    c1.write("Hyperparameter dioptimasi dengan **GridSearchCV** (3-fold CV, metrik F1-macro) pada "
             "`n_estimators`, `max_depth`, dan `min_samples_split`.")
    c1.json(m["best_params"])
    c2.metric("Skor CV terbaik (F1-macro)", f"{m['cv_score']:.4f}")

    seksi("📊 Evaluasi Model Terbaik")
    t1, t2, t3 = st.tabs(["Classification Report", "Confusion Matrix", "Fitur Terpenting"])
    with t1:
        st.dataframe(m["laporan"], width="stretch")
    with t2:
        fig = px.imshow(m["cm"], text_auto=True, x=le.classes_, y=le.classes_,
                        color_continuous_scale=TEMA["skala"],
                        labels=dict(x="Prediksi", y="Aktual", color="Jumlah"))
        tampil(fig, 480)
    with t3:
        imp = m["imp"].head(10).sort_values().reset_index()
        imp.columns = ["Fitur", "Importance"]
        tampil(px.bar(imp, x="Importance", y="Fitur", orientation="h",
                      color="Importance", color_continuous_scale=TEMA["skala"]), 460)


def tampilkan_hasil(proba, classes, aktual=None):
    hasil = classes[proba.argmax()]
    c1, c2 = st.columns([1, 2])
    c1.metric("Hasil Prediksi", f"{IKON.get(hasil, '')} {hasil}", f"keyakinan {proba.max()*100:.1f}%",
              delta_color="off")
    if aktual is not None:
        c1.write(f"Label sebenarnya: **{aktual}** " + ("✅" if aktual == hasil else "❌"))
    dfp = pd.DataFrame({"Aktivitas": classes, "Probabilitas": proba * 100})
    fig = px.bar(dfp, x="Probabilitas", y="Aktivitas", orientation="h", color="Aktivitas",
                 color_discrete_map=WARNA, text="Probabilitas")
    fig.update_traces(texttemplate="%{text:.1f}%")
    fig.update_layout(showlegend=False, xaxis_range=[0, 100])
    with c2:
        tampil(fig, 300)


def prediksi_satu():
    X, y, X_tr, X_te, y_tr, y_te, scaler, le = siapkan_data()
    m = latih_model()
    header("Prediksi Satu Sampel", "Pilih sampel dari data uji, atau isi manual fitur terpenting")

    mode = st.radio("Mode input", ["Pilih sampel dari data uji", "Isi manual fitur terpenting"], horizontal=True)

    if mode.startswith("Pilih"):
        idx = st.number_input("Nomor sampel data uji", 0, len(X_te) - 1, 0)
        if st.button("🔮 Prediksi", type="primary", key="btn_uji"):
            row = X_te.iloc[[idx]]
            proba = m["best"].predict_proba(row)[0]
            tampilkan_hasil(proba, le.classes_, aktual=le.inverse_transform([y_te[idx]])[0])
    else:
        st.caption("Fitur lain otomatis diisi nilai tengah (median) dataset, jadi hasilnya berupa perkiraan.")
        top = list(m["imp"].head(8).index)
        with st.form("form_manual"):
            nilai = {}
            cols = st.columns(4)
            for i, f in enumerate(top):
                nilai[f] = cols[i % 4].number_input(
                    f, float(X[f].min()), float(X[f].max()), float(X[f].median()), step=0.01, format="%.3f")
            kirim = st.form_submit_button("🔮 Prediksi", type="primary")
        if kirim:
            d = X.median().to_dict()
            d.update(nilai)
            row = pd.DataFrame([d])[X.columns]
            proba = m["best"].predict_proba(row)[0]
            tampilkan_hasil(proba, le.classes_)


def prediksi_massal():
    X = siapkan_data()[0]
    m = latih_model()
    le = siapkan_data()[-1]
    header("Prediksi Massal (CSV)", "Upload banyak sampel sensor sekaligus")

    st.info(f"Kolom CSV harus sama seperti dataset (kolom `{TARGET}` dan `{ID_COL}` boleh ada atau tidak).")
    st.download_button("⬇️ Download template CSV", X.head(5).to_csv(index=False).encode(),
                       "template.csv", "text/csv")
    file = st.file_uploader("Upload CSV", type="csv")
    if file:
        data = pd.read_csv(file, encoding="utf-8-sig")
        aktual = data[TARGET] if TARGET in data.columns else None
        data = data.drop(columns=[c for c in [TARGET, ID_COL] if c in data.columns])
        kurang = set(X.columns) - set(data.columns)
        if kurang:
            st.error(f"{len(kurang)} kolom belum ada, contoh: {', '.join(sorted(kurang)[:5])}")
            return
        data = data[X.columns]
        out = data.copy()
        out["Prediksi"] = le.inverse_transform(m["best"].predict(data))
        st.success(f"{len(out)} data berhasil diprediksi.")
        if aktual is not None:
            st.metric("Akurasi terhadap label di file", f"{(out['Prediksi'].values == aktual.values).mean()*100:.2f}%")
        dist = out["Prediksi"].value_counts().reset_index()
        dist.columns = ["Prediksi", "Jumlah"]
        tampil(px.pie(dist, names="Prediksi", values="Jumlah", hole=.55,
                      color="Prediksi", color_discrete_map=WARNA), 340)
        st.dataframe(out[["Prediksi"] + list(X.columns[:5])], width="stretch", height=360)
        st.download_button("⬇️ Download hasil", out.to_csv(index=False).encode(),
                           "hasil_prediksi.csv", "text/csv")


def kesimpulan():
    m = latih_model()
    header("Kesimpulan & Saran", "Ringkasan temuan dan langkah selanjutnya")
    c = st.columns(2)
    c[0].markdown(kartu("✅", "Kesimpulan",
        f"Random Forest hasil optimasi GridSearchCV mencapai akurasi <b>{m['acc_best']*100:.2f}%</b> "
        f"pada data uji, dibanding baseline <b>{m['acc_base']*100:.2f}%</b>. PCA mengurangi 561 fitur "
        f"menjadi {m['n_pca']} komponen dengan akurasi <b>{m['acc_pca']*100:.2f}%</b>. Fitur paling "
        f"berpengaruh: {', '.join(m['imp'].head(3).index)}."), unsafe_allow_html=True)
    c[1].markdown(kartu("💡", "Saran",
        "Bagi data berdasarkan peserta (subject-wise split) untuk evaluasi yang lebih realistis, "
        "coba model lain seperti SVM atau Gradient Boosting, gunakan data train.csv yang lebih besar, "
        "dan pertimbangkan model deep learning (CNN/LSTM) pada sinyal mentah."), unsafe_allow_html=True)
    st.caption("Catatan: data uji dan latih dibagi acak tanpa memperhatikan peserta, sehingga akurasi "
               "cenderung lebih optimistis dibanding penerapan pada peserta baru.")


# ---------------------------------------------------------------- NAVIGASI
# Menu dibuat dengan st.sidebar.radio (bukan st.navigation) agar tidak bergantung pada versi Streamlit.
HALAMAN = {
    "🏠 Beranda": beranda,
    "🗂️ Tentang Dataset": tentang_dataset,
    "📊 Eksplorasi Data (EDA)": eda,
    "⚙️ Preprocessing": preprocessing,
    "🔵 Reduksi Dimensi (PCA)": pca_page,
    "🤖 Modelling & Evaluasi": modelling,
    "🔮 Prediksi Satu Sampel": prediksi_satu,
    "📁 Prediksi Massal (CSV)": prediksi_massal,
    "✅ Kesimpulan & Saran": kesimpulan,
}

st.sidebar.markdown("### 🏃 HAR Dashboard")
pilihan = st.sidebar.radio("Menu", list(HALAMAN), label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption("Tugas Machine Learning - Kelompok [10]\n\nTeknik Informatika, [Universitas Pamulang]")

HALAMAN[pilihan]()
