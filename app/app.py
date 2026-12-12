"""Aplikasi Streamlit: segmentasi nasabah kartu kredit (K-Means, k = 4).

Jalankan dari folder FP DATMIN: streamlit run app/app.py
"""
from textwrap import wrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from model import COLORS, FEATURES, ROOT, jarak_ke_pusat, skor_pca

st.set_page_config(page_title="Segmentasi Nasabah Kartu Kredit", page_icon=":material/credit_card:", layout="wide")

# Nama dan strategi masih usulan. Samakan dengan paper: cukup ubah di sini.
SEGMEN = {
    1: {"nama": "Pengguna tarik tunai",
        "ciri": "Hampir tidak berbelanja, sering menarik tunai, dan memakai sebagian besar limitnya.",
        "strategi": "Pantau risiko kreditnya dan tawarkan konversi tarik tunai ke cicilan berbunga lebih rendah."},
    2: {"nama": "Pembelanja aktif",
        "ciri": "Belanja sekali bayar dan cicilan sama-sama tinggi, dengan limit dan pembayaran terbesar.",
        "strategi": "Beri program loyalitas atau kartu premium, dan cashback untuk belanja."},
    3: {"nama": "Pembelanja cicilan",
        "ciri": "Sering belanja dengan cicilan, saldonya kecil, dan hampir tidak pernah menarik tunai.",
        "strategi": "Tawarkan promo cicilan 0% di merchant mitra."},
    4: {"nama": "Kurang aktif",
        "ciri": "Saldo dan pemakaian limitnya hampir nol, dan jarang bertransaksi.",
        "strategi": "Jalankan kampanye aktivasi, misalnya cashback untuk transaksi pertama."},
}
LABEL = {
    "BALANCE": "Saldo tagihan", "BALANCE_FREQUENCY": "Frekuensi saldo diperbarui",
    "PURCHASES": "Total belanja", "ONEOFF_PURCHASES": "Belanja sekali bayar",
    "INSTALLMENTS_PURCHASES": "Belanja cicilan", "CASH_ADVANCE": "Tarik tunai",
    "PURCHASES_FREQUENCY": "Frekuensi belanja", "ONEOFF_PURCHASES_FREQUENCY": "Frekuensi belanja sekali bayar",
    "PURCHASES_INSTALLMENTS_FREQUENCY": "Frekuensi belanja cicilan",
    "CASH_ADVANCE_FREQUENCY": "Frekuensi tarik tunai", "CASH_ADVANCE_TRX": "Jumlah transaksi tarik tunai",
    "PURCHASES_TRX": "Jumlah transaksi belanja", "CREDIT_LIMIT": "Limit kredit", "PAYMENTS": "Total pembayaran",
    "MINIMUM_PAYMENTS": "Pembayaran minimum", "PRC_FULL_PAYMENT": "Proporsi bayar penuh",
    "TENURE": "Lama berlangganan (bulan)", "UTILISASI_LIMIT": "Pemakaian limit",
    "RASIO_BAYAR_MINIMUM": "Pembayaran / pembayaran minimum", "RATA2_NILAI_BELANJA": "Nilai belanja per transaksi",
}
VARIABEL = list(LABEL)[:17]
WARNA_METODE = {"K-Means": "#257de0", "K-Medoids": "#f47230", "Ward": "#00b894"}
METRIK = {"silhouette": "Silhouette (makin tinggi makin baik)",
          "davies_bouldin": "Davies-Bouldin (makin rendah makin baik)",
          "calinski_harabasz": "Calinski-Harabasz (makin tinggi makin baik)"}
TINTA, ABU = "#191919", "#666666"


# ---------- data & pembantu ----------
@st.cache_data(show_spinner="Memuat data...")
def muat_data():
    df = pd.read_excel(ROOT / "data" / "cc_clustered.xlsx")
    df[["PC1", "PC2"]] = skor_pca(df)[:, :2]
    df["UTILISASI_LIMIT"] = df.BALANCE / df.CREDIT_LIMIT
    df["RASIO_BAYAR_MINIMUM"] = df.PAYMENTS / df.MINIMUM_PAYMENTS
    df["RATA2_NILAI_BELANJA"] = (df.PURCHASES / df.PURCHASES_TRX.replace(0, np.nan)).fillna(0)
    return df


@st.cache_data(show_spinner="Memuat data...")
def muat_profil(fungsi):
    """Median atau rata-rata tiap segmen dalam satuan asli (baris = variabel, kolom = segmen)."""
    df = muat_data()
    t = df.groupby("cluster_kmeans")[list(LABEL)].agg(fungsi).T
    return t.assign(**{"Semua nasabah": df[list(LABEL)].agg(fungsi)})


@st.cache_data(show_spinner="Memuat data...")
def muat_hasil():
    return pd.read_excel(ROOT / "results" / "results_summary.xlsx", sheet_name=None)


@st.cache_data(show_spinner="Memuat data...")
def korelasi():
    return muat_data()[VARIABEL].corr(method="spearman")


@st.cache_data(show_spinner="Memuat data...")
def contoh_profil():
    """Profil median tiap segmen, sama dengan angka di halaman Profil Segmen."""
    return muat_data().groupby("cluster_kmeans")[FEATURES].median().to_dict(orient="index")


def angka(x, desimal=0):
    """Format Indonesia: 1.234,56."""
    return f"{x:,.{desimal}f}".translate(str.maketrans(",.", ".,"))


def nama(c):
    return f"C{c} · {SEGMEN[c]['nama']}"


def tampil(fig, tinggi=380, legenda=True, tepi=10):
    fig.update_layout(height=tinggi, margin=dict(l=tepi, r=tepi, t=30, b=10), separators=",.",
                      font=dict(color=TINTA, size=13), plot_bgcolor="white", paper_bgcolor="white",
                      showlegend=legenda, legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    fig.update_xaxes(gridcolor="#ececec", zerolinecolor="#d0d0d0", title_font_color=ABU, tickfont_color=ABU)
    fig.update_yaxes(gridcolor="#ececec", zerolinecolor="#d0d0d0", title_font_color=ABU, tickfont_color=ABU)
    st.plotly_chart(fig, config={"displayModeBar": False})


def peta_segmen(df, kolom, opacity=0.5):
    """Sebaran nasabah di bidang PC1-PC2, satu warna per segmen."""
    fig = go.Figure()
    for c in SEGMEN:
        d = df[df[kolom] == c]
        fig.add_scattergl(x=d.PC1, y=d.PC2, mode="markers", name=nama(c), hoverinfo="name",
                          marker=dict(color=COLORS[c], size=4, opacity=opacity))
    fig.update_xaxes(title="PC1: tarik tunai (−) ke belanja (+)")
    fig.update_yaxes(title="PC2: besar saldo, pembayaran, dan limit")
    fig.update_layout(legend_itemsizing="constant")
    return fig


# ---------- halaman ----------
def ringkasan():
    ukuran = muat_hasil()["5_ukuran_cluster"].set_index("cluster")
    st.title("Segmentasi Nasabah Kartu Kredit")
    st.write("Bank perlu tahu kelompok nasabah apa saja yang dimilikinya supaya promosi dan pengelolaan risiko "
             "tepat sasaran. Aplikasi ini mengelompokkan nasabah berdasarkan perilaku transaksi selama 6 bulan, "
             "lalu memperkirakan segmen untuk nasabah baru.")
    kol = st.columns(4)
    kol[0].metric("Nasabah dianalisis", angka(len(muat_data())))
    kol[1].metric("Variabel perilaku", "17")
    kol[2].metric("Segmen ditemukan", "4")
    kol[3].metric("Silhouette K-Means", "0,272", help="Rentang −1 sampai 1. Nilai ini tergolong struktur lemah: "
                  "batas antar segmen tidak tegas karena perilaku nasabah memang bergradasi.")

    st.subheader("Empat segmen nasabah")
    kiri, kanan = st.columns([3, 2], gap="large")
    with kiri:
        fig = go.Figure(go.Bar(
            x=ukuran.jumlah_nasabah, y=[nama(c) for c in ukuran.index], orientation="h", width=0.6,
            marker_color=[COLORS[c] for c in ukuran.index], textposition="outside", cliponaxis=False,
            text=[f"{angka(n)} ({angka(p, 1)}%)" for n, p in zip(ukuran.jumlah_nasabah, ukuran.persen)],
            hovertemplate="%{y}: %{x} nasabah<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="Jumlah nasabah", range=[0, ukuran.jumlah_nasabah.max() * 1.3])
        tampil(fig, 300, legenda=False)
    with kanan:
        for c, s in SEGMEN.items():
            st.markdown(f"**{nama(c)}**  \n{s['ciri']}")

    st.subheader("Tujuan dan alur analisis")
    kiri, kanan = st.columns(2, gap="large")
    kiri.markdown("1. Membentuk segmen nasabah yang optimal\n2. Membandingkan kinerja beberapa algoritma clustering\n"
                  "3. Mendeskripsikan karakter tiap segmen dan strateginya\n4. Menyediakan aplikasi interaktif")
    kanan.markdown("**Data** (8.950 nasabah) → **pembersihan** (imputasi KNN, log1p) → **seleksi fitur** (17 ke 14) → "
                   "**PCA** (6 komponen, 84% varians) → **3 metode clustering** → **evaluasi** → **profil segmen**")
    st.caption("Sumber data: [Credit Card Dataset for Clustering, Kaggle]"
               "(https://www.kaggle.com/datasets/arjunbhasin2013/ccdata). "
               "Dataset tidak menyebutkan mata uangnya, jadi semua nilai uang ditampilkan tanpa satuan.")


def eksplorasi():
    df = muat_data()
    st.title("Eksplorasi Data")
    distribusi, hubungan, kor = st.tabs(["Distribusi", "Hubungan dua variabel", "Korelasi"])

    with distribusi:
        a, b = st.columns([3, 2], vertical_alignment="bottom")
        v = a.selectbox("Variabel", VARIABEL, format_func=LABEL.get)
        log = b.toggle("Skala log1p", help="Merapatkan nilai ekstrem supaya bentuk sebaran lebih terlihat.")
        x = np.log1p(df[v]) if log else df[v]
        judul = f"log1p({LABEL[v]})" if log else LABEL[v]
        m = st.columns(4)
        m[0].metric("Median", angka(df[v].median(), 2))
        m[1].metric("Rata-rata", angka(df[v].mean(), 2))
        m[2].metric("Skewness" + (" setelah log1p" if log else ""), angka(x.skew(), 2))
        m[3].metric("Bernilai nol", angka((df[v] == 0).mean() * 100, 1) + "%")
        kiri, kanan = st.columns(2, gap="large")
        with kiri:
            st.markdown("**Semua nasabah**")
            fig = go.Figure(go.Histogram(x=x, nbinsx=50, marker=dict(color=COLORS[1], line=dict(color="white", width=1)),
                                         hovertemplate="%{x}: %{y} nasabah<extra></extra>"))
            fig.update_xaxes(title=judul)
            fig.update_yaxes(title="Jumlah nasabah")
            tampil(fig, legenda=False)
        with kanan:
            st.markdown("**Per segmen**")
            fig = go.Figure([go.Box(x=x[df.cluster_kmeans == c], name=nama(c), marker=dict(color=COLORS[c], size=3),
                                    line_width=2) for c in SEGMEN])
            fig.update_yaxes(autorange="reversed")
            fig.update_xaxes(title=judul)
            tampil(fig, legenda=False)

    with hubungan:
        a, b, c_ = st.columns([2, 2, 1], vertical_alignment="bottom")
        vx = a.selectbox("Sumbu X", VARIABEL, index=VARIABEL.index("PURCHASES"), format_func=LABEL.get)
        vy = b.selectbox("Sumbu Y", VARIABEL, index=VARIABEL.index("CASH_ADVANCE"), format_func=LABEL.get)
        log2 = c_.toggle("Skala log1p", value=True, key="log_hubungan")
        ubah = np.log1p if log2 else (lambda s: s)
        fig = go.Figure()
        for c in SEGMEN:
            d = df[df.cluster_kmeans == c]
            fig.add_scattergl(x=ubah(d[vx]), y=ubah(d[vy]), mode="markers", name=nama(c),
                              marker=dict(color=COLORS[c], size=5, opacity=0.45),
                              customdata=np.column_stack([d[vx], d[vy]]),
                              hovertemplate=LABEL[vx] + ": %{customdata[0]:,.2f}<br>" + LABEL[vy]
                              + ": %{customdata[1]:,.2f}")
        fig.update_xaxes(title=f"log1p({LABEL[vx]})" if log2 else LABEL[vx])
        fig.update_yaxes(title=f"log1p({LABEL[vy]})" if log2 else LABEL[vy])
        fig.update_layout(legend_itemsizing="constant")
        tampil(fig, 500)
        st.caption(f"Korelasi Spearman: {angka(korelasi().loc[vx, vy], 2)}")

    with kor:
        st.write("Korelasi Spearman dipakai karena sebaran data sangat menceng. Pasangan yang hampir sama isinya, "
                 "misalnya frekuensi dan jumlah transaksi tarik tunai, menjadi alasan seleksi fitur dan PCA.")
        k = korelasi().rename(index=LABEL, columns=LABEL)
        fig = go.Figure(go.Heatmap(z=k, x=k.columns, y=k.index, zmin=-1, zmax=1, xgap=1, ygap=1,
                                   colorscale=[[0, "#257de0"], [0.5, "#efefef"], [1, "#ec4647"]],
                                   hovertemplate="%{y}<br>%{x}<br>ρ = %{z:.2f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(tickangle=-45)
        tampil(fig, 650, legenda=False)


def perbandingan():
    df, hasil = muat_data(), muat_hasil()
    semua = hasil["5_metrik_semua"]
    st.title("Perbandingan Metode")
    st.write("Tiga metode dijalankan untuk 2 sampai 10 segmen pada data yang sama. K-Means dengan 4 segmen dipilih "
             "karena silhouette-nya tertinggi, dan pada 4 segmen ia unggul di ketiga metrik.")

    kiri, kanan = st.columns(2, gap="large")
    with kiri:
        m = st.selectbox("Metrik", METRIK, format_func=METRIK.get)
        fig = go.Figure()
        for metode, warna in WARNA_METODE.items():
            d = semua[semua.metode == metode]
            fig.add_scatter(x=d.k, y=d[m], name=metode, mode="lines+markers", line=dict(color=warna, width=2),
                            marker_size=8)
        fig.add_vline(x=4, line=dict(color=ABU, dash="dot", width=1))
        fig.update_xaxes(title="Jumlah segmen (k)", dtick=1)
        fig.update_layout(hovermode="x unified")
        tampil(fig)
    with kanan:
        k = st.slider("Jumlah segmen (k)", 2, 10, 4)
        d = semua[semua.k == k].set_index("metode")
        st.table(pd.DataFrame({
            "Silhouette": d.silhouette.map(lambda x: angka(x, 3)),
            "Davies-Bouldin": d.davies_bouldin.map(lambda x: angka(x, 3)),
            "Calinski-Harabasz": d.calinski_harabasz.map(angka),
            "Segmen terkecil": d.cluster_terkecil_persen.map(lambda x: angka(x, 1) + "%"),
        }).T.rename_axis(None, axis=1))
        a = hasil["5_ari_antar_metode"].set_index("k").loc[k]
        st.caption(f"Kemiripan hasil (ARI) pada k = {k}: K-Means dan K-Medoids {angka(a.iloc[0], 3)}, "
                   f"K-Means dan Ward {angka(a.iloc[1], 3)}. Nilai 1 berarti pengelompokannya sama persis.")

    st.subheader("Sebaran segmen pada k = 4")
    metode = st.segmented_control("Metode", list(WARNA_METODE), default="K-Means") or "K-Means"
    tampil(peta_segmen(df, f"cluster_{metode.replace('-', '').lower()}"), 480)
    st.caption("Setiap titik adalah satu nasabah. Nomor segmen sudah dicocokkan antar metode, jadi warna yang sama "
               "berarti kelompok yang paling mirip. Nama segmen mengikuti hasil K-Means.")

    with st.expander("Kenapa DBSCAN tidak dipakai?"):
        st.write("DBSCAN mencari daerah padat yang terpisah, dan data ini tidak memilikinya. Pada eps kecil sebagian "
                 "besar nasabah dianggap noise. Pada eps besar hampir semuanya masuk ke satu cluster.")
        t = hasil["4_dbscan"].iloc[:, :4].copy()
        t.columns = ["eps", "Jumlah cluster", "Noise (%)", "Cluster terbesar (%)"]
        st.dataframe(t.style.format(precision=2, decimal=",", thousands="."), hide_index=True)


def profil():
    hasil = muat_hasil()
    median = muat_profil("median")
    ukuran = hasil["5_ukuran_cluster"].set_index("cluster")
    radar = hasil["5_radar_persentil"].set_index("variabel")
    st.title("Profil Segmen")
    c = st.segmented_control("Segmen", list(SEGMEN), default=1, format_func=nama) or 1
    s = SEGMEN[c]

    kiri, kanan = st.columns(2, gap="large")
    with kiri:
        st.subheader(nama(c))
        st.write(s["ciri"])
        st.markdown(f"**Usulan strategi.** {s['strategi']}")
        kol = st.columns(2)
        kol[0].metric("Jumlah nasabah", angka(ukuran.jumlah_nasabah[c]),
                      f"{angka(ukuran.persen[c], 1)}% dari total", delta_color="off", delta_arrow="off")
        for i, v in enumerate(["BALANCE", "PURCHASES", "CASH_ADVANCE", "CREDIT_LIMIT", "UTILISASI_LIMIT"], start=1):
            des = 2 if v == "UTILISASI_LIMIT" else 0
            kol[i % 2].metric(f"Median {LABEL[v].lower()}", angka(median.loc[v, c], des),
                              f"semua nasabah: {angka(median.loc[v, 'Semua nasabah'], des)}",
                              delta_color="off", delta_arrow="off")
    with kanan:
        label = ["<br>".join(wrap(LABEL[v], 12)) for v in radar.index]
        fig = go.Figure()
        fig.add_scatterpolar(r=[0.5] * (len(label) + 1), theta=label + label[:1], name="Rata-rata semua nasabah", mode="lines",
                             line=dict(color=ABU, dash="dash", width=1), hoverinfo="skip")
        nilai = radar[c].tolist()
        fig.add_scatterpolar(r=nilai + nilai[:1], theta=label + label[:1], name=nama(c), fill="toself", mode="lines",
                             line=dict(color=COLORS[c], width=2), hovertemplate="%{theta}: %{r:.2f}<extra></extra>")
        fig.update_polars(radialaxis=dict(range=[0, 1], tickvals=[0.25, 0.5, 0.75], gridcolor="#e0e0e0"),
                          angularaxis=dict(gridcolor="#e0e0e0"), bgcolor="white")
        tampil(fig, 460, tepi=70)
        st.caption("Rata-rata peringkat persentil (0 sampai 1). Di luar garis putus-putus berarti lebih tinggi "
                   "daripada rata-rata semua nasabah.")

    st.subheader("Perbandingan semua segmen")
    ukuran_pusat = st.segmented_control("Nilai", ["Median", "Rata-rata"], default="Median") or "Median"
    t = muat_profil("median" if ukuran_pusat == "Median" else "mean")
    t = t.rename(index=LABEL, columns={i: nama(i) for i in SEGMEN}).rename_axis("Variabel")
    st.dataframe(t.style.format(lambda x: angka(x, 0 if x >= 100 else 2)), height="content")
    st.caption("Dihitung dari data asli, bukan data yang sudah distandarkan. Median lebih mewakili karena sebaran "
               "data sangat menceng.")


UANG = ["BALANCE", "CREDIT_LIMIT", "ONEOFF_PURCHASES", "INSTALLMENTS_PURCHASES", "CASH_ADVANCE", "PAYMENTS",
        "MINIMUM_PAYMENTS"]
KELOMPOK = {
    "Saldo dan limit": ["BALANCE", "CREDIT_LIMIT", "BALANCE_FREQUENCY", "TENURE"],
    "Belanja": ["ONEOFF_PURCHASES", "ONEOFF_PURCHASES_FREQUENCY", "INSTALLMENTS_PURCHASES",
                "PURCHASES_INSTALLMENTS_FREQUENCY", "PURCHASES_FREQUENCY"],
    "Tarik tunai": ["CASH_ADVANCE", "CASH_ADVANCE_FREQUENCY"],
    "Pembayaran": ["PAYMENTS", "MINIMUM_PAYMENTS", "PRC_FULL_PAYMENT"],
}


def isi_contoh():
    for v, x in contoh_profil()[st.session_state.contoh].items():
        st.session_state[f"in_{v}"] = int(x) if v == "TENURE" else round(x, 2)


def periksa(x, df):
    """Peringatan untuk input yang tidak konsisten atau di luar rentang data."""
    pesan = []
    for uang, frek in [("ONEOFF_PURCHASES", "ONEOFF_PURCHASES_FREQUENCY"),
                       ("INSTALLMENTS_PURCHASES", "PURCHASES_INSTALLMENTS_FREQUENCY"),
                       ("CASH_ADVANCE", "CASH_ADVANCE_FREQUENCY")]:
        if (x[uang] > 0) != (x[frek] > 0):
            pesan.append(f"{LABEL[uang]} dan {LABEL[frek].lower()} tidak sejalan: salah satunya nol.")
    luar = [LABEL[v].lower() for v in UANG if x[v] > df[v].max()]
    if luar:
        pesan.append(f"Nilai di atas rentang data yang dipelajari model: {', '.join(luar)}.")
    return pesan


BANTUAN = "0 = tidak pernah atau tidak sama sekali, 1 = selalu atau seluruhnya."


def form_kosong():
    """Semua isian mulai kosong. Mengembalikan input hanya saat tombol ditekan dan form lengkap."""
    x = {}
    with st.form("nasabah", border=False):
        for judul, isi in KELOMPOK.items():
            st.markdown(f"**{judul}**")
            kol = st.columns(4)
            for i, v in enumerate(isi):
                if v in UANG:
                    atur = dict(min_value=0.0, step=100.0, placeholder="Contoh: 1500")
                elif v == "TENURE":
                    atur = dict(min_value=6, max_value=12, step=1, placeholder="6 sampai 12")
                else:
                    atur = dict(min_value=0.0, max_value=1.0, step=0.01, placeholder="0 sampai 1", help=BANTUAN)
                x[v] = kol[i % 4].number_input(LABEL[v], value=None, key=f"kosong_{v}", **atur)
        tekan = st.form_submit_button("Prediksi segmen", type="primary")
    if not tekan:
        return None
    kurang = [LABEL[v].lower() for v in x if x[v] is None]
    if kurang:
        st.error(f"Belum diisi: {', '.join(kurang)}. Isi 0 kalau memang tidak ada.")
        return None
    return x


def form_contoh():
    """Terisi profil median segmen dan bisa diubah. Hasil langsung mengikuti."""
    if "in_BALANCE" not in st.session_state:  # kunjungan pertama, atau kembali dari halaman/mode lain
        st.session_state.contoh = st.session_state.get("contoh", 1)
        isi_contoh()
    x = {}
    st.selectbox("Mulai dari contoh", list(SEGMEN), key="contoh", on_change=isi_contoh,
                 format_func=lambda c: f"Profil median {nama(c)}")
    for judul, isi in KELOMPOK.items():
        st.markdown(f"**{judul}**")
        kol = st.columns(2)
        for i, v in enumerate(isi):
            if v in UANG:
                x[v] = kol[i % 2].number_input(LABEL[v], min_value=0.0, step=100.0, key=f"in_{v}")
            elif v == "TENURE":
                x[v] = kol[i % 2].slider(LABEL[v], 6, 12, key=f"in_{v}")
            else:
                x[v] = kol[i % 2].slider(LABEL[v], 0.0, 1.0, step=0.01, key=f"in_{v}", help=BANTUAN)
    return x


def prediksi_baru():
    st.title("Prediksi Segmen Nasabah Baru")
    mode = st.segmented_control("Cara mengisi", ["Isi sendiri", "Coba contoh"], default="Isi sendiri") or "Isi sendiri"
    st.write("Isi data nasabah, lalu tekan Prediksi segmen." if mode == "Isi sendiri" else
             "Pilih profil contoh, lalu ubah nilainya. Hasilnya langsung diperbarui.")
    if mode == "Isi sendiri":  # form selebar halaman, hasil tepat di bawah tombol
        x = form_kosong()
        if x:
            tampilkan_hasil(x, *st.columns(2, gap="large"))
    else:
        kiri, kanan = st.columns(2, gap="large")
        with kiri:
            x = form_contoh()
        tampilkan_hasil(x, kanan, kanan)


def tampilkan_hasil(x, kol_segmen, kol_peta):
    df = muat_data()
    baru = pd.DataFrame([x])
    jarak = jarak_ke_pusat(baru)[0]
    urut = jarak.argsort()
    c, kedua = int(urut[0]) + 1, int(urut[1]) + 1
    with kol_segmen:
        with st.container(border=True):
            st.caption("Nasabah ini masuk segmen")
            st.markdown(f"<h3 style='margin:0 0 .75rem;padding:0 0 .5rem;border-bottom:4px solid {COLORS[c]}'>{nama(c)}</h3>",
                        unsafe_allow_html=True)
            st.write(SEGMEN[c]["ciri"])
            st.markdown(f"**Usulan strategi.** {SEGMEN[c]['strategi']}")
        if jarak[c - 1] / jarak[kedua - 1] > 0.9:  # sekitar 11% nasabah di data berada di kondisi ini
            st.info(f"Nasabah ini berada di perbatasan. Jaraknya ke {nama(kedua)} hampir sama.")
        for p in periksa(x, df):
            st.warning(p)

        st.markdown("**Jarak ke pusat tiap segmen** (makin pendek makin mirip)")
        fig = go.Figure(go.Bar(x=jarak, y=[nama(i) for i in SEGMEN], orientation="h", width=0.55,
                               marker_color=[COLORS[i] for i in SEGMEN], text=[angka(j, 2) for j in jarak],
                               textposition="outside", cliponaxis=False, hoverinfo="skip"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(range=[0, jarak.max() * 1.15], title="Jarak Euclidean di ruang PCA")
        tampil(fig, 240, legenda=False)

    with kol_peta:
        st.markdown("**Posisi di antara nasabah lain**")
        fig = peta_segmen(df, "cluster_kmeans", opacity=0.25)
        pc = skor_pca(baru)[0]
        fig.add_scattergl(x=[pc[0]], y=[pc[1]], mode="markers", name="Nasabah baru", hoverinfo="name",
                        marker=dict(symbol="star", size=20, color=TINTA, line=dict(color="white", width=2)))
        tampil(fig, 420)


st.navigation([
    st.Page(ringkasan, title="Ringkasan", icon=":material/home:", default=True),
    st.Page(eksplorasi, title="Eksplorasi Data", icon=":material/bar_chart:"),
    st.Page(perbandingan, title="Perbandingan Metode", icon=":material/compare_arrows:"),
    st.Page(profil, title="Profil Segmen", icon=":material/groups:"),
    st.Page(prediksi_baru, title="Prediksi Nasabah Baru", icon=":material/person_search:", url_path="prediksi"),
]).run()
