"""
Prototipe WebGIS Penelitian Skripsi — Streamlit + Folium
Judul: Penentuan Lokasi Rumah Pompa Air Pengendali Banjir Menggunakan
       Klasterisasi DBSCAN dan K-Means (Studi Kasus: Kota Surabaya)

Jalankan aplikasi dari root proyek:
    .venv\\Scripts\\python.exe -m streamlit run app.py

Prinsip Desain & Metodologi (Research-Aware UX):
1. Aplikasi ini berfungsi sebagai alat visualisasi dan eksplorasi spasial hasil
   klasterisasi titik inventarisasi saluran drainase, BUKAN sistem pengambil
   keputusan konstruksi final maupun simulasi hidraulis.
2. Centroid K-Means merepresentasikan Titik Tengah Kelompok data saluran sebagai
   referensi spasial sebaran, BUKAN rekomendasi pembangunan rumah pompa.
3. Jarak yang ditampilkan adalah jarak lurus geometris (Euclidean straight-line)
   pada koordinat proyeksi UTM Zona 49S (EPSG:32749) terhadap 71 rumah pompa aktif,
   BUKAN jarak penelusuran saluran fisik maupun radius cakupan layanan pompa.
4. Sebanyak 12 lokasi rumah pompa Pengembangan Baru ditampilkan sebagai layer
   informasi terpisah (tidak dicampur ke analisis jarak acuan utama).
5. Data dimuat langsung dari data/processed/ dan outputs/ secara ter-cache
   (@st.cache_data) agar responsif dan andal saat demo sidang pengujian.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import folium
import geopandas as gpd
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
GEOJSON_DIR = PROJECT_ROOT / "outputs" / "geojson"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

# Palet warna subcluster K-Means (konsisten dengan Notebook 04 & 05)
SUBCLUSTER_PALETTE = [
    "#1F77B4", "#FF7F0E", "#2CA02C", "#9467BD", "#17BECF",
    "#E377C2", "#8C564B", "#BCBD22", "#393B79", "#AD494A",
]

# Warna peranan titik dalam DBSCAN
DBSCAN_ROLE_COLORS = {
    "Core": "#1F77B4",    # Titik dalam area padat
    "Border": "#FF9800",  # Titik di tepi kelompok
    "Noise": "#D62728",   # Titik di luar kelompok
}

SURABAYA_CENTER = [-7.2756, 112.7120]


@st.cache_data(show_spinner="Memuat data spasial dan tabel hasil penelitian...")
def load_all_artifacts() -> Dict[str, object]:
    """Memuat seluruh hasil pra-hitung dari data/processed/ dan outputs/ secara ter-cache."""
    gdf_rayon = gpd.read_file(GEOJSON_DIR / "7_rayon_pematusan_ringkasan.geojson").sort_values("id_rayon").reset_index(drop=True)
    gdf_centroid = gpd.read_file(GEOJSON_DIR / "31_centroid_kandidat_jarak.geojson").sort_values("peringkat_jarak_terjauh").reset_index(drop=True)
    gdf_links = gpd.read_file(GEOJSON_DIR / "31_garis_jarak_pompa_aktif.geojson")
    gdf_pompa_aktif = gpd.read_file(GEOJSON_DIR / "71_rumah_pompa_aktif.geojson")
    gdf_pompa_kembang = gpd.read_file(GEOJSON_DIR / "12_rumah_pompa_pengembangan.geojson")
    gdf_noise = gpd.read_file(GEOJSON_DIR / "164_titik_noise_dbscan.geojson")

    # Data 21.272 titik saluran bersih hasil DBSCAN + K-Means (CSV ringan untuk Canvas rendering)
    saluran_cols = [
        "no", "id_titik", "nama_saluran", "kode_hierarki", "id_rayon", "nama_rayon",
        "longitude", "latitude", "easting", "northing",
        "dbscan_role", "dbscan_cluster", "is_non_noise", "kmeans_cluster", "centroid_id",
    ]
    df_saluran = pd.read_csv(PROCESSED_DIR / "saluran_kmeans_utm49s.csv", usecols=saluran_cols)

    # Tabel ringkasan & evaluasi
    df_dbscan_sum = pd.read_csv(TABLES_DIR / "03_dbscan_ringkasan_per_rayon.csv")
    df_kmeans_sum = pd.read_csv(TABLES_DIR / "04_kmeans_ringkasan_per_rayon.csv")
    df_eval_rayon = pd.read_csv(TABLES_DIR / "05_evaluasi_kmeans_per_rayon.csv")
    df_eval_sub = pd.read_csv(TABLES_DIR / "05_evaluasi_silhouette_per_subcluster.csv")
    df_jarak_sum = pd.read_csv(TABLES_DIR / "06_ringkasan_jarak_per_rayon.csv")
    df_dev_ctx = pd.read_csv(TABLES_DIR / "06_konteks_sekunder_pompa_pengembangan.csv")

    return {
        "rayon": gdf_rayon,
        "centroid": gdf_centroid,
        "links": gdf_links,
        "pompa_aktif": gdf_pompa_aktif,
        "pompa_kembang": gdf_pompa_kembang,
        "noise": gdf_noise,
        "saluran": df_saluran,
        "dbscan_sum": df_dbscan_sum,
        "kmeans_sum": df_kmeans_sum,
        "eval_rayon": df_eval_rayon,
        "eval_sub": df_eval_sub,
        "jarak_sum": df_jarak_sum,
        "dev_ctx": df_dev_ctx,
    }


def _star_div_icon(label: str, fill_color: str = "#FFD700") -> folium.DivIcon:
    """Ikon SVG bintang kuning berbingkai gelap untuk titik tengah kelompok (centroid)."""
    svg = f"""
    <div style="position: relative; width: 32px; height: 32px; transform: translate(-16px, -16px);">
      <svg viewBox="0 0 32 32" width="30" height="30" style="filter: drop-shadow(0 1px 3px rgba(0,0,0,0.5));">
        <polygon points="16,2 20.1,11.2 30,12.2 22.5,18.8 24.7,28.8 16,23.6 7.3,28.8 9.5,18.8 2,12.2 11.9,11.2"
                 fill="{fill_color}" stroke="#1E293B" stroke-width="1.8"/>
      </svg>
      <div style="position:absolute; top:25px; left:50%; transform:translateX(-50%);
                  background:rgba(255,255,255,0.95); border:1px solid #334155; border-radius:3px;
                  padding:0 4px; font-size:9.5px; font-weight:700; color:#0F172A; white-space:nowrap;
                  box-shadow: 0 1px 2px rgba(0,0,0,0.15);">
        {label}
      </div>
    </div>
    """
    return folium.DivIcon(html=svg, icon_size=(0, 0), icon_anchor=(0, 0))


def _pump_div_icon(is_active: bool) -> folium.DivIcon:
    """Ikon SVG pembeda simbol: segitiga merah (71 Aktif) vs kotak ungu (12 Pengembangan)."""
    if is_active:
        svg = """
        <div style="transform: translate(-9px, -9px);">
          <svg viewBox="0 0 20 20" width="18" height="18" style="filter: drop-shadow(0 1px 2px rgba(0,0,0,0.4));">
            <polygon points="10,2 18,17 2,17" fill="#DC2626" stroke="#FFFFFF" stroke-width="1.6"/>
          </svg>
        </div>
        """
    else:
        svg = """
        <div style="transform: translate(-8px, -8px);">
          <svg viewBox="0 0 18 18" width="16" height="16" style="filter: drop-shadow(0 1px 2px rgba(0,0,0,0.4));">
            <rect x="2" y="2" width="14" height="14" rx="2" fill="#7C3AED" stroke="#FFFFFF" stroke-width="1.6"/>
          </svg>
        </div>
        """
    return folium.DivIcon(html=svg, icon_size=(0, 0), icon_anchor=(0, 0))


def _build_legend_html(
    color_mode: str,
    show_saluran: bool,
    n_cen: int,
    n_pmp_akt: int,
    n_pmp_dev: int,
    n_noise: int,
) -> str:
    """Legenda peta informatif dengan bahasa Indonesia yang jelas di pojok kiri bawah kanvas."""
    saluran_note = ""
    if show_saluran:
        if color_mode == "Berdasarkan Kepadatan Titik (DBSCAN)":
            saluran_note = (
                "<div style='margin-top:6px; padding-top:5px; border-top:1px solid #E2E8F0; font-size:11px;'>"
                "<b>Kepadatan Titik Saluran (DBSCAN):</b><br>"
                "<span style='color:#1F77B4; font-size:13px;'>&#9679;</span> Area Padat (Core)<br>"
                "<span style='color:#FF9800; font-size:13px;'>&#9679;</span> Tepi Kelompok (Border)<br>"
                "<span style='color:#D62728; font-size:13px;'>&#9679;</span> Luar Kelompok (Noise)"
                "</div>"
            )
        else:
            saluran_note = (
                "<div style='margin-top:6px; padding-top:5px; border-top:1px solid #E2E8F0; font-size:11px;'>"
                "<b>Subkelompok Saluran (K-Means):</b><br>"
                "Warna membedakan Subkelompok C1–CK per rayon"
                "</div>"
            )

    return f"""
    <div style="
        position: fixed;
        bottom: 22px; left: 20px; z-index: 9999;
        background: rgba(255, 255, 255, 0.95);
        border: 1px solid #CBD5E1; border-radius: 8px;
        padding: 10px 14px; font-size: 11.5px; line-height: 1.5;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.12); max-width: 285px;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        color: #0F172A;">
      <div style="font-weight:700; font-size:12px; margin-bottom:5px; color:#0F172A; border-bottom:1px solid #E2E8F0; padding-bottom:3px;">
        Legenda Peta WebGIS
      </div>
      <div><span style="color:#D97706; font-size:14px;">&#9733;</span> Titik Tengah Kelompok / Centroid ({n_cen})</div>
      <div><span style="color:#DC2626; font-size:13px;">&#9650;</span> Rumah Pompa Operasional Aktif ({n_pmp_akt})</div>
      <div><span style="color:#7C3AED; font-size:12px;">&#9632;</span> Lokasi Pengembangan Baru ({n_pmp_dev})</div>
      <div><span style="color:#DC2626;">&#9675;</span> Titik di Luar Kelompok / Noise ({n_noise})</div>
      <div><span style="color:#1F77B4; font-weight:700;">&#8213;</span> Jarak Lurus Geometris (Sama Rayon)</div>
      <div><span style="color:#D95F02; font-weight:700;">- - -</span> Jarak Lurus Geometris (Lintas Rayon)</div>
      {saluran_note}
    </div>
    """


def build_webgis_map(
    data: Dict[str, object],
    selected_rayon: str,
    basemap: str,
    show_rayon: bool,
    show_saluran: bool,
    saluran_color_mode: str,
    show_noise: bool,
    show_centroid: bool,
    show_links: bool,
    show_pompa_aktif: bool,
    show_pompa_kembang: bool,
) -> folium.Map:
    """Membangun objek peta interaktif Folium dengan prefer_canvas=True agar rendering ringan."""
    gdf_rayon: gpd.GeoDataFrame = data["rayon"]
    gdf_centroid: gpd.GeoDataFrame = data["centroid"]
    gdf_links: gpd.GeoDataFrame = data["links"]
    gdf_pompa_aktif: gpd.GeoDataFrame = data["pompa_aktif"]
    gdf_pompa_kembang: gpd.GeoDataFrame = data["pompa_kembang"]
    gdf_noise: gpd.GeoDataFrame = data["noise"]
    df_saluran: pd.DataFrame = data["saluran"]

    is_all = (selected_rayon == "Semua 7 Rayon")

    # Filter data spasial sesuai pilihan wilayah
    cen_view = gdf_centroid if is_all else gdf_centroid[gdf_centroid["nama_rayon"] == selected_rayon]
    lnk_view = gdf_links if is_all else gdf_links[gdf_links["nama_rayon"] == selected_rayon]
    noise_view = gdf_noise if is_all else gdf_noise[gdf_noise["nama_rayon"] == selected_rayon]
    sal_view = df_saluran if is_all else df_saluran[df_saluran["nama_rayon"] == selected_rayon]

    # Untuk rumah pompa aktif: pada mode 1 rayon, sertakan juga pompa lintas rayon yang menjadi acuan terdekat
    if is_all:
        pmp_akt_view = gdf_pompa_aktif
        pmp_dev_view = gdf_pompa_kembang
    else:
        linked_pump_ids = set()
        for raw_ids in cen_view["id_pompa_aktif_terdekat"].dropna():
            for pid in str(raw_ids).split(" / "):
                linked_pump_ids.add(pid.strip())
        pmp_akt_view = gdf_pompa_aktif[
            (gdf_pompa_aktif["rayon_pematusan"] == selected_rayon)
            | (gdf_pompa_aktif["id_pompa"].isin(linked_pump_ids))
        ]
        pmp_dev_view = gdf_pompa_kembang[gdf_pompa_kembang["rayon_pematusan"] == selected_rayon]

    # Inisialisasi peta Folium
    if basemap == "Esri Light Gray (Bersih)":
        m = folium.Map(
            location=SURABAYA_CENTER,
            zoom_start=12,
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
            attr="Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ",
            prefer_canvas=True,
            control_scale=True,
        )
    else:
        m = folium.Map(
            location=SURABAYA_CENTER,
            zoom_start=12,
            tiles="OpenStreetMap",
            prefer_canvas=True,
            control_scale=True,
        )

    # 1. Layer Batas Rayon Pematusan (Bila 1 rayon dipilih, hanya rayon tersebut yang ditampilkan)
    if show_rayon:
        rayon_display = gdf_rayon if is_all else gdf_rayon[gdf_rayon["nama_rayon"] == selected_rayon]
        fg_rayon = folium.FeatureGroup(name="Batas 7 Rayon Pematusan" if is_all else f"Batas {selected_rayon}")
        for _, row in rayon_display.iterrows():
            rname = row["nama_rayon"]
            fill_op = 0.16 if not is_all else 0.10
            line_w = 2.4 if not is_all else 1.4
            edge_col = "#0F172A" if not is_all else "#475569"

            tooltip_html = (
                f"<b>{row['id_rayon']} — {rname}</b><br>"
                f"Luas Wilayah: {row['luas_km2']:.2f} km² | Titik Saluran: {int(row['jumlah_titik']):,} titik<br>"
                f"Ambang Jarak DBSCAN ε: {row['eps_digunakan_m']:.2f} m | Di Luar Kelompok: {int(row['jumlah_noise'])} titik ({row['persen_noise']:.2f}%)<br>"
                f"K-Means: {int(row['k_terpilih'])} Subkelompok | SC: {row['silhouette_score']:.4f} | DBI: {row['davies_bouldin_index']:.4f}<br>"
                f"Pompa Aktif di Rayon: {int(row['jumlah_pompa_aktif_di_rayon'])} stasiun | Rerata Jarak Lurus: {row['jarak_rerata_m']:,.1f} m"
            )
            folium.GeoJson(
                data=row.geometry.__geo_interface__,
                style_function=lambda _, fc=row["warna_qgis"], fo=fill_op, ec=edge_col, lw=line_w: {
                    "fillColor": fc,
                    "fillOpacity": fo,
                    "color": ec,
                    "weight": lw,
                },
                tooltip=folium.Tooltip(tooltip_html, sticky=True),
            ).add_to(fg_rayon)
        fg_rayon.add_to(m)

    # 2. Layer Titik Saluran Drainase (Canvas CircleMarker ringan)
    if show_saluran and len(sal_view) > 0:
        fg_sal = folium.FeatureGroup(name=f"Titik Saluran ({len(sal_view):,} titik)")
        use_dbscan_mode = (saluran_color_mode == "Berdasarkan Kepadatan Titik (DBSCAN)")

        for row in sal_view.itertuples(index=False):
            if use_dbscan_mode:
                col = DBSCAN_ROLE_COLORS.get(row.dbscan_role, "#64748B")
                rad = 2.6 if row.dbscan_role == "Core" else 3.8
            else:
                if int(row.kmeans_cluster) == -1:
                    col = "#DC2626"
                    rad = 3.2
                else:
                    col = SUBCLUSTER_PALETTE[(int(row.kmeans_cluster) - 1) % len(SUBCLUSTER_PALETTE)]
                    rad = 2.6

            folium.CircleMarker(
                location=[float(row.latitude), float(row.longitude)],
                radius=rad,
                color=col,
                fill=True,
                fill_color=col,
                fill_opacity=0.68,
                weight=0.4,
            ).add_to(fg_sal)
        fg_sal.add_to(m)

    # 3. Layer Titik di Luar Kelompok / Noise DBSCAN
    if show_noise and len(noise_view) > 0:
        fg_noise = folium.FeatureGroup(name=f"Titik di Luar Kelompok / Noise ({len(noise_view)} titik)")
        for _, row in noise_view.iterrows():
            pop_n = (
                f"<div style='font-family:-apple-system,BlinkMacSystemFont,sans-serif; font-size:12px; line-height:1.45;'>"
                f"  <b style='color:#B91C1C;'>Titik di Luar Kelompok (Noise DBSCAN)</b><br>"
                f"  <b>ID Titik:</b> {row['id_titik']} ({row['kode_hierarki']})<br>"
                f"  <b>Nama Saluran:</b> {row['nama_saluran']}<br>"
                f"  <b>Rayon:</b> {row['nama_rayon']}<br>"
                f"  <b>Jarak ke Tetangga ke-4:</b> {row['k_distance_m']:.1f} m (Ambang batas ε rayon: {row['dbscan_eps_m']:.1f} m)<br>"
                f"  <i style='color:#64748B; font-size:11px;'>Titik ini berada di luar area padat saluran berdasarkan parameter kepadatan spasial DBSCAN.</i>"
                f"</div>"
            )
            folium.CircleMarker(
                location=[float(row["latitude"]), float(row["longitude"])],
                radius=4.5,
                color="#7F1D1D",
                fill=True,
                fill_color="#EF4444",
                fill_opacity=0.9,
                weight=1.0,
                popup=folium.Popup(pop_n, max_width=290),
                tooltip=f"Noise DBSCAN: {row['id_titik']} ({row['nama_saluran']}) | Lat: {row['latitude']:.5f}, Lng: {row['longitude']:.5f}",
            ).add_to(fg_noise)
        fg_noise.add_to(m)

    # 4. Layer Garis Jarak Lurus Geometris ke Rumah Pompa Aktif Terdekat
    if show_links and len(lnk_view) > 0:
        fg_links = folium.FeatureGroup(name="Garis Jarak Lurus ke Pompa Aktif Terdekat")
        for _, row in lnk_view.iterrows():
            coords_latlon = [(pt[1], pt[0]) for pt in row.geometry.coords]
            is_cross = (row["status_lintas_rayon"] == "Lintas Rayon")
            tip = (
                f"<b>{row['centroid_id']} → {row['nama_pompa_aktif_terdekat']}</b><br>"
                f"Jarak Lurus Geometris (Euclidean): <b>{row['jarak_m']:,.2f} m</b> ({row['status_lintas_rayon']})<br>"
                f"<span style='color:#64748B; font-size:11px;'>*Jarak garis lurus antar-titik, bukan jarak aliran drainase.</span>"
            )
            folium.PolyLine(
                locations=coords_latlon,
                color="#D95F02" if is_cross else "#1F77B4",
                weight=2.4,
                opacity=0.88,
                dash_array="7, 6" if is_cross else None,
                tooltip=folium.Tooltip(tip, sticky=True),
            ).add_to(fg_links)
        fg_links.add_to(m)

    # 5. Layer 71 Rumah Pompa Operasional Aktif (Acuan Utama)
    if show_pompa_aktif and len(pmp_akt_view) > 0:
        fg_akt = folium.FeatureGroup(name="Rumah Pompa Operasional Aktif (71)")
        for _, row in pmp_akt_view.iterrows():
            dup_note = (
                "<br><span style='color:#B91C1C;'><i>Catatan data sumber: koordinat identik dengan pasangan PMP-013/PMP-014.</i></span>"
                if bool(row.get("is_duplicate_coord", False))
                else ""
            )
            pop_p = (
                f"<div style='font-family:-apple-system,BlinkMacSystemFont,sans-serif; font-size:12px; line-height:1.45;'>"
                f"  <b>{row['nama_stasiun_pompa']}</b> ({row['id_pompa']})<br>"
                f"  <b>Status:</b> <span style='color:#DC2626; font-weight:700;'>Operasional Aktif (Acuan Utama)</span><br>"
                f"  <b>Rayon:</b> {row['rayon_pematusan']}<br>"
                f"  <b>Koordinat WGS84:</b> {row['latitude']:.6f}, {row['longitude']:.6f}<br>"
                f"  <b>Koordinat UTM 49S:</b> E {row['easting']:,.2f} m, N {row['northing']:,.2f} m"
                f"  {dup_note}"
                f"</div>"
            )
            folium.Marker(
                location=[float(row["latitude"]), float(row["longitude"])],
                icon=_pump_div_icon(is_active=True),
                tooltip=f"Pompa Aktif: {row['nama_stasiun_pompa']} ({row['id_pompa']}) | WGS84: {row['latitude']:.5f}, {row['longitude']:.5f}",
                popup=folium.Popup(pop_p, max_width=320),
            ).add_to(fg_akt)
        fg_akt.add_to(m)

    # 6. Layer 12 Rumah Pompa Pengembangan Baru (Layer Pendukung Terpisah)
    if show_pompa_kembang and len(pmp_dev_view) > 0:
        fg_dev = folium.FeatureGroup(name="Rumah Pompa Pengembangan Baru — Layer Terpisah (12)")
        for _, row in pmp_dev_view.iterrows():
            pop_d = (
                f"<div style='font-family:-apple-system,BlinkMacSystemFont,sans-serif; font-size:12px; line-height:1.45;'>"
                f"  <b>{row['nama_stasiun_pompa']}</b> ({row['id_pompa']})<br>"
                f"  <b>Status:</b> <span style='color:#7C3AED; font-weight:700;'>Pengembangan Baru (Layer Terpisah)</span><br>"
                f"  <b>Rayon:</b> {row['rayon_pematusan']}<br>"
                f"  <b>Koordinat WGS84:</b> {row['latitude']:.6f}, {row['longitude']:.6f}<br>"
                f"  <b>Koordinat UTM 49S:</b> E {row['easting']:,.2f} m, N {row['northing']:,.2f} m<br>"
                f"  <i style='color:#64748B; font-size:11px;'>Catatan: Tidak dicampur ke perhitungan jarak acuan utama ke 71 pompa aktif.</i>"
                f"</div>"
            )
            folium.Marker(
                location=[float(row["latitude"]), float(row["longitude"])],
                icon=_pump_div_icon(is_active=False),
                tooltip=f"Pengembangan Baru: {row['nama_stasiun_pompa']} ({row['id_pompa']}) | WGS84: {row['latitude']:.5f}, {row['longitude']:.5f}",
                popup=folium.Popup(pop_d, max_width=330),
            ).add_to(fg_dev)
        fg_dev.add_to(m)

    # 7. Layer Titik Tengah Kelompok / Centroid (Popup Komprehensif dengan Disclaimer)
    if show_centroid and len(cen_view) > 0:
        fg_cen = folium.FeatureGroup(name=f"Titik Tengah Kelompok / Centroid ({len(cen_view)})")
        for _, row in cen_view.iterrows():
            short_lbl = str(row["centroid_id"]).replace("RYN-0", "R")
            mikro_note = (
                f"<div style='margin-top:6px; padding:4px 6px; background:#FEF3C7; border-left:3px solid #D97706; font-size:11px; color:#92400E;'>"
                f"  <b>Catatan Temuan Kritis:</b> Subkelompok mikro ({int(row['jumlah_titik'])} titik saluran terpencil di ujung wilayah)."
                f"</div>"
                if int(row["jumlah_titik"]) <= 10
                else ""
            )
            popup_html = f"""
            <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; font-size: 12px; line-height: 1.45; color:#0F172A;">
              <div style="font-size:13.5px; font-weight:700; color:#1E3A8A; border-bottom:1px solid #CBD5E1; padding-bottom:4px; margin-bottom:4px;">
                Titik Tengah Kelompok: {row['centroid_id']}
              </div>
              <div style="font-size:11px; color:#64748B; margin-bottom:6px;">
                <i>Referensi spasial sebaran titik saluran drainase (K-Means)</i>
              </div>
              <table style="border-collapse:collapse; width:100%;">
                <tr><td style="padding:2px 6px 2px 0;"><b>Wilayah Rayon</b></td><td>: {row['nama_rayon']} (Subkelompok C{int(row['kmeans_cluster'])})</td></tr>
                <tr><td style="padding:2px 6px 2px 0;"><b>Titik Anggota</b></td><td>: <b>{int(row['jumlah_titik']):,} titik saluran</b> ({row['persen_non_noise_rayon']:.2f}% titik padat rayon)</td></tr>
                <tr><td style="padding:2px 6px 2px 0;"><b>Komposisi Saluran</b></td><td>: SP={int(row['n_sp'])}, SS={int(row['n_ss'])}, ST={int(row['n_st'])}, SL={int(row['n_sl'])}</td></tr>
                <tr><td style="padding:2px 6px 2px 0;"><b>Koordinat WGS84</b></td><td>: {row['latitude']:.6f}, {row['longitude']:.6f}</td></tr>
                <tr><td style="padding:2px 6px 2px 0;"><b>Koordinat UTM 49S</b></td><td>: E {row['easting']:,.2f} m, N {row['northing']:,.2f} m</td></tr>
                <tr><td style="padding:2px 6px 2px 0;"><b>Pompa Aktif Terdekat</b></td><td>: <b>{row['nama_pompa_aktif_terdekat']}</b> ({row['id_pompa_aktif_terdekat']} — {row['rayon_pompa_aktif_terdekat']})</td></tr>
                <tr><td style="padding:2px 6px 2px 0;"><b>Jarak Lurus Euclidean</b></td><td>: <b style="color:#DC2626;">{row['jarak_pompa_aktif_terdekat_m']:,.2f} m</b> ({row['jarak_pompa_aktif_terdekat_km']:.3f} km)</td></tr>
                <tr><td style="padding:2px 6px 2px 0;"><b>Relasi Wilayah</b></td><td>: {row['status_lintas_rayon']} (Peringkat #{int(row['peringkat_jarak_terjauh'])} dari 31)</td></tr>
              </table>
              <div style="margin-top:7px; padding-top:5px; border-top:1px dashed #CBD5E1; font-size:10.5px; color:#64748B; line-height:1.35;">
                *Titik tengah ini berfungsi sebagai referensi geometris sebaran saluran dan <b>bukan</b> rekomendasi final lokasi konstruksi rumah pompa.
              </div>
              {mikro_note}
            </div>
            """
            folium.Marker(
                location=[float(row["latitude"]), float(row["longitude"])],
                icon=_star_div_icon(label=short_lbl, fill_color="#FFD700"),
                tooltip=(
                    f"Centroid {row['centroid_id']} ({row['nama_rayon']}) | "
                    f"WGS84: {row['latitude']:.5f}, {row['longitude']:.5f} | "
                    f"Anggota: {int(row['jumlah_titik']):,} titik | "
                    f"Pompa Terdekat: {row['nama_pompa_aktif_terdekat']} ({row['jarak_pompa_aktif_terdekat_m']:,.0f} m)"
                ),
                popup=folium.Popup(popup_html, max_width=370),
            ).add_to(fg_cen)
        fg_cen.add_to(m)

    # Auto-zoom rapat ke poligon wilayah terpilih (Isolated Zoom)
    target_bounds_gdf = gdf_rayon if is_all else gdf_rayon[gdf_rayon["nama_rayon"] == selected_rayon]
    minx, miny, maxx, maxy = target_bounds_gdf.total_bounds
    pad = (16, 16) if is_all else (8, 8)
    m.fit_bounds([[miny, minx], [maxy, maxx]], padding=pad)

    # Tambahkan legenda HTML mengambang
    m.get_root().html.add_child(
        folium.Element(
            _build_legend_html(
                color_mode=saluran_color_mode,
                show_saluran=show_saluran,
                n_cen=len(cen_view),
                n_pmp_akt=len(pmp_akt_view),
                n_pmp_dev=len(pmp_dev_view),
                n_noise=len(noise_view),
            )
        )
    )
    return m


@st.cache_data(show_spinner="Merender peta interaktif...")
def render_cached_map_html(
    selected_rayon: str,
    basemap: str,
    show_rayon: bool,
    show_saluran: bool,
    saluran_color_mode: str,
    show_noise: bool,
    show_centroid: bool,
    show_links: bool,
    show_pompa_aktif: bool,
    show_pompa_kembang: bool,
) -> str:
    """Menghasilkan dan meng-cache dokumen HTML peta Folium."""
    data = load_all_artifacts()
    fmap = build_webgis_map(
        data=data,
        selected_rayon=selected_rayon,
        basemap=basemap,
        show_rayon=show_rayon,
        show_saluran=show_saluran,
        saluran_color_mode=saluran_color_mode,
        show_noise=show_noise,
        show_centroid=show_centroid,
        show_links=show_links,
        show_pompa_aktif=show_pompa_aktif,
        show_pompa_kembang=show_pompa_kembang,
    )
    return fmap._repr_html_()


def main() -> None:
    st.set_page_config(
        page_title="WebGIS Analisis Persebaran Titik Saluran Drainase Kota Surabaya",
        page_icon="🗺️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    data = load_all_artifacts()
    gdf_rayon: gpd.GeoDataFrame = data["rayon"]
    gdf_centroid: gpd.GeoDataFrame = data["centroid"]
    gdf_pompa_aktif: gpd.GeoDataFrame = data["pompa_aktif"]
    gdf_pompa_kembang: gpd.GeoDataFrame = data["pompa_kembang"]
    gdf_noise: gpd.GeoDataFrame = data["noise"]
    df_saluran: pd.DataFrame = data["saluran"]
    df_dbscan_sum: pd.DataFrame = data["dbscan_sum"]
    df_kmeans_sum: pd.DataFrame = data["kmeans_sum"]
    df_eval_rayon: pd.DataFrame = data["eval_rayon"]
    df_eval_sub: pd.DataFrame = data["eval_sub"]
    df_jarak_sum: pd.DataFrame = data["jarak_sum"]
    df_dev_ctx: pd.DataFrame = data["dev_ctx"]

    # --- SECTION 1: HEADER & INTRODUKSI PENELITIAN ---
    st.title("WebGIS Analisis Persebaran Titik Saluran Drainase Kota Surabaya")
    st.caption(
        "Visualisasi hasil analisis klasterisasi spasial dua tahap **DBSCAN (MinPts=4, ε Adaptif Kneedle)** dan "
        "**K-Means++ (Elbow Method)** untuk memahami pola persebaran titik inventarisasi saluran drainase berdasarkan "
        "7 Rayon Pematusan Kota Surabaya (Sistem Koordinat Proyeksi UTM Zona 49S / `EPSG:32749`)."
    )

    # --- SECTION 2: RINGKASAN DATASET & CAKUPAN SPASIAL (DINAMIS DARI DATA) ---
    st.markdown(
        f"""
        <div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; padding: 7px 12px; margin-bottom: 12px; font-size: 12.5px; color: #334155; line-height: 1.5;">
          <b>Cakupan Data Analisis:</b>
          &nbsp;📍 <b>{len(gdf_rayon)} Rayon Pematusan</b> &nbsp;|&nbsp;
          💧 <b>{len(df_saluran):,} Titik Saluran Bersih</b> &nbsp;|&nbsp;
          🔍 <b>{len(gdf_noise)} Titik di Luar Kelompok (Noise DBSCAN / {len(gdf_noise)/len(df_saluran)*100:.2f}%)</b> &nbsp;|&nbsp;
          ⭐ <b>{len(gdf_centroid)} Titik Tengah Kelompok (Centroid K-Means)</b> &nbsp;|&nbsp;
          🔺 <b>{len(gdf_pompa_aktif)} Rumah Pompa Operasional Aktif</b>
          <span style="color:#64748B;">(+ {len(gdf_pompa_kembang)} Pengembangan Baru terpisah)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- SECTION 3 & SIDEBAR: PANEL KONTROL & PENGATURAN LAYER ---
    with st.sidebar:
        st.header("Panel Kontrol Peta")

        rayon_options = ["Semua 7 Rayon"] + gdf_rayon["nama_rayon"].tolist()
        selected_rayon = st.selectbox(
            "Pilih Wilayah Rayon Pematusan",
            rayon_options,
            index=0,
            help="Pilih 1 rayon spesifik untuk mengisolasi tampilan wilayah (isolated zoom) atau 'Semua 7 Rayon' untuk tinjauan makro.",
        )
        is_all = (selected_rayon == "Semua 7 Rayon")

        basemap = st.selectbox(
            "Peta Dasar (Basemap)",
            ["OpenStreetMap", "Esri Light Gray (Bersih)"],
            index=0,
            help="Pilih latar belakang peta kartografi.",
        )

        st.markdown("---")
        st.subheader("Pengaturan Layer Peta")

        show_rayon = st.checkbox(
            "Batas Rayon Pematusan",
            value=True,
            help="Menampilkan batas poligon wilayah rayon pematusan Kota Surabaya.",
        )

        # Smart default: mode 'Semua 7 Rayon' default FALSE (makro bersih), mode 1 rayon default TRUE
        if "last_selected_rayon" not in st.session_state:
            st.session_state["last_selected_rayon"] = selected_rayon
            st.session_state["show_saluran"] = not is_all
        elif st.session_state["last_selected_rayon"] != selected_rayon:
            st.session_state["last_selected_rayon"] = selected_rayon
            st.session_state["show_saluran"] = not is_all

        show_saluran = st.checkbox(
            "Titik Saluran Drainase (21.272 titik)",
            key="show_saluran",
            help="Layer titik saluran otomatis dinonaktifkan pada mode makro 'Semua 7 Rayon' agar tampilan bersih dan ringan. "
                 "Otomatis aktif saat memilih 1 rayon spesifik, atau dapat dicentang manual.",
        )
        saluran_color_mode = st.radio(
            "Pewarnaan Titik Saluran",
            ["Berdasarkan Subkelompok Saluran (K-Means)", "Berdasarkan Kepadatan Titik (DBSCAN)"],
            index=0,
            disabled=not show_saluran,
            help="Pilih apakah warna titik membedakan subkelompok K-Means (C1–CK) atau klasifikasi kepadatan spasial DBSCAN (Core/Border/Noise).",
        )

        show_noise = st.checkbox(
            "Titik di Luar Kelompok / Noise DBSCAN (164 titik)",
            value=True,
            help="Titik inventarisasi saluran yang terisolasi atau di luar kepadatan spasial kelompok berdasarkan parameter DBSCAN (MinPts=4, ε adaptif).",
        )
        show_centroid = st.checkbox(
            "Titik Tengah Kelompok / Centroid (31 titik)",
            value=True,
            help="Titik koordinat rata-rata (centroid) dari subkelompok saluran hasil K-Means++ sebagai referensi spasial sebaran.",
        )
        show_links = st.checkbox(
            "Garis Jarak Lurus Geometris ke Pompa Aktif",
            value=True,
            disabled=not show_centroid,
            help="Garis penghubung lurus Euclidean (meter) dari titik tengah kelompok ke stasiun rumah pompa operasional aktif terdekat.",
        )

        st.markdown("---")
        st.subheader("Layer Rumah Pompa")
        show_pompa_aktif = st.checkbox(
            "71 Rumah Pompa Operasional Aktif (Acuan Utama)",
            value=True,
            help="Stasiun rumah pompa air yang saat ini berstatus operasional aktif dan menjadi acuan utama analisis jarak.",
        )
        show_pompa_kembang = st.checkbox(
            "12 Pengembangan Baru (Layer Pendukung Terpisah)",
            value=True,
            help="Lokasi rencana/pengembangan baru rumah pompa yang ditampilkan sebagai informasi konteks tambahan terpisah.",
        )

        st.markdown("---")
        with st.expander("📌 Ringkasan Data Penelitian", expanded=False):
            st.write(f"**Wilayah Analisis:** {len(gdf_rayon)} Rayon Pematusan")
            st.write(f"**Total Titik Saluran:** {len(df_saluran):,} titik")
            st.write(f"**Titik Area Padat (Non-Noise):** {len(df_saluran) - len(gdf_noise):,} titik")
            st.write(f"**Titik di Luar Kelompok (Noise):** {len(gdf_noise)} titik ({len(gdf_noise)/len(df_saluran)*100:.2f}%)")
            st.write(f"**Titik Tengah Kelompok:** {len(gdf_centroid)} centroid")
            st.write(f"**Rumah Pompa Aktif:** {len(gdf_pompa_aktif)} stasiun")
            st.write(f"**Rumah Pompa Pengembangan:** {len(gdf_pompa_kembang)} stasiun")

        st.info(
            "**Catatan Metodologis:**\n\n"
            "- Titik tengah (centroid) merupakan **referensi spasial** sebaran saluran, bukan rekomendasi konstruksi fisik.\n"
            "- Jarak dihitung sebagai **jarak lurus Euclidean** dalam meter pada `EPSG:32749`, bukan jarak aliran hidraulis atau cakupan pompa."
        )

    # --- SECTION 4 & 5: KANVAS PETA INTERAKTIF FOLIUM (LANGSUNG DI BAWAH HEADER) ---
    map_html = render_cached_map_html(
        selected_rayon=selected_rayon,
        basemap=basemap,
        show_rayon=show_rayon,
        show_saluran=show_saluran,
        saluran_color_mode=saluran_color_mode,
        show_noise=show_noise,
        show_centroid=show_centroid,
        show_links=show_links,
        show_pompa_aktif=show_pompa_aktif,
        show_pompa_kembang=show_pompa_kembang,
    )
    st.iframe(map_html, height=680, width="stretch")

    # --- SECTION 6, 7 & 8: TATA LETAK BAWAH PERSIS WIREFRAME BAB III (2 KOLOM) ---
    st.markdown("---")

    if is_all:
        ev_row = df_eval_rayon[df_eval_rayon["id_rayon"] == "MEAN"].iloc[0]
        sc_label = "Kualitas Pemisahan (Silhouette)"
        dbi_label = "Kekompakan & Pemisahan (DBI)"
        sc_delta = f"Rata-rata 7 Rayon ({ev_row['kategori_silhouette']})"
        dbi_delta = "Rata-rata 7 Rayon (Unweighted)"
    else:
        ev_row = df_eval_rayon[df_eval_rayon["nama_rayon"] == selected_rayon].iloc[0]
        r_short = selected_rayon.replace("Rayon ", "")
        sc_label = f"Kualitas Pemisahan — {r_short}"
        dbi_label = f"Kekompakan & Pemisahan — {r_short}"
        sc_delta = f"K-Means K={int(ev_row['k_terpilih'])} ({ev_row['kategori_silhouette']})"
        dbi_delta = f"K-Means K={int(ev_row['k_terpilih'])}"

    col_eval, col_table = st.columns([0.30, 0.70], gap="large")

    with col_eval:
        st.subheader("📊 Evaluasi Kualitas Klaster")
        st.metric(
            label=sc_label,
            value=f"{ev_row['silhouette_score']:.4f}",
            delta=sc_delta,
            delta_color="off",
            delta_arrow="off",
            help="Silhouette Coefficient: rentang -1 s.d. +1. Mengukur seberapa terpisah suatu kelompok dari kelompok lain berdasarkan jarak geometris data saluran (nilai lebih tinggi menunjukkan struktur kelompok lebih baik).",
        )
        st.metric(
            label=dbi_label,
            value=f"{ev_row['davies_bouldin_index']:.4f}",
            delta=dbi_delta,
            delta_color="off",
            delta_arrow="off",
            help="Davies-Bouldin Index: non-negatif. Mengukur rasio sebaran internal kelompok terhadap pemisahan antar-kelompok (nilai lebih kecil mendekati 0 menunjukkan struktur kelompok lebih optimal).",
        )

        st.caption(
            "💡 *Catatan: Metrik di atas mengevaluasi kualitas pemisahan geometris titik saluran pada ruang koordinat EPSG:32749, bukan kelayakan fungsi hidraulis.*"
        )

        if not is_all:
            db_row = df_dbscan_sum[df_dbscan_sum["nama_rayon"] == selected_rayon].iloc[0]
            st.markdown(
                f"""
                <div style="font-size:12px; color:#475569; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px; padding:8px 10px; margin-top:8px;">
                  <b>Parameter & Data {selected_rayon}:</b><br>
                  • Ambang Jarak DBSCAN (ε): <code>{db_row['eps_digunakan_m']:.2f} m</code><br>
                  • Titik di Luar Kelompok (Noise): <code>{int(db_row['jumlah_noise'])} titik</code> ({db_row['persen_noise']:.2f}%)<br>
                  • Titik dalam Area Padat: <code>{int(db_row['jumlah_non_noise']):,} titik</code><br>
                  • Jumlah Subkelompok (K): <code>{int(ev_row['k_terpilih'])} Centroid</code>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            tot_db = df_dbscan_sum[df_dbscan_sum["id_rayon"] == "TOTAL"].iloc[0]
            st.markdown(
                f"""
                <div style="font-size:12px; color:#475569; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px; padding:8px 10px; margin-top:8px;">
                  <b>Rekapitulasi 7 Rayon Pematusan:</b><br>
                  • Total Titik Area Padat: <code>{int(tot_db['jumlah_non_noise']):,} titik</code><br>
                  • Total Titik di Luar Kelompok: <code>{int(tot_db['jumlah_noise'])} titik</code> ({tot_db['persen_noise']:.2f}%)<br>
                  • Total Titik Tengah (Centroid): <code>31 Titik Spasial</code><br>
                  • Acuan Utama Rumah Pompa: <code>71 Stasiun Aktif</code>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_table:
        cen_filtered = gdf_centroid if is_all else gdf_centroid[gdf_centroid["nama_rayon"] == selected_rayon]
        cen_filtered = cen_filtered.sort_values("peringkat_jarak_terjauh").reset_index(drop=True)

        st.subheader(f"📋 Tabel Titik Tengah Kelompok Saluran (Centroid Referensi Spasial) — {selected_rayon}")
        st.caption(
            "Tabel berikut merangkum titik tengah geometris dari klaster saluran beserta jarak lurus Euclidean ke rumah pompa aktif terdekat."
        )

        cols_display = [
            "peringkat_jarak_terjauh", "centroid_id", "nama_rayon", "jumlah_titik",
            "latitude", "longitude", "nama_pompa_aktif_terdekat", "jarak_pompa_aktif_terdekat_m",
        ]
        df_disp = cen_filtered[cols_display].rename(columns={
            "peringkat_jarak_terjauh": "Peringkat",
            "centroid_id": "ID Centroid",
            "nama_rayon": "Rayon",
            "jumlah_titik": "Titik Anggota",
            "latitude": "Lat (WGS84)",
            "longitude": "Lng (WGS84)",
            "nama_pompa_aktif_terdekat": "Pompa Aktif Terdekat",
            "jarak_pompa_aktif_terdekat_m": "Jarak Lurus Euclidean (m)",
        })
        st.dataframe(df_disp, width="stretch", hide_index=True)

        st.caption(
            "📏 *Catatan Jarak: Nilai di atas merupakan jarak lurus geometris (Euclidean straight-line) pada proyeksi UTM Zona 49S (EPSG:32749). "
            "Nilai ini tidak menunjukkan cakupan layanan, kapasitas pompa, konektivitas jaringan drainase, atau efektivitas pengendalian banjir.*"
        )

        # Tombol Unduh CSV & GeoJSON (mengikuti filter rayon aktif)
        slug = "semua_7_rayon" if is_all else selected_rayon.lower().replace(" ", "_")
        csv_bytes = cen_filtered.drop(columns="geometry").to_csv(index=False).encode("utf-8")
        geojson_bytes = cen_filtered.to_json(indent=2).encode("utf-8")

        col_dl1, col_dl2, _ = st.columns([1.5, 1.6, 3.5])
        col_dl1.download_button(
            label="📥 Unduh CSV",
            data=csv_bytes,
            file_name=f"titik_tengah_centroid_{slug}.csv",
            mime="text/csv",
            width="stretch",
            help="Mengunduh data tabel titik tengah centroid dalam format CSV tabular.",
        )
        col_dl2.download_button(
            label="📥 Unduh GeoJSON",
            data=geojson_bytes,
            file_name=f"titik_tengah_centroid_{slug}.geojson",
            mime="application/geo+json",
            width="stretch",
            help="Mengunduh fitur titik tengah centroid lengkap dengan geometri spasial dan atribut untuk software GIS (mis. QGIS).",
        )

    # --- DOKUMENTASI & ANALISIS PENDUKUNG LANJUTAN (EXPANDER RAPI DI BAWAH) ---
    st.markdown("---")
    with st.expander("ℹ️ Lihat Dokumentasi & Analisis Pendukung Lanjutan", expanded=False):
        subtab1, subtab2, subtab3 = st.tabs([
            "Rekapitulasi Parameter DBSCAN & K-Means (7 Rayon)",
            "Konteks 12 Pompa Pengembangan Baru (Terpisah)",
            "Galeri Grafik Hasil Penelitian",
        ])

        with subtab1:
            st.markdown("##### Rekapitulasi Parameter Analisis DBSCAN, K-Means++, dan Evaluasi Klaster (7 Rayon)")
            merged_sum = (
                df_dbscan_sum[df_dbscan_sum["id_rayon"] != "TOTAL"][[
                    "id_rayon", "nama_rayon", "jumlah_titik", "eps_digunakan_m",
                    "jumlah_klaster_dbscan", "jumlah_core", "jumlah_border", "jumlah_noise", "persen_noise",
                ]]
                .merge(
                    df_kmeans_sum[df_kmeans_sum["id_rayon"] != "TOTAL"][[
                        "id_rayon", "k_digunakan", "wcss_terpilih_1e9_m2",
                    ]],
                    on="id_rayon",
                )
                .merge(
                    df_eval_rayon[~df_eval_rayon["id_rayon"].isin(["MEAN", "W-MEAN"])][[
                        "id_rayon", "silhouette_score", "kategori_silhouette", "davies_bouldin_index",
                    ]],
                    on="id_rayon",
                )
                .merge(
                    df_jarak_sum[df_jarak_sum["id_rayon"] != "ALL"][[
                        "id_rayon", "jumlah_pompa_aktif_di_rayon", "jarak_min_m", "jarak_rerata_m", "jarak_max_m",
                    ]],
                    on="id_rayon",
                )
            )
            merged_sum_disp = merged_sum.rename(columns={
                "id_rayon": "ID Rayon",
                "nama_rayon": "Rayon",
                "jumlah_titik": "Titik Bersih",
                "eps_digunakan_m": "Ambang Jarak ε (m)",
                "jumlah_klaster_dbscan": "Klaster DBSCAN",
                "jumlah_core": "Titik Padat (Core)",
                "jumlah_border": "Titik Tepi (Border)",
                "jumlah_noise": "Titik Luar (Noise)",
                "persen_noise": "% Noise",
                "k_digunakan": "K Terpilih",
                "wcss_terpilih_1e9_m2": "WCSS (10⁹ m²)",
                "silhouette_score": "Silhouette Score",
                "kategori_silhouette": "Kategori SC",
                "davies_bouldin_index": "Davies-Bouldin Index",
                "jumlah_pompa_aktif_di_rayon": "Pompa Aktif di Rayon",
                "jarak_min_m": "Jarak Lurus Min (m)",
                "jarak_rerata_m": "Rerata Jarak Lurus (m)",
                "jarak_max_m": "Jarak Lurus Maks (m)",
            })
            st.dataframe(merged_sum_disp, width="stretch", hide_index=True)

            st.markdown(f"##### Rincian Silhouette Score per Subkelompok Saluran — {selected_rayon}")
            sub_eval_view = df_eval_sub if is_all else df_eval_sub[df_eval_sub["nama_rayon"] == selected_rayon]
            sub_eval_disp = sub_eval_view.rename(columns={
                "centroid_id": "ID Centroid",
                "id_rayon": "ID Rayon",
                "nama_rayon": "Rayon",
                "kmeans_cluster": "Subkelompok",
                "jumlah_titik": "Titik Anggota",
                "sil_mean": "Rerata Silhouette",
                "sil_median": "Median Silhouette",
                "sil_min": "Min Silhouette",
                "sil_max": "Maks Silhouette",
                "jumlah_sil_negatif": "Jumlah Sil < 0",
                "persen_sil_negatif": "% Sil < 0",
            })
            st.dataframe(sub_eval_disp, width="stretch", hide_index=True)

        with subtab2:
            st.markdown("##### Analisis Sekunder Terpisah: Konteks 12 Lokasi Rumah Pompa Pengembangan Baru")
            st.caption(
                "Sebanyak 12 lokasi rumah pompa berstatus `Pengembangan Baru` **tidak dicampur** ke dalam perhitungan jarak acuan utama ke 71 rumah pompa aktif. "
                "Tabel berikut disajikan untuk memberikan wawasan tambahan mengenai relasi spasial titik tengah kelompok saluran terhadap rencana pengembangan dinas."
            )
            dev_view = df_dev_ctx if is_all else df_dev_ctx[df_dev_ctx["nama_rayon"] == selected_rayon]
            dev_sorted = dev_view.sort_values("selisih_jarak_aktif_minus_kembang_m", ascending=False).reset_index(drop=True)
            dev_disp = dev_sorted.rename(columns={
                "centroid_id": "ID Centroid",
                "nama_rayon": "Rayon Centroid",
                "jarak_pompa_aktif_terdekat_m": "Jarak Pompa Aktif (m)",
                "id_pompa_aktif_terdekat": "ID Pompa Aktif Terdekat",
                "id_pengembangan_terdekat": "ID Pompa Pengembangan",
                "nama_pengembangan_terdekat": "Pompa Pengembangan Terdekat",
                "rayon_pengembangan_terdekat": "Rayon Pengembangan",
                "jarak_pengembangan_terdekat_m": "Jarak ke Pengembangan (m)",
                "pengembangan_lebih_dekat_dari_aktif": "Lebih Dekat ke Pengembangan?",
                "selisih_jarak_aktif_minus_kembang_m": "Selisih Jarak (Aktif - Kembang) (m)",
            })
            st.dataframe(dev_disp, width="stretch", hide_index=True)

        with subtab3:
            st.markdown("##### Galeri Grafik Hasil Penelitian (`outputs/figures/`)")
            gallery = [
                ("Tahap 3 — Grafik k-Distance (k=4) & Epsilon Kneedle per Rayon", FIGURES_DIR / "03_kdistance_kneedle_7_rayon.png"),
                ("Tahap 4 — Grafik Elbow Method (K=2..10) & K Terpilih per Rayon", FIGURES_DIR / "04_elbow_method_7_rayon.png"),
                ("Tahap 5 — Silhouette Plot per Subcluster (7 Rayon)", FIGURES_DIR / "05_silhouette_plot_7_rayon.png"),
                ("Tahap 5 — Komparasi SC & DBI pada Rentang K=2..10", FIGURES_DIR / "05_komparasi_k2_k10_sc_dbi.png"),
                ("Tahap 6 — Peta Garis Penghubung (Spider Map) ke 71 Pompa Aktif", FIGURES_DIR / "06_peta_spider_jarak_pompa.png"),
                ("Tahap 6 — Peringkat & Distribusi Jarak 31 Centroid", FIGURES_DIR / "06_distribusi_jarak_centroid_pompa.png"),
            ]
            for title, path in gallery:
                if path.exists():
                    with st.expander(title, expanded=False):
                        st.image(str(path), width="stretch")

    # --- SECTION 5: PERINGATAN & BATASAN INTERPRETASI PENELITIAN (DISCLAIMER) ---
    st.markdown("---")
    st.warning(
        "**Batasan Interpretasi Penelitian:**\n\n"
        "WebGIS ini menampilkan hasil analisis clustering terhadap titik inventarisasi saluran drainase. "
        "Titik tengah kelompok (centroid) merupakan **ringkasan posisi geografis data sebagai referensi spasial**, "
        "**BUKAN rekomendasi final lokasi pembangunan rumah pompa** dan belum melalui validasi teknis. "
        "Analisis ini belum mempertimbangkan kondisi hidrologi, kapasitas saluran dan pompa, elevasi lahan, ketersediaan lahan, "
        "jaringan aliran drainase, maupun validasi fisik di lapangan.\n\n"
        "Jarak yang ditampilkan merupakan **jarak lurus geometris (Euclidean straight-line)** ke rumah pompa aktif terdekat "
        "pada proyeksi UTM Zona 49S (`EPSG:32749`), **bukan jarak penelusuran jaringan fisik drainase atau ukuran cakupan layanan pompa**."
    )


if __name__ == "__main__":
    main()
