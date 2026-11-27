"""
Prototipe WebGIS Penelitian Skripsi — Streamlit + Folium (UI/UX Redesign Kedinasan & Akademis)
Judul: Penentuan Lokasi Rumah Pompa Air Pengendali Banjir Menggunakan
       Klasterisasi DBSCAN dan K-Means (Studi Kasus: Kota Surabaya)

Prinsip Desain & Metodologi (Research-Aware UI/UX):
1. Default startup bersih (kosongan) dengan tombol reset layer peta.
2. Seluruh fitur disebutkan tepat satu kali secara padat dan to-the-point tanpa duplikasi.
3. Centroid K-Means merepresentasikan Titik Pusat Massa Kelompok data saluran sebagai
   kandidat awal referensi spasial sebaran, BUKAN rekomendasi pembangunan rumah pompa final.
4. Lingkaran persebaran anggota subcluster merepresentasikan batas sebaran spasial data
   saluran (r_visual = r * 1.05), BUKAN radius pelayanan pompa, catchment area, atau jangkauan hidraulik.
5. Jarak yang ditampilkan adalah jarak geometris lurus (Euclidean straight-line)
   pada koordinat proyeksi UTM Zona 49S (EPSG:32749) terhadap 71 rumah pompa aktif (baseline utama).
6. Sebanyak 12 lokasi rumah pompa Pengembangan Baru ditampilkan sebagai layer
   informasi pendukung terpisah (tidak dicampur ke analisis jarak acuan utama).
7. Penyesuaian terhadap sempadan Badan Air merupakan pengolahan tambahan (post-processing spasial)
   tanpa mengubah hasil utama clustering, nilai K, maupun evaluasi matematis.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import streamlit as st
import streamlit.components.v1 as components


PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
GEOJSON_DIR = PROJECT_ROOT / "outputs" / "geojson"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

# Mapping awalan ID kandidat per rayon pematusan
RAYON_PREFIX: Dict[str, str] = {
    "Rayon Benowo": "B",
    "Rayon Tandes": "T",
    "Rayon Wiyung": "W",
    "Rayon Jambangan": "J",
    "Rayon Rungkut": "R",
    "Rayon Genteng": "G",
    "Rayon Gubeng": "GU",
}

RAYON_SHORT_NAME: Dict[str, str] = {
    "Rayon Benowo": "Benowo",
    "Rayon Tandes": "Tandes",
    "Rayon Wiyung": "Wiyung",
    "Rayon Jambangan": "Jambangan",
    "Rayon Rungkut": "Rungkut",
    "Rayon Genteng": "Genteng",
    "Rayon Gubeng": "Gubeng",
}

# Palet warna subcluster K-Means (konsisten antar visualisasi)
SUBCLUSTER_PALETTE: List[str] = [
    "#2563EB",  # Biru
    "#059669",  # Hijau Zamrud
    "#D97706",  # Oranye Amber
    "#7C3AED",  # Ungu Violet
    "#DB2777",  # Merah Muda Fuchia
    "#0891B2",  # Sian Teal
    "#4F46E5",  # Indigo
    "#65A30D",  # Hijau Limau
    "#EA580C",  # Oranye Bata
    "#0D9488",  # Toska Gelap
]

# Palet warna kelompok kepadatan DBSCAN
DBSCAN_CLUSTER_PALETTE: List[str] = [
    "#2563EB", "#059669", "#D97706", "#7C3AED", "#DB2777",
    "#0891B2", "#4F46E5", "#65A30D", "#EA580C", "#0D9488",
]

# Warna netral untuk titik saluran yang tidak tergabung dalam kelompok (Noise DBSCAN)
NEUTRAL_NOISE_COLOR = "#64748B"  # Slate Gray netral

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

    # Format penomoran kandidat per rayon (B-01, T-01, dll.)
    gdf_centroid["prefix"] = gdf_centroid["nama_rayon"].map(RAYON_PREFIX)
    gdf_centroid["kandidat_id"] = (
        gdf_centroid["prefix"]
        + "-"
        + gdf_centroid["kmeans_cluster"].astype(int).apply(lambda x: f"{x:02d}")
    )
    gdf_centroid["kandidat_nomor"] = "Kandidat " + gdf_centroid["kmeans_cluster"].astype(str)
    gdf_centroid["r_visual_m"] = gdf_centroid["jarak_maks_ke_centroid_m"] * 1.05

    # Sinkronisasi kandidat_id ke gdf_links
    cid_to_kid = dict(zip(gdf_centroid["centroid_id"], gdf_centroid["kandidat_id"]))
    cid_to_knom = dict(zip(gdf_centroid["centroid_id"], gdf_centroid["kandidat_nomor"]))
    gdf_links["kandidat_id"] = gdf_links["centroid_id"].map(cid_to_kid)
    gdf_links["kandidat_nomor"] = gdf_links["centroid_id"].map(cid_to_knom)

    # Data 21.272 titik saluran bersih hasil DBSCAN + K-Means
    saluran_cols = [
        "no", "id_titik", "nama_saluran", "kode_hierarki", "id_rayon", "nama_rayon",
        "longitude", "latitude", "easting", "northing",
        "dbscan_role", "dbscan_cluster", "is_non_noise", "kmeans_cluster", "centroid_id",
    ]
    df_saluran = pd.read_csv(PROCESSED_DIR / "saluran_kmeans_utm49s.csv", usecols=saluran_cols)
    df_saluran["kandidat_id"] = df_saluran["centroid_id"].map(cid_to_kid)

    # Tabel ringkasan & evaluasi
    df_dbscan_sum = pd.read_csv(TABLES_DIR / "03_dbscan_ringkasan_per_rayon.csv")
    df_kmeans_sum = pd.read_csv(TABLES_DIR / "04_kmeans_ringkasan_per_rayon.csv")
    df_eval_rayon = pd.read_csv(TABLES_DIR / "05_evaluasi_kmeans_per_rayon.csv")
    df_eval_sub = pd.read_csv(TABLES_DIR / "05_evaluasi_silhouette_per_subcluster.csv")
    df_jarak_sum = pd.read_csv(TABLES_DIR / "06_ringkasan_jarak_per_rayon.csv")
    df_dev_ctx = pd.read_csv(TABLES_DIR / "06_konteks_sekunder_pompa_pengembangan.csv")

    # Sinkronisasi kandidat_id ke df_eval_sub dan df_dev_ctx
    df_eval_sub["kandidat_id"] = df_eval_sub["centroid_id"].map(cid_to_kid)
    df_dev_ctx["kandidat_id"] = df_dev_ctx["centroid_id"].map(cid_to_kid)

    # Data Badan Air & Penyelarasan Spasial Centroid (Pengolahan Tambahan)
    gdf_badan_air = gpd.read_file(GEOJSON_DIR / "badan_air_surabaya.geojson")
    gdf_snapped = gpd.read_file(GEOJSON_DIR / "31_centroid_diselaraskan_badan_air.geojson")
    gdf_lines_badan_air = gpd.read_file(GEOJSON_DIR / "31_garis_pergeseran_badan_air.geojson")
    df_penyelarasan = pd.read_csv(TABLES_DIR / "07_penyelarasan_centroid_badan_air.csv")

    gdf_snapped["kandidat_id"] = gdf_snapped["centroid_id"].map(cid_to_kid)
    gdf_snapped["kandidat_nomor"] = gdf_snapped["centroid_id"].map(cid_to_knom)
    gdf_lines_badan_air["kandidat_id"] = gdf_lines_badan_air["centroid_id"].map(cid_to_kid)
    gdf_lines_badan_air["kandidat_nomor"] = gdf_lines_badan_air["centroid_id"].map(cid_to_knom)
    df_penyelarasan["kandidat_id"] = df_penyelarasan["centroid_id"].map(cid_to_kid)
    df_penyelarasan["kandidat_nomor"] = df_penyelarasan["centroid_id"].map(cid_to_knom)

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
        "badan_air": gdf_badan_air,
        "snapped": gdf_snapped,
        "garis_badan_air": gdf_lines_badan_air,
        "penyelarasan": df_penyelarasan,
    }


@st.cache_data(show_spinner="Menghitung zona radius jangkauan kepadatan DBSCAN (ε)...")
def load_dbscan_radius_zones() -> gpd.GeoDataFrame:
    """Membentuk selubung zona jangkauan radius ε dari seluruh Core Point tiap klaster DBSCAN (88 klaster)."""
    usecols = [
        "id_rayon", "nama_rayon", "easting", "northing",
        "dbscan_eps_m", "dbscan_cluster", "dbscan_role", "id_titik",
    ]
    df_db = pd.read_csv(PROCESSED_DIR / "saluran_dbscan_utm49s.csv", usecols=usecols)
    non_noise = df_db[df_db["dbscan_cluster"] >= 0]

    stats = non_noise.groupby(["id_rayon", "nama_rayon", "dbscan_cluster"], as_index=False).agg(
        jumlah_titik=("id_titik", "count"),
        jumlah_core=("dbscan_role", lambda s: int((s == "Core").sum())),
        jumlah_border=("dbscan_role", lambda s: int((s == "Border").sum())),
        eps_m=("dbscan_eps_m", "first"),
    )

    cores = non_noise[non_noise["dbscan_role"] == "Core"].copy()
    pts = gpd.points_from_xy(cores["easting"], cores["northing"])
    bufs = shapely.buffer(pts, cores["dbscan_eps_m"].to_numpy(), quad_segs=12)
    gdf_cores = gpd.GeoDataFrame(
        cores[["id_rayon", "nama_rayon", "dbscan_cluster"]],
        geometry=bufs,
        crs="EPSG:32749",
    )
    zones = gdf_cores.dissolve(by=["id_rayon", "nama_rayon", "dbscan_cluster"]).reset_index()
    zones = zones.merge(stats, on=["id_rayon", "nama_rayon", "dbscan_cluster"], how="left")
    zones["geometry"] = zones["geometry"].simplify(2.5, preserve_topology=True)
    return zones.to_crs("EPSG:4326")


def _star_div_icon(kandidat_id: str, is_highlighted: bool = False) -> folium.DivIcon:
    """Ikon SVG bintang emas berbingkai gelap: Centroid Asli K-Means (Hasil Utama)."""
    fill_color = "#F59E0B" if not is_highlighted else "#E11D48"
    stroke_color = "#0F172A" if not is_highlighted else "#FFFFFF"
    badge_bg = "#1E293B" if not is_highlighted else "#E11D48"
    badge_color = "#FFFFFF"

    svg = f"""
    <div style="position: relative; width: 34px; height: 34px; transform: translate(-17px, -17px); pointer-events:none;">
      <svg viewBox="0 0 32 32" width="32" height="32" style="filter: drop-shadow(0 2px 4px rgba(15,23,42,0.45));">
        <polygon points="16,2 20.1,11.2 30,12.2 22.5,18.8 24.7,28.8 16,23.6 7.3,28.8 9.5,18.8 2,12.2 11.9,11.2"
                 fill="{fill_color}" stroke="{stroke_color}" stroke-width="1.8"/>
      </svg>
      <div style="position:absolute; top:27px; left:50%; transform:translateX(-50%);
                  background:{badge_bg}; border:1.2px solid #FFFFFF; border-radius:4px;
                  padding:1px 5px; font-size:10px; font-weight:800; color:{badge_color}; white-space:nowrap;
                  box-shadow: 0 1px 3px rgba(0,0,0,0.3); font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;">
        {kandidat_id}
      </div>
    </div>
    """
    return folium.DivIcon(html=svg, icon_size=(0, 0), icon_anchor=(0, 0))


def _snapped_water_icon(kandidat_id: str, status: str = "Terselaraskan ke Sempadan", is_highlighted: bool = False) -> folium.DivIcon:
    """Ikon SVG target: Kandidat Centroid Penyesuaian Badan Air (Hasil Pengolahan Tambahan)."""
    if is_highlighted:
        fill_color = "#DC2626"
        badge_bg = "#DC2626"
        badge_border = "#FFFFFF"
    elif status == "Langsung di Sempadan":
        fill_color = "#10B981"
        badge_bg = "#065F46"
        badge_border = "#34D399"
    elif status == "Dipertahankan di Centroid Asal":
        fill_color = "#D97706"
        badge_bg = "#78350F"
        badge_border = "#FCD34D"
    else:  # Terselaraskan ke Sempadan
        fill_color = "#059669"
        badge_bg = "#064E3B"
        badge_border = "#34D399"

    badge_symbol = "*" if status != "Dipertahankan di Centroid Asal" else "°"

    svg = f"""
    <div style="position: relative; width: 34px; height: 34px; transform: translate(-17px, -17px); pointer-events:none;">
      <svg viewBox="0 0 32 32" width="32" height="32" style="filter: drop-shadow(0 2px 4px rgba(0,0,0,0.4));">
        <circle cx="16" cy="16" r="13" fill="{fill_color}" stroke="#FFFFFF" stroke-width="2"/>
        <circle cx="16" cy="16" r="8" fill="#FFFFFF" opacity="0.35"/>
        <circle cx="16" cy="16" r="4" fill="#FFFFFF"/>
      </svg>
      <div style="position:absolute; top:27px; left:50%; transform:translateX(-50%);
                  background:{badge_bg}; border:1.2px solid {badge_border}; border-radius:4px;
                  padding:1px 5px; font-size:10px; font-weight:800; color:#FFFFFF; white-space:nowrap;
                  box-shadow: 0 1px 3px rgba(0,0,0,0.3); font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;">
        {kandidat_id}{badge_symbol}
      </div>
    </div>
    """
    return folium.DivIcon(html=svg, icon_size=(0, 0), icon_anchor=(0, 0))


def _pump_div_icon(is_active: bool) -> folium.DivIcon:
    """Ikon SVG pembeda simbol rumah pompa: segitiga merah (71 Aktif) vs kotak ungu (12 Pengembangan)."""
    if is_active:
        svg = """
        <div style="transform: translate(-9px, -9px); pointer-events:none;">
          <svg viewBox="0 0 20 20" width="18" height="18" style="filter: drop-shadow(0 1px 3px rgba(0,0,0,0.4));">
            <polygon points="10,2 18,17 2,17" fill="#DC2626" stroke="#FFFFFF" stroke-width="1.6"/>
          </svg>
        </div>
        """
    else:
        svg = """
        <div style="transform: translate(-8px, -8px); pointer-events:none;">
          <svg viewBox="0 0 18 18" width="16" height="16" style="filter: drop-shadow(0 1px 3px rgba(0,0,0,0.4));">
            <rect x="2" y="2" width="14" height="14" rx="2" fill="#7C3AED" stroke="#FFFFFF" stroke-width="1.6"/>
          </svg>
        </div>
        """
    return folium.DivIcon(html=svg, icon_size=(0, 0), icon_anchor=(0, 0))


def _build_legend_html(
    n_cen: int,
    n_pmp_akt: int,
    n_pmp_dev: int,
    n_noise: int,
    show_rayon: bool,
    show_subcluster_area: bool,
    show_saluran_kmeans: bool,
    show_saluran_dbscan: bool,
    show_noise: bool,
    show_centroid: bool,
    show_links: bool,
    show_pompa_aktif: bool,
    show_pompa_kembang: bool,
    show_badan_air: bool,
    show_centroid_snapped: bool,
    show_garis_badan_air: bool,
    use_all_pumps: bool,
    show_dbscan_radius: bool = False,
) -> str:
    """Legenda dinamis yang hanya menampilkan simbol dari layer yang sedang aktif di peta."""
    content_lines: List[str] = []

    if show_rayon:
        content_lines.append('<div><span style="display:inline-block; width:12px; height:12px; background:#94A3B8; border:1px solid #475569; margin-right:5px; vertical-align:middle;"></span> Batas Rayon Pematusan</div>')
    if show_pompa_aktif:
        content_lines.append(f'<div><span style="color:#DC2626; font-size:13px;">&#9650;</span> 71 Pompa Aktif ({n_pmp_akt})</div>')
    if show_pompa_kembang:
        content_lines.append(f'<div><span style="color:#7C3AED; font-size:12px;">&#9632;</span> 12 Pompa Rencana ({n_pmp_dev})</div>')
    if show_badan_air:
        content_lines.append('<div><span style="display:inline-block; width:12px; height:12px; background:#0284C7; border:1px solid #0369A1; margin-right:5px; vertical-align:middle;"></span> Jaringan Sungai & Badan Air</div>')
    if show_saluran_dbscan:
        content_lines.append('<div><span style="color:#8B5CF6; font-size:12px;">&#9679;</span> Titik Klaster Kepadatan DBSCAN</div>')
    if show_dbscan_radius:
        content_lines.append('<div><span style="display:inline-block; width:14px; height:12px; border-radius:4px; background:rgba(139,92,246,0.16); border:1.8px dashed #7C3AED; margin-right:5px; vertical-align:middle;"></span> Radius Kepadatan DBSCAN (&epsilon;)</div>')
    if show_noise:
        content_lines.append(f'<div><span style="color:{NEUTRAL_NOISE_COLOR}; font-size:12px;">&#9679;</span> Titik Saluran Noise DBSCAN ({n_noise})</div>')
    if show_saluran_kmeans:
        content_lines.append('<div><span style="color:#2563EB; font-size:12px;">&#9679;</span> Titik Saluran Klaster K-Means</div>')
    if show_centroid:
        content_lines.append(f'<div><span style="color:#F59E0B; font-size:14px;">&#9733;</span> Centroid K-Means ({n_cen} Titik)</div>')
    if show_subcluster_area:
        content_lines.append('<div><span style="display:inline-block; width:14px; height:14px; border-radius:50%; background:rgba(37,99,235,0.18); border:1.8px dashed #2563EB; margin-right:5px; vertical-align:middle;"></span> Radius Sebaran Cluster K-Means</div>')
    if show_links:
        if use_all_pumps:
            content_lines.append('<div><span style="color:#1F77B4; font-weight:700;">&#8213;</span> Jarak ke Pompa Aktif</div>')
            content_lines.append('<div><span style="color:#7C3AED; font-weight:700;">- - -</span> Jarak ke Pompa Rencana</div>')
        else:
            content_lines.append('<div><span style="color:#1F77B4; font-weight:700;">&#8213;</span> Jarak Pompa (Sama Rayon)</div>')
            content_lines.append('<div><span style="color:#D95F02; font-weight:700;">- - -</span> Jarak Pompa (Lintas Rayon)</div>')
    if show_centroid_snapped:
        content_lines.append('<div><span style="display:inline-block; width:12px; height:12px; border-radius:50%; background:#059669; border:2px solid #FFFFFF; margin-right:5px; vertical-align:middle;"></span> Centroid Penyesuaian Air</div>')
    if show_garis_badan_air:
        content_lines.append('<div><span style="color:#059669; font-weight:700;">- - -</span> Vektor Geser ke Sempadan</div>')

    if not content_lines:
        content_lines.append('<div style="color:#64748B; font-style:italic;">Peta kosong. Aktifkan layer di panel samping untuk menampilkan data.</div>')
    else:
        content_lines.insert(0, '<div style="font-weight:700; font-size:12px; margin-bottom:5px; color:#0F172A; border-bottom:1px solid #E2E8F0; padding-bottom:3px;">Legenda Layer Aktif</div>')

    body_html = "".join(content_lines)
    return f"""
    <div style="
        position: fixed;
        bottom: 24px; left: 20px; z-index: 9999;
        background: rgba(255, 255, 255, 0.96);
        border: 1px solid #CBD5E1; border-radius: 8px;
        padding: 9px 13px; font-size: 11.5px; line-height: 1.5;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.12); max-width: 310px;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        color: #0F172A;">
      {body_html}
    </div>
    """


def build_webgis_map(
    data: Dict[str, object],
    selected_rayon: str,
    basemap: str,
    show_rayon: bool,
    show_saluran_kmeans: bool,
    show_saluran_dbscan: bool,
    show_subcluster_area: bool,
    show_noise: bool,
    show_centroid: bool,
    show_links: bool,
    show_pompa_aktif: bool,
    show_pompa_kembang: bool,
    highlight_kandidat_id: Optional[str] = None,
    show_badan_air: bool = False,
    show_centroid_snapped: bool = False,
    show_garis_badan_air: bool = False,
    use_all_pumps: bool = False,
    show_dbscan_radius: bool = False,
    gdf_dbscan_zones: Optional[gpd.GeoDataFrame] = None,
) -> folium.Map:
    """Membangun objek peta interaktif Folium berdasarkan layer yang dipilih pengguna."""
    gdf_rayon: gpd.GeoDataFrame = data["rayon"]
    gdf_centroid: gpd.GeoDataFrame = data["centroid"]
    gdf_links: gpd.GeoDataFrame = data["links"]
    gdf_pompa_aktif: gpd.GeoDataFrame = data["pompa_aktif"]
    gdf_pompa_kembang: gpd.GeoDataFrame = data["pompa_kembang"]
    gdf_noise: gpd.GeoDataFrame = data["noise"]
    df_saluran: pd.DataFrame = data["saluran"]
    df_dbscan_sum: pd.DataFrame = data["dbscan_sum"]
    df_dev_ctx: pd.DataFrame = data.get("dev_ctx", pd.DataFrame())
    gdf_badan_air: Optional[gpd.GeoDataFrame] = data.get("badan_air")
    gdf_snapped: Optional[gpd.GeoDataFrame] = data.get("snapped")
    gdf_lines_badan_air: Optional[gpd.GeoDataFrame] = data.get("garis_badan_air")

    is_all = (selected_rayon == "Semua 7 Rayon")

    # Filter data spasial sesuai pilihan wilayah
    cen_view = gdf_centroid if is_all else gdf_centroid[gdf_centroid["nama_rayon"] == selected_rayon]
    lnk_view = gdf_links if is_all else gdf_links[gdf_links["nama_rayon"] == selected_rayon]
    noise_view = gdf_noise if is_all else gdf_noise[gdf_noise["nama_rayon"] == selected_rayon]
    sal_view = df_saluran if is_all else df_saluran[df_saluran["nama_rayon"] == selected_rayon]

    # Untuk rumah pompa aktif: sertakan pompa lintas rayon jika menjadi acuan terdekat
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

    # Inisialisasi peta Folium dengan multi-basemap switcher
    m = folium.Map(
        location=SURABAYA_CENTER,
        zoom_start=12,
        tiles=None,
        prefer_canvas=True,
        control_scale=True,
    )

    # Basemap 1: OpenStreetMap (Peta Jalan & Gang)
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="🗺️ OpenStreetMap (Peta Jalan)",
        control=True,
        show=(basemap.startswith("OpenStreetMap")),
    ).add_to(m)

    # Basemap 2: Esri Satellite World Imagery (Foto Udara Satelit)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri",
        name="🛰️ Esri Satellite (Foto Udara)",
        control=True,
        show=(basemap.startswith("Esri Satellite")),
    ).add_to(m)

    # Basemap 3: Esri Light Gray Canvas (Peta Bersih)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri",
        name="⚪ Esri Light Gray (Peta Bersih)",
        control=True,
        show=(basemap.startswith("Esri Light Gray")),
    ).add_to(m)

    # 1. Layer Batas Rayon Pematusan (dengan Efek Sorot Spotlight & Blur/Dimmed)
    if show_rayon:
        fg_rayon = folium.FeatureGroup(name="Batas Wilayah Rayon Pematusan")
        for _, row in gdf_rayon.iterrows():
            rname = row["nama_rayon"]
            is_selected = (rname == selected_rayon)

            if is_all:
                fc = row["warna_qgis"]
                fo = 0.10
                ec = "#475569"
                lw = 1.6
                dash = None
            elif is_selected:
                fc = row["warna_qgis"]
                fo = 0.24
                ec = "#0F172A"
                lw = 3.2
                dash = None
            else:
                fc = "#CBD5E1"
                fo = 0.03
                ec = "#94A3B8"
                lw = 0.8
                dash = "4, 4"

            if is_all:
                tooltip_html = (
                    f"<b>{row['id_rayon']} — {rname}</b><br>"
                    f"Luas: {row['luas_km2']:.2f} km²<br>"
                    f"Data saluran bersih: {int(row['jumlah_titik']):,} titik"
                )
            else:
                n_nn = int(row["jumlah_titik"]) - int(row["jumlah_noise"])
                tooltip_html = (
                    f"<b>{row['id_rayon']} — {rname}</b><br>"
                    f"Luas: {row['luas_km2']:.2f} km² • Data saluran bersih: {int(row['jumlah_titik']):,} titik<br>"
                    f"Ambang Jarak DBSCAN ε: {row['eps_digunakan_m']:.2f} m (MinPts = 4)<br>"
                    f"Titik Noise: {int(row['jumlah_noise'])} titik • Non-Noise: {n_nn:,} titik<br>"
                    f"Klaster DBSCAN: {int(row['jumlah_klaster_dbscan'])} klaster<br>"
                    f"Subcluster K-Means: {int(row['k_terpilih'])} kelompok (SC: {row['silhouette_score']:.4f} | DBI: {row['davies_bouldin_index']:.4f})<br>"
                    f"Rumah Pompa Aktif di Rayon: {int(row['jumlah_pompa_aktif_di_rayon'])} stasiun"
                )
            folium.GeoJson(
                data=row.geometry.__geo_interface__,
                style_function=lambda _, fc=fc, fo=fo, ec=ec, lw=lw, da=dash: {
                    "fillColor": fc,
                    "fillOpacity": fo,
                    "color": ec,
                    "weight": lw,
                    "dashArray": da,
                },
                tooltip=folium.Tooltip(tooltip_html, sticky=True),
            ).add_to(fg_rayon)
        fg_rayon.add_to(m)

    # 1b. Layer Radius Jangkauan Kepadatan DBSCAN (ε Core Point per Klaster)
    if show_dbscan_radius:
        if gdf_dbscan_zones is None:
            gdf_dbscan_zones = load_dbscan_radius_zones()
        db_zones_view = gdf_dbscan_zones if is_all else gdf_dbscan_zones[gdf_dbscan_zones["nama_rayon"] == selected_rayon]
        if len(db_zones_view) > 0:
            fg_db_rad = folium.FeatureGroup(name=f"Radius Kepadatan DBSCAN ε ({len(db_zones_view)} klaster)")
            for _, drow in db_zones_view.iterrows():
                dc_id = int(drow["dbscan_cluster"])
                col = DBSCAN_CLUSTER_PALETTE[dc_id % len(DBSCAN_CLUSTER_PALETTE)]
                eps_val = float(drow["eps_m"])
                n_pts = int(drow["jumlah_titik"])
                n_core = int(drow["jumlah_core"])
                n_border = int(drow["jumlah_border"])
                rname = drow["nama_rayon"]
                rid = drow["id_rayon"]

                db_popup = f"""
                <div style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; font-size:12px; line-height:1.45; color:#0F172A; min-width:270px;">
                  <div style="font-weight:700; font-size:13px; color:{col}; border-bottom:1px solid #CBD5E1; padding-bottom:3px; margin-bottom:5px;">
                    Radius Kepadatan DBSCAN (&epsilon;) — Klaster C{dc_id}
                  </div>
                  <table style="width:100%; border-collapse:collapse; font-size:11.5px;">
                    <tr><td style="padding:2px 0;"><b>Wilayah Rayon</b></td><td>: {rid} — {rname}</td></tr>
                    <tr><td style="padding:2px 0;"><b>Ambang Radius (&epsilon;)</b></td><td>: <b>{eps_val:,.2f} meter</b> (MinPts = 4)</td></tr>
                    <tr><td style="padding:2px 0;"><b>Total Anggota</b></td><td>: <b>{n_pts:,} titik</b> ({n_core:,} Core, {n_border:,} Border)</td></tr>
                  </table>
                  <div style="margin-top:6px; padding-top:4px; border-top:1px dashed #CBD5E1; font-size:10px; color:#64748B; line-height:1.35;">
                    <i>*Zona ini merupakan gabungan lingkaran radius jangkauan kepadatan (&epsilon; = {eps_val:,.2f} m) seluruh Core Point pada klaster ini. Seluruh titik Core &amp; Border berada di dalam zona ini, sedangkan titik Noise berada di luar zona ini.</i>
                  </div>
                </div>
                """
                folium.GeoJson(
                    data=drow.geometry.__geo_interface__,
                    style_function=lambda _, col=col: {
                        "fillColor": col,
                        "fillOpacity": 0.14,
                        "color": col,
                        "weight": 1.8,
                        "dashArray": "5, 4",
                    },
                    tooltip=folium.Tooltip(
                        f"Klaster DBSCAN {rid} C{dc_id} | Radius ε = {eps_val:,.2f} m (MinPts=4) | {n_pts:,} titik ({n_core:,} Core, {n_border:,} Border)",
                        sticky=True,
                    ),
                    popup=folium.Popup(db_popup, max_width=320),
                ).add_to(fg_db_rad)
            fg_db_rad.add_to(m)

    # 2. Layer Radius Sebaran Anggota Cluster K-Means
    should_render_radius = show_subcluster_area or (highlight_kandidat_id is not None)
    if should_render_radius and len(cen_view) > 0:
        fg_circles = folium.FeatureGroup(name=f"Radius Sebaran Cluster ({len(cen_view)} cluster)")
        for _, row in cen_view.iterrows():
            kid = row["kandidat_id"]
            is_hl = (highlight_kandidat_id == kid)

            # Jika layer radius tidak aktif tetapi ada kandidat dipilih, gambar HANYA radius kandidat tersebut
            if not show_subcluster_area and not is_hl:
                continue

            r_max = float(row["jarak_maks_ke_centroid_m"])
            r_visual = float(row["r_visual_m"])
            k_idx = int(row["kmeans_cluster"])
            col = SUBCLUSTER_PALETTE[(k_idx - 1) % len(SUBCLUSTER_PALETTE)]
            knom = row["kandidat_nomor"]
            rname = row["nama_rayon"]
            n_pts = int(row["jumlah_titik"])

            if is_hl:
                circ_color = "#DC2626"
                circ_weight = 3.2
                circ_opacity = 0.25
                dash_style = None
            else:
                circ_color = col
                circ_weight = 1.6
                circ_opacity = 0.10
                dash_style = "5, 5"

            circle_popup = f"""
            <div style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; font-size:12px; line-height:1.45; color:#0F172A; min-width:260px;">
              <div style="font-weight:700; font-size:13px; color:#1E3A8A; border-bottom:1px solid #CBD5E1; padding-bottom:3px; margin-bottom:5px;">
                Radius Sebaran Anggota Cluster K-Means — {kid}
              </div>
              <table style="width:100%; border-collapse:collapse; font-size:11.5px;">
                <tr><td style="padding:2px 0;"><b>Wilayah Rayon</b></td><td>: {rname}</td></tr>
                <tr><td style="padding:2px 0;"><b>Identitas</b></td><td>: {knom} (Subcluster C{k_idx})</td></tr>
                <tr><td style="padding:2px 0;"><b>Titik Anggota</b></td><td>: <b>{n_pts:,} titik saluran</b></td></tr>
                <tr><td style="padding:2px 0;"><b>Jarak Maksimum ke Centroid</b></td><td>: {r_max:,.1f} meter</td></tr>
                <tr><td style="padding:2px 0;"><b>Radius Sebaran (Buffer +5%)</b></td><td>: <b>{r_visual:,.1f} meter</b></td></tr>
              </table>
              <div style="margin-top:6px; padding-top:4px; border-top:1px dashed #CBD5E1; font-size:10px; color:#64748B; line-height:1.35;">
                <i>*Radius menggambarkan jarak maksimum anggota cluster terhadap centroid sebagai representasi sebaran spasial cluster. Radius bukan batas rayon, bukan catchment area hidrologis, dan bukan wilayah pelayanan rumah pompa.</i>
              </div>
            </div>
            """
            folium.Circle(
                location=[float(row["latitude"]), float(row["longitude"])],
                radius=r_visual,
                color=circ_color,
                weight=circ_weight,
                opacity=0.9,
                fill=True,
                fill_color=circ_color,
                fill_opacity=circ_opacity,
                dash_array=dash_style,
                tooltip="Radius menggambarkan jarak maksimum anggota cluster terhadap centroid sebagai representasi sebaran spasial cluster. Radius bukan batas rayon, bukan catchment area hidrologis, dan bukan wilayah pelayanan rumah pompa.",
                popup=folium.Popup(circle_popup, max_width=320),
            ).add_to(fg_circles)
        fg_circles.add_to(m)

    # 3. Layer Titik Saluran Klaster K-Means (Tahap 2)
    if show_saluran_kmeans and len(sal_view) > 0:
        sal_km_view = sal_view[sal_view["kmeans_cluster"] >= 1]
        fg_sal_km = folium.FeatureGroup(name=f"Titik Saluran Klaster K-Means ({len(sal_km_view):,} titik non-noise)")
        for row in sal_km_view.itertuples(index=False):
            col = SUBCLUSTER_PALETTE[(int(row.kmeans_cluster) - 1) % len(SUBCLUSTER_PALETTE)]
            rad = 2.4
            tip = f"Subcluster {row.kandidat_id} (C{int(row.kmeans_cluster)}): {row.id_titik} ({row.kode_hierarki})"

            folium.CircleMarker(
                location=[float(row.latitude), float(row.longitude)],
                radius=rad,
                color=col,
                fill=True,
                fill_color=col,
                fill_opacity=0.68,
                weight=0.4,
                tooltip=tip,
            ).add_to(fg_sal_km)
        fg_sal_km.add_to(m)

    # 4. Layer Titik Klaster Kepadatan DBSCAN (Tahap 1 - jika K-Means tidak aktif)
    if show_saluran_dbscan and len(sal_view) > 0 and not show_saluran_kmeans:
        sal_db_view = sal_view[sal_view["dbscan_cluster"] >= 0]
        fg_sal_db = folium.FeatureGroup(name=f"Titik Klaster Kepadatan DBSCAN ({len(sal_db_view):,} titik)")
        for row in sal_db_view.itertuples(index=False):
            col = DBSCAN_CLUSTER_PALETTE[int(row.dbscan_cluster) % len(DBSCAN_CLUSTER_PALETTE)]
            rad = 2.6
            tip = f"Klaster DBSCAN C{int(row.dbscan_cluster)}: {row.id_titik} ({row.kode_hierarki})"

            folium.CircleMarker(
                location=[float(row.latitude), float(row.longitude)],
                radius=rad,
                color=col,
                fill=True,
                fill_color=col,
                fill_opacity=0.68,
                weight=0.4,
                tooltip=tip,
            ).add_to(fg_sal_db)
        fg_sal_db.add_to(m)

    # 5. Layer Titik Saluran Noise DBSCAN (Terpisah)
    if show_noise and len(noise_view) > 0:
        fg_noise = folium.FeatureGroup(name=f"Titik Saluran Noise DBSCAN ({len(noise_view)} titik)")
        for _, row in noise_view.iterrows():
            pop_n = (
                f"<div style='font-family:-apple-system,BlinkMacSystemFont,sans-serif; font-size:12px; line-height:1.45; min-width:250px;'>"
                f"  <b style='color:#334155; font-size:13px;'>Titik Saluran Noise DBSCAN</b><br>"
                f"  <b>ID Titik:</b> {row['id_titik']} ({row['kode_hierarki']})<br>"
                f"  <b>Nama Saluran:</b> {row['nama_saluran']}<br>"
                f"  <b>Rayon:</b> {row['nama_rayon']}<br>"
                f"  <b>Jarak ke Tetangga ke-4:</b> {row['k_distance_m']:.1f} m (Ambang batas ε rayon: {row['dbscan_eps_m']:.1f} m, MinPts=4)<br>"
                f"  <div style='margin-top:6px; padding-top:4px; border-top:1px dashed #CBD5E1; color:#64748B; font-size:11px;'>"
                f"    <i>Titik ini dikategorikan sebagai Noise oleh DBSCAN karena tidak memenuhi kriteria kepadatan berdasarkan parameter yang digunakan (MinPts=4). Titik Noise tidak dimasukkan ke dalam proses K-Means.</i>"
                f"  </div>"
                f"</div>"
            )
            folium.CircleMarker(
                location=[float(row["latitude"]), float(row["longitude"])],
                radius=3.8,
                color="#334155",
                fill=True,
                fill_color=NEUTRAL_NOISE_COLOR,
                fill_opacity=0.85,
                weight=1.2,
                popup=folium.Popup(pop_n, max_width=290),
                tooltip="Titik ini dikategorikan sebagai Noise oleh DBSCAN karena tidak memenuhi kriteria kepadatan berdasarkan parameter yang digunakan (MinPts=4). Titik Noise tidak dimasukkan ke dalam proses K-Means.",
            ).add_to(fg_noise)
        fg_noise.add_to(m)

    # 5. Layer Garis Jarak Geometris ke Rumah Pompa Terdekat
    if show_links and len(cen_view) > 0:
        ctx_map = {r["centroid_id"]: r for _, r in df_dev_ctx.iterrows()}
        dev_pmp_dict = {r["id_pompa"]: (float(r["latitude"]), float(r["longitude"])) for _, r in gdf_pompa_kembang.iterrows()}
        akt_pmp_dict = {r["id_pompa"]: (float(r["latitude"]), float(r["longitude"])) for _, r in gdf_pompa_aktif.iterrows()}

        fg_links = folium.FeatureGroup(name="Garis Jarak Geometris ke Pompa Terdekat")
        for _, row in cen_view.iterrows():
            cid = row["centroid_id"]
            kid = row["kandidat_id"]
            knom = row["kandidat_nomor"]
            clat, clon = float(row["latitude"]), float(row["longitude"])

            ctx = ctx_map.get(cid, {})
            is_dev_closer = bool(ctx.get("pengembangan_lebih_dekat_dari_aktif", False))

            if use_all_pumps and is_dev_closer:
                p_id = ctx.get("id_pengembangan_terdekat")
                p_nama = ctx.get("nama_pengembangan_terdekat")
                p_dist = float(ctx.get("jarak_pengembangan_terdekat_m", 0.0))
                p_dest = dev_pmp_dict.get(p_id, (clat, clon))
                line_col = "#7C3AED"  # Ungu untuk pompa pengembangan baru
                dash = "6, 5"
                p_tag = "Rencana Pengembangan (Belum Beroperasi)"
                is_cross = (ctx.get("rayon_pengembangan_terdekat") != row["nama_rayon"])
            else:
                p_id = row.get("id_pompa_aktif_terdekat")
                p_nama = row.get("nama_pompa_aktif_terdekat")
                p_dist = float(row.get("jarak_pompa_aktif_terdekat_m", 0.0))
                pid_clean = str(p_id).split(" / ")[0].strip()
                p_dest = akt_pmp_dict.get(pid_clean, (clat, clon))
                is_cross = (row.get("status_lintas_rayon") == "Lintas Rayon")
                line_col = "#D95F02" if is_cross else "#1F77B4"
                dash = "7, 6" if is_cross else None
                p_tag = "Operasional Aktif (Baseline Utama)"

            coords_latlon = [(clat, clon), p_dest]
            tip = (
                f"<b>{kid} ({knom}) → {p_nama}</b><br>"
                f"Status Pompa Acuan: <b>{p_tag}</b><br>"
                f"Jarak Geometris (Euclidean): <b>{p_dist:,.1f} m</b> ({'Lintas Rayon' if is_cross else 'Satu Rayon'})<br>"
                f"<span style='color:#64748B; font-size:11px;'>*Jarak Euclidean pada proyeksi UTM 49S.</span>"
            )
            folium.PolyLine(
                locations=coords_latlon,
                color=line_col,
                weight=2.4,
                opacity=0.88,
                dash_array=dash,
                tooltip=folium.Tooltip(tip, sticky=True),
            ).add_to(fg_links)
        fg_links.add_to(m)

    # 6. Layer 71 Rumah Pompa Operasional Aktif (Baseline Utama)
    if show_pompa_aktif and len(pmp_akt_view) > 0:
        fg_akt = folium.FeatureGroup(name="71 Rumah Pompa Aktif")
        for _, row in pmp_akt_view.iterrows():
            dup_note = (
                "<br><span style='color:#B91C1C;'><i>Catatan data sumber: koordinat identik dengan pasangan PMP-013/PMP-014.</i></span>"
                if bool(row.get("is_duplicate_coord", False))
                else ""
            )
            pop_p = (
                f"<div style='font-family:-apple-system,BlinkMacSystemFont,sans-serif; font-size:12px; line-height:1.45;'>"
                f"  <b>{row['nama_stasiun_pompa']}</b> ({row['id_pompa']})<br>"
                f"  <b>Status:</b> <span style='color:#DC2626; font-weight:700;'>Operasional Aktif (Baseline Utama)</span><br>"
                f"  <b>Rayon:</b> {row['rayon_pematusan']}<br>"
                f"  <b>Koordinat WGS84:</b> {row['latitude']:.6f}, {row['longitude']:.6f}<br>"
                f"  <b>Koordinat UTM 49S:</b> E {row['easting']:,.2f} m, N {row['northing']:,.2f} m"
                f"  {dup_note}"
                f"  <div style='margin-top:7px; text-align:center;'>"
                f"    <a href='https://www.google.com/maps/search/?api=1&query={row['latitude']:.6f},{row['longitude']:.6f}' target='_blank' style='display:inline-block; padding:4px 8px; background:#DC2626; color:white; border-radius:4px; text-decoration:none; font-size:10.5px; font-weight:600;'>📍 Buka di Google Maps & Street View ↗</a>"
                f"  </div>"
                f"  <div style='margin-top:4px; font-size:9.5px; color:#64748B; text-align:center;'>"
                f"    *Google Maps dan Street View digunakan sebagai observasi awal kondisi sekitar, bukan survei lapangan teknis."
                f"  </div>"
                f"</div>"
            )
            folium.Marker(
                location=[float(row["latitude"]), float(row["longitude"])],
                icon=_pump_div_icon(is_active=True),
                tooltip=f"Pompa Aktif: {row['nama_stasiun_pompa']} ({row['id_pompa']}) | Rayon: {row['rayon_pematusan']}",
                popup=folium.Popup(pop_p, max_width=320),
            ).add_to(fg_akt)
        fg_akt.add_to(m)

    # 7. Layer 12 Rumah Pompa Pengembangan Baru
    if show_pompa_kembang and len(pmp_dev_view) > 0:
        fg_dev = folium.FeatureGroup(name="12 Rumah Pompa Rencana")
        for _, row in pmp_dev_view.iterrows():
            pop_d = (
                f"<div style='font-family:-apple-system,BlinkMacSystemFont,sans-serif; font-size:12px; line-height:1.45;'>"
                f"  <b>{row['nama_stasiun_pompa']}</b> ({row['id_pompa']})<br>"
                f"  <b>Status:</b> <span style='color:#7C3AED; font-weight:700;'>Rencana Pengembangan (Belum Beroperasi)</span><br>"
                f"  <b>Rayon:</b> {row['rayon_pematusan']}<br>"
                f"  <b>Koordinat WGS84:</b> {row['latitude']:.6f}, {row['longitude']:.6f}<br>"
                f"  <b>Koordinat UTM 49S:</b> E {row['easting']:,.2f} m, N {row['northing']:,.2f} m<br>"
                f"  <div style='margin-top:7px; text-align:center;'>"
                f"    <a href='https://www.google.com/maps/search/?api=1&query={row['latitude']:.6f},{row['longitude']:.6f}' target='_blank' style='display:inline-block; padding:4px 8px; background:#7C3AED; color:white; border-radius:4px; text-decoration:none; font-size:10.5px; font-weight:600;'>📍 Buka di Google Maps & Street View ↗</a>"
                f"  </div>"
                f"  <div style='margin-top:4px; font-size:9.5px; color:#64748B; text-align:center;'>"
                f"    *Status pengembangan/rencana; tidak diasumsikan telah beroperasi fisik."
                f"  </div>"
                f"</div>"
            )
            folium.Marker(
                location=[float(row["latitude"]), float(row["longitude"])],
                icon=_pump_div_icon(is_active=False),
                tooltip=f"Pompa Rencana: {row['nama_stasiun_pompa']} ({row['id_pompa']}) | WGS84: {row['latitude']:.5f}, {row['longitude']:.5f}",
                popup=folium.Popup(pop_d, max_width=330),
            ).add_to(fg_dev)
        fg_dev.add_to(m)

    # 8. Layer Centroid Asli K-Means (Hasil Utama Penelitian - 31 Titik)
    if show_centroid and len(cen_view) > 0:
        ctx_map = {r["centroid_id"]: r for _, r in df_dev_ctx.iterrows()}
        fg_cen = folium.FeatureGroup(name=f"Centroid K-Means ({len(cen_view)} Titik)")
        for _, row in cen_view.iterrows():
            cid = row["centroid_id"]
            kid = row["kandidat_id"]
            knom = row["kandidat_nomor"]
            is_hl = (highlight_kandidat_id == kid)

            ctx = ctx_map.get(cid, {})
            is_dev_closer = bool(ctx.get("pengembangan_lebih_dekat_dari_aktif", False))
            if use_all_pumps and is_dev_closer:
                p_disp_name = str(ctx.get("nama_pengembangan_terdekat"))
                p_disp_rayon = str(ctx.get("rayon_pengembangan_terdekat"))
                p_disp_dist = float(ctx.get("jarak_pengembangan_terdekat_m", 0.0))
                p_disp_tag = "Rencana Pengembangan (Acuan 83 Pompa)"
            else:
                p_disp_name = str(row["nama_pompa_aktif_terdekat"])
                p_disp_rayon = str(row["rayon_pompa_aktif_terdekat"])
                p_disp_dist = float(row["jarak_pompa_aktif_terdekat_m"])
                p_disp_tag = "Operasional Aktif (Baseline Utama)"

            mikro_note = (
                f"<div style='margin-top:6px; padding:4px 6px; background:#FEF3C7; border-left:3px solid #D97706; font-size:11px; color:#92400E;'>"
                f"  <b>Catatan Klaster Mikro:</b> Subcluster ini memiliki {int(row['jumlah_titik'])} titik saluran di ujung wilayah."
                f"</div>"
                if int(row["jumlah_titik"]) <= 10
                else ""
            )
            popup_html = f"""
            <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; font-size: 12px; line-height: 1.45; color:#0F172A; min-width:280px;">
              <div style="font-size:13.5px; font-weight:700; color:#1E3A8A; border-bottom:1px solid #CBD5E1; padding-bottom:4px; margin-bottom:4px;">
                {knom} — ID: {kid}
              </div>
              <div style="font-size:11px; color:#475569; margin-bottom:6px;">
                <b>Centroid Asli K-Means</b> (Subcluster C{int(row['kmeans_cluster'])}) — <i>Hasil Utama Klasterisasi</i>
              </div>
              <table style="border-collapse:collapse; width:100%; font-size:11.5px;">
                <tr><td style="padding:2px 6px 2px 0;"><b>Wilayah Rayon</b></td><td>: {row['nama_rayon']}</td></tr>
                <tr><td style="padding:2px 6px 2px 0;"><b>Titik Anggota</b></td><td>: <b>{int(row['jumlah_titik']):,} titik saluran</b></td></tr>
                <tr><td style="padding:2px 6px 2px 0;"><b>Radius Sebaran Cluster</b></td><td>: {row['jarak_maks_ke_centroid_m']:,.1f} meter</td></tr>
                <tr><td style="padding:2px 6px 2px 0;"><b>Koordinat WGS84</b></td><td>: <code>{row['latitude']:.6f}, {row['longitude']:.6f}</code></td></tr>
                <tr><td style="padding:2px 6px 2px 0;"><b>Koordinat UTM 49S</b></td><td>: <code>E {row['easting']:,.2f} m, N {row['northing']:,.2f} m</code></td></tr>
                <tr><td style="padding:2px 6px 2px 0;"><b>Pompa Terdekat</b></td><td>: <b>{p_disp_name}</b> ({p_disp_tag})</td></tr>
                <tr><td style="padding:2px 6px 2px 0;"><b>Jarak Geometris ke Pompa</b></td><td>: <b style="color:#DC2626;">{p_disp_dist:,.1f} m</b></td></tr>
                <tr><td style="padding:2px 6px 2px 0;"><b>Relasi Rayon Pompa</b></td><td>: {row['status_lintas_rayon']}</td></tr>
              </table>
              <div style="margin-top:7px; padding-top:5px; border-top:1px dashed #CBD5E1; font-size:10.5px; color:#64748B; line-height:1.35;">
                *Titik ini merupakan pusat massa spasial data saluran (Centroid K-Means) sebagai kandidat awal dan <b>bukan</b> rekomendasi final konstruksi fisik.
              </div>
              {mikro_note}
              <div style="margin-top:8px; text-align:center;">
                <a href="https://www.google.com/maps/search/?api=1&query={row['latitude']:.6f},{row['longitude']:.6f}" target="_blank" style="display:inline-block; padding:5px 10px; background:#1D4ED8; color:white; border-radius:4px; text-decoration:none; font-size:11px; font-weight:600;">
                  📍 Buka Google Maps & Street View ↗
                </a>
              </div>
              <div style="margin-top:4px; font-size:9.5px; color:#64748B; text-align:center;">
                *Google Maps & Street View sebagai sarana observasi awal citra sekitar, tidak menggantikan survei lapangan teknis.
              </div>
            </div>
            """
            folium.Marker(
                location=[float(row["latitude"]), float(row["longitude"])],
                icon=_star_div_icon(kandidat_id=kid, is_highlighted=is_hl),
                tooltip=f"Centroid K-Means: {kid} ({knom}) — {row['nama_rayon']} | Anggota: {int(row['jumlah_titik']):,} titik",
                popup=folium.Popup(popup_html, max_width=360),
            ).add_to(fg_cen)
        fg_cen.add_to(m)

    # 9. Layer Jaringan Sungai & Badan Air (123 Poligon DSDABM)
    if show_badan_air and gdf_badan_air is not None and len(gdf_badan_air) > 0:
        fg_water = folium.FeatureGroup(name="Jaringan Sungai & Badan Air")
        for _, wrow in gdf_badan_air.iterrows():
            w_tipe = wrow["Tipe_RTH"]
            w_luas = float(wrow["Luas"])
            w_id = int(wrow["OBJECTID"])

            if w_tipe == "Sungai":
                w_fill = "#0284C7"
                w_stroke = "#0369A1"
                w_opacity = 0.35
            elif w_tipe == "Waduk dan Danau Buatan":
                w_fill = "#0D9488"
                w_stroke = "#0F766E"
                w_opacity = 0.45
            else:  # Saluran
                w_fill = "#06B6D4"
                w_stroke = "#0891B2"
                w_opacity = 0.30

            w_pop = f"""
            <div style="font-family:-apple-system,BlinkMacSystemFont,sans-serif; font-size:12px; line-height:1.45;">
              <b>Objek Badan Air: {w_tipe}</b> (ID: {w_id})<br>
              <b>Kategori Penggunaan Lahan:</b> {wrow['PL']}<br>
              <b>Luas Area:</b> {w_luas:.2f} Ha<br>
              <i style="color:#64748B; font-size:11px;">Data Badan Air Dinas DSDABM Kota Surabaya</i>
            </div>
            """
            folium.GeoJson(
                data=wrow.geometry.__geo_interface__,
                style_function=lambda _, fc=w_fill, fo=w_opacity, ec=w_stroke: {
                    "fillColor": fc,
                    "fillOpacity": fo,
                    "color": ec,
                    "weight": 1.5,
                },
                tooltip=folium.Tooltip(f"Badan Air: {w_tipe} | Luas: {w_luas:.2f} Ha", sticky=True),
                popup=folium.Popup(w_pop, max_width=280),
            ).add_to(fg_water)
        fg_water.add_to(m)

    # 10. Layer Garis Pergeseran Spasial (Vektor Penyesuaian ke Badan Air)
    if show_garis_badan_air and gdf_lines_badan_air is not None and len(gdf_lines_badan_air) > 0:
        lines_water_view = gdf_lines_badan_air if is_all else gdf_lines_badan_air[gdf_lines_badan_air["nama_rayon"] == selected_rayon]
        if len(lines_water_view) > 0:
            fg_disp = folium.FeatureGroup(name="Vektor Pergeseran ke Sempadan")
            for _, lrow in lines_water_view.iterrows():
                coords_latlon = [(pt[1], pt[0]) for pt in lrow.geometry.coords]
                is_cross = (lrow["status_lintas_rayon"] == "Lintas Rayon")
                kid = lrow.get("kandidat_id", lrow["centroid_id"])
                tip = (
                    f"<b>Vektor Pergeseran {kid} ke Sempadan Air</b><br>"
                    f"Jarak Pergeseran Efektif: <b>{lrow['jarak_pergeseran_m']:,.1f} m</b><br>"
                    f"Badan Air Terdekat: {lrow['tipe_badan_air']} ({lrow['status_lintas_rayon']})<br>"
                    f"<span style='color:#64748B; font-size:10px;'>*Pengolahan tambahan tanpa mengubah centroid asli K-Means.</span>"
                )
                folium.PolyLine(
                    locations=coords_latlon,
                    color="#DC2626" if is_cross else "#059669",
                    weight=2.4,
                    opacity=0.9,
                    dash_array="5, 5",
                    tooltip=folium.Tooltip(tip, sticky=True),
                ).add_to(fg_disp)
            fg_disp.add_to(m)

    # 11. Layer Kandidat Centroid Penyesuaian Badan Air (Hasil Pengolahan Tambahan)
    if show_centroid_snapped and gdf_snapped is not None and len(gdf_snapped) > 0:
        snapped_view = gdf_snapped if is_all else gdf_snapped[gdf_snapped["nama_rayon"] == selected_rayon]
        if len(snapped_view) > 0:
            fg_snap = folium.FeatureGroup(name=f"Centroid Penyesuaian Badan Air ({len(snapped_view)})")
            for _, srow in snapped_view.iterrows():
                kid = srow.get("kandidat_id", srow["centroid_id"])
                st_peny = srow.get("status_penyesuaian", "Terselaraskan ke Sempadan")
                is_hl = (highlight_kandidat_id == kid)

                if st_peny == "Dipertahankan di Centroid Asal":
                    header_col = "#B45309"
                    header_bg = "#FEF3C7"
                    header_border = "#FCD34D"
                    badge_title = f"⚠️ {kid}° — Dipertahankan di Centroid Asal"
                    tip_txt = f"{kid}° (Dipertahankan di Centroid Asal): Badan air terdekat >1,5 km atau lintas batas rayon"
                elif st_peny == "Langsung di Sempadan":
                    header_col = "#047857"
                    header_bg = "#ECFDF5"
                    header_border = "#6EE7B7"
                    badge_title = f"🟢 {kid}* — Langsung di Sempadan (<= 150m)"
                    tip_txt = f"{kid}* (Langsung di Sempadan): {srow.get('tipe_badan_air_terdekat', 'Badan Air')} ({srow.get('jarak_pergeseran_efektif_m', 0.0):.0f} m)"
                else:
                    header_col = "#065F46"
                    header_bg = "#F0FDF4"
                    header_border = "#A7F3D0"
                    badge_title = f"🎯 {kid}* — Kandidat Penyesuaian Sempadan Badan Air"
                    tip_txt = f"{kid}* (Terselaraskan): Geser {srow.get('jarak_pergeseran_efektif_m', 0.0):.0f} m ke {srow.get('tipe_badan_air_terdekat', 'Badan Air')}"

                pop_snap = f"""
                <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; font-size: 12px; line-height: 1.45; color:#0F172A; min-width:280px;">
                  <div style="font-size:13px; font-weight:700; color:{header_col}; background:{header_bg}; border:1px solid {header_border}; border-radius:4px; padding:4px 6px; margin-bottom:6px;">
                    {badge_title}
                  </div>
                  <div style="font-size:11px; color:#475569; margin-bottom:6px; line-height:1.35;">
                    <b>Hasil Pengolahan Tambahan:</b> Penyesuaian kontekstual terhadap sempadan badan air terdekat.
                    <br><i>{srow.get('keterangan_penyesuaian', '')}</i>
                  </div>
                  <table style="border-collapse:collapse; width:100%; font-size:11.5px;">
                    <tr><td style="padding:2px 6px 2px 0;"><b>Wilayah Rayon</b></td><td>: {srow['nama_rayon']}</td></tr>
                    <tr><td style="padding:2px 6px 2px 0;"><b>Badan Air Terdekat</b></td><td>: <b>{srow.get('tipe_badan_air_terdekat', '-')}</b> (ID: {srow.get('id_badan_air_terdekat', '-')})</td></tr>
                    <tr><td style="padding:2px 6px 2px 0;"><b>Jarak Raw ke Air</b></td><td>: {float(srow.get('jarak_ke_badan_air_terdekat_m', 0.0)):,.1f} meter</td></tr>
                    <tr><td style="padding:2px 6px 2px 0;"><b>Pergeseran Efektif</b></td><td>: <b style="color:{header_col};">{float(srow.get('jarak_pergeseran_efektif_m', 0.0)):,.1f} meter</b></td></tr>
                    <tr><td style="padding:2px 6px 2px 0;"><b>Status Rayon Air</b></td><td>: {srow.get('status_lintas_rayon_air', '-')}</td></tr>
                    <tr><td style="padding:2px 6px 2px 0;"><b>Koordinat Penyesuaian (WGS84)</b></td><td>: <code>{float(srow.get('rekomendasi_latitude', 0.0)):.6f}, {float(srow.get('rekomendasi_longitude', 0.0)):.6f}</code></td></tr>
                    <tr><td style="padding:2px 6px 2px 0;"><b>Koordinat Penyesuaian (UTM 49S)</b></td><td>: <code>E {float(srow.get('rekomendasi_easting', 0.0)):,.1f}, N {float(srow.get('rekomendasi_northing', 0.0)):,.1f}</code></td></tr>
                    <tr><td style="padding:2px 6px 2px 0;"><b>Pompa Terdekat</b></td><td>: <b>{srow.get('pompa_terdekat_dari_rekomendasi', '-')}</b></td></tr>
                    <tr><td style="padding:2px 6px 2px 0;"><b>Jarak Pompa dari Titik Ini</b></td><td>: {float(srow.get('jarak_pompa_terdekat_dari_rekomendasi_m', 0.0)):,.1f} meter</td></tr>
                  </table>
                  <div style="margin-top:7px; padding-top:5px; border-top:1px dashed #CBD5E1; font-size:10.5px; color:#64748B; line-height:1.35;">
                    <i>*Penyesuaian kontekstual terhadap badan air penerima debit pompa sebagai pengolahan tambahan tanpa mengubah hasil klasterisasi utama.</i>
                  </div>
                  <div style="margin-top:8px; text-align:center;">
                    <a href="https://www.google.com/maps/search/?api=1&query={float(srow.get('rekomendasi_latitude', 0.0)):.6f},{float(srow.get('rekomendasi_longitude', 0.0)):.6f}" target="_blank" style="display:inline-block; padding:5px 10px; background:#047857; color:white; border-radius:4px; text-decoration:none; font-size:11px; font-weight:600;">
                      📍 Buka Titik Sempadan di Google Maps ↗
                    </a>
                  </div>
                  <div style="margin-top:4px; font-size:9.5px; color:#64748B; text-align:center;">
                    *Google Maps & Street View sebagai sarana observasi awal citra sekitar, tidak menggantikan survei lapangan teknis.
                  </div>
                </div>
                """
                folium.Marker(
                    location=[float(srow["rekomendasi_latitude"]), float(srow["rekomendasi_longitude"])],
                    icon=_snapped_water_icon(kandidat_id=kid, status=st_peny, is_highlighted=is_hl),
                    tooltip=tip_txt,
                    popup=folium.Popup(pop_snap, max_width=370),
                ).add_to(fg_snap)
            fg_snap.add_to(m)

    # Pengaturan fokus zoom (Isolated Zoom ke rayon atau kandidat spesifik)
    if highlight_kandidat_id and highlight_kandidat_id in cen_view["kandidat_id"].values:
        cand_row = cen_view[cen_view["kandidat_id"] == highlight_kandidat_id].iloc[0]
        clat, clng = float(cand_row["latitude"]), float(cand_row["longitude"])
        m.fit_bounds([[clat - 0.018, clng - 0.018], [clat + 0.018, clng + 0.018]])
    else:
        target_bounds_gdf = gdf_rayon if is_all else gdf_rayon[gdf_rayon["nama_rayon"] == selected_rayon]
        minx, miny, maxx, maxy = target_bounds_gdf.total_bounds
        pad = (16, 16) if is_all else (8, 8)
        m.fit_bounds([[miny, minx], [maxy, maxx]], padding=pad)

    # Tambahkan layer control bawaan Folium di pojok kanan atas
    folium.LayerControl(position="topright", collapsed=True).add_to(m)

    # Tambahkan legenda HTML mengambang yang menyesuaikan layer yang sedang aktif
    m.get_root().html.add_child(
        folium.Element(
            _build_legend_html(
                n_cen=len(cen_view),
                n_pmp_akt=len(pmp_akt_view),
                n_pmp_dev=len(pmp_dev_view),
                n_noise=len(noise_view),
                show_rayon=show_rayon,
                show_subcluster_area=show_subcluster_area,
                show_saluran_kmeans=show_saluran_kmeans,
                show_saluran_dbscan=show_saluran_dbscan,
                show_noise=show_noise,
                show_centroid=show_centroid,
                show_links=show_links,
                show_pompa_aktif=show_pompa_aktif,
                show_pompa_kembang=show_pompa_kembang,
                show_badan_air=show_badan_air,
                show_centroid_snapped=show_centroid_snapped,
                show_garis_badan_air=show_garis_badan_air,
                use_all_pumps=use_all_pumps,
                show_dbscan_radius=show_dbscan_radius,
            )
        )
    )
    return m


@st.cache_data(show_spinner="Merender peta interaktif...")
def render_cached_map_html(
    selected_rayon: str,
    basemap: str,
    show_rayon: bool,
    show_saluran_kmeans: bool,
    show_saluran_dbscan: bool,
    show_subcluster_area: bool,
    show_noise: bool,
    show_centroid: bool,
    show_links: bool,
    show_pompa_aktif: bool,
    show_pompa_kembang: bool,
    highlight_kandidat_id: Optional[str] = None,
    show_badan_air: bool = False,
    show_centroid_snapped: bool = False,
    show_garis_badan_air: bool = False,
    use_all_pumps: bool = False,
    show_dbscan_radius: bool = False,
) -> str:
    """Menghasilkan dan meng-cache dokumen HTML peta Folium."""
    data = load_all_artifacts()
    gdf_dbscan_zones = load_dbscan_radius_zones() if show_dbscan_radius else None
    fmap = build_webgis_map(
        data=data,
        selected_rayon=selected_rayon,
        basemap=basemap,
        show_rayon=show_rayon,
        show_saluran_kmeans=show_saluran_kmeans,
        show_saluran_dbscan=show_saluran_dbscan,
        show_subcluster_area=show_subcluster_area,
        show_noise=show_noise,
        show_centroid=show_centroid,
        show_links=show_links,
        show_pompa_aktif=show_pompa_aktif,
        show_pompa_kembang=show_pompa_kembang,
        highlight_kandidat_id=highlight_kandidat_id,
        show_badan_air=show_badan_air,
        show_centroid_snapped=show_centroid_snapped,
        show_garis_badan_air=show_garis_badan_air,
        use_all_pumps=use_all_pumps,
        show_dbscan_radius=show_dbscan_radius,
        gdf_dbscan_zones=gdf_dbscan_zones,
    )
    return fmap._repr_html_()


def main() -> None:
    st.set_page_config(
        page_title="WebGIS Penentuan Lokasi Rumah Pompa Air — Kota Surabaya",
        page_icon="🗺️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Injeksi CSS Khusus untuk Tampilan Kedinasan & Akademis (Slate Navy Palette)
    st.markdown(
        """
        <style>
          .stApp {
            background-color: #FFFFFF;
            color: #0F172A;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
          }
          section[data-testid="stSidebar"] {
            background-color: #F8FAFC;
            border-right: 1px solid #E2E8F0;
          }
          div[data-testid="stMetric"] {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 12px 16px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
          }
          div[data-testid="stMetricLabel"] {
            font-size: 13px !important;
            font-weight: 700 !important;
            color: #1E293B !important;
          }
          div[data-testid="stMetricValue"] {
            font-size: 22px !important;
            font-weight: 800 !important;
            color: #0F172A !important;
          }
          div[data-testid="stMetricDelta"] {
            font-size: 12px !important;
            font-weight: 600 !important;
            color: #475569 !important;
          }
          .stCaption, div[data-testid="stCaptionContainer"] {
            color: #334155 !important;
            font-weight: 500 !important;
          }
        </style>
        """,
        unsafe_allow_html=True,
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

    # --- SECTION 1: HEADER BERSIH (HANYA JUDUL & SUBJUDUL SINGKAT) ---
    st.title("WebGIS Penentuan Lokasi Rumah Pompa Air — Kota Surabaya")
    st.caption("Visualisasi Spasial Klasterisasi DBSCAN & K-Means Saluran Drainase Kota Surabaya (UTM Zone 49S / `EPSG:32749`)")

    # Inisialisasi state layer: DEFAULT KOSONGAN PADA AWALAN
    layer_keys = [
        "show_rayon", "show_pompa_aktif", "show_pompa_kembang", "show_badan_air",
        "show_saluran_dbscan", "show_dbscan_radius", "show_saluran_kmeans", "show_noise",
        "show_centroid", "show_subcluster_area", "show_links",
        "show_centroid_snapped", "show_garis_badan_air", "use_all_pumps"
    ]
    for k in layer_keys:
        if k not in st.session_state:
            st.session_state[k] = False

    def reset_all_layers() -> None:
        """Mengosongkan seluruh layer peta ke kondisi awal."""
        for k in layer_keys:
            st.session_state[k] = False

    def activate_dbscan_layers() -> None:
        """Mengaktifkan alur visualisasi Tahap 1: DBSCAN (Kepadatan Saluran, Zona Radius ε & Noise)."""
        for k in layer_keys:
            st.session_state[k] = False
        st.session_state["show_rayon"] = True
        st.session_state["show_saluran_dbscan"] = True
        st.session_state["show_dbscan_radius"] = True
        st.session_state["show_noise"] = True

    def activate_kmeans_layers() -> None:
        """Mengaktifkan alur visualisasi Tahap 2: K-Means (Subcluster Saluran & Centroid)."""
        for k in layer_keys:
            st.session_state[k] = False
        st.session_state["show_rayon"] = True
        st.session_state["show_saluran_kmeans"] = True
        st.session_state["show_centroid"] = True

    def activate_centroid_layers() -> None:
        """Mengaktifkan alur visualisasi Tahap 3: Kandidat Centroid & Analisis Jarak Pompa."""
        for k in layer_keys:
            st.session_state[k] = False
        st.session_state["show_rayon"] = True
        st.session_state["show_pompa_aktif"] = True
        st.session_state["show_centroid"] = True
        st.session_state["show_links"] = True

    # --- SECTION 2: SIDEBAR PANEL KONTROL TERPADU (TANPA DUPLIKASI) ---
    with st.sidebar:
        st.markdown("### 🎛️ Panel Kontrol WebGIS")

        # 1. Pilih Wilayah Rayon
        rayon_options = ["Semua 7 Rayon"] + gdf_rayon["nama_rayon"].tolist()
        selected_rayon = st.selectbox(
            "Wilayah Rayon",
            rayon_options,
            index=0,
            help="Pilih 'Semua 7 Rayon' untuk seluruh kota, atau pilih 1 rayon untuk isolasi wilayah.",
        )
        is_all = (selected_rayon == "Semua 7 Rayon")

        # Tombol Preset Alur Analisis Bertahap (DBSCAN -> K-Means -> Centroid)
        st.markdown("##### ⚡ Alur Analisis Bertahap")
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.button("1️⃣ DBSCAN", on_click=activate_dbscan_layers, use_container_width=True, help="Tahap 1: Kepadatan Saluran & Noise DBSCAN")
            st.button("3️⃣ Kandidat", on_click=activate_centroid_layers, use_container_width=True, help="Tahap 3: Centroid & Analisis Jarak Pompa")
        with col_p2:
            st.button("2️⃣ K-Means", on_click=activate_kmeans_layers, use_container_width=True, help="Tahap 2: Subcluster Saluran K-Means")
            st.button("🔄 Reset Peta", on_click=reset_all_layers, use_container_width=True, help="Kosongkan seluruh layer di peta")

        st.markdown("---")
        st.markdown("### 🗺️ Pengaturan Layer Peta")

        # Pilihan Basemap Terpadu
        basemap = st.selectbox(
            "Peta Dasar (Basemap)",
            ["OpenStreetMap (Peta Jalan)", "Esri Satellite (Foto Udara)", "Esri Light Gray (Peta Bersih)"],
            index=0,
        )

        st.markdown("##### 🏙️ Batas Wilayah & Infrastruktur Eksisting")
        show_rayon = st.checkbox("⬛ Batas Rayon Pematusan", key="show_rayon")
        show_pompa_aktif = st.checkbox("🔺 71 Rumah Pompa Aktif", key="show_pompa_aktif")
        show_pompa_kembang = st.checkbox("🟪 12 Rumah Pompa Rencana", key="show_pompa_kembang")
        show_badan_air = st.checkbox("🌊 Jaringan Sungai & Badan Air", key="show_badan_air")

        if is_all:
            n_km_pts = int((df_saluran["kmeans_cluster"] >= 1).sum())
            n_noise_pts = int((df_saluran["kmeans_cluster"] == -1).sum())
        else:
            df_sal_r = df_saluran[df_saluran["nama_rayon"] == selected_rayon]
            n_km_pts = int((df_sal_r["kmeans_cluster"] >= 1).sum())
            n_noise_pts = int((df_sal_r["kmeans_cluster"] == -1).sum())

        st.markdown("##### 🔬 Tahap 1: Kepadatan Spasial DBSCAN")
        show_saluran_dbscan = st.checkbox("🟣 Titik Klaster DBSCAN (Penyaringan Kepadatan)", key="show_saluran_dbscan")
        show_dbscan_radius = st.checkbox("⭕ Radius Jangkauan Kepadatan DBSCAN (ε)", key="show_dbscan_radius")
        show_noise = st.checkbox(f"⚪ Titik Saluran Noise DBSCAN ({n_noise_pts:,} Titik)", key="show_noise")
        st.caption("ℹ️ *DBSCAN membentuk kelompok berdasarkan jangkauan radius kepadatan adaptif (ε) tiap rayon dengan MinPts=4. Titik di luar radius Core Point tidak memenuhi kriteria dan menjadi Noise.*")

        st.markdown("##### 🎯 Tahap 2: Pengelompokan K-Means")
        show_saluran_kmeans = st.checkbox(f"🔵 Titik Saluran Klaster K-Means ({n_km_pts:,} titik non-noise)", key="show_saluran_kmeans")
        show_subcluster_area = st.checkbox("⭕ Radius Sebaran Anggota Cluster K-Means", key="show_subcluster_area")
        st.caption("ℹ️ *K-Means membagi titik non-noise hasil DBSCAN ke dalam kelompok berdasarkan jarak terhadap centroid masing-masing cluster.*")

        st.markdown("##### ⭐ Tahap 3: Kandidat Centroid & Analisis Jarak")
        show_centroid = st.checkbox("⭐ Centroid K-Means (31 Titik)", key="show_centroid")
        show_links = st.checkbox("➖ Garis Jarak ke Pompa Terdekat", key="show_links", disabled=not show_centroid)

        # Opsi pengukuran jarak ke pompa rencana jika layer 12 pompa rencana dicentang
        use_all_pumps = False
        if show_pompa_kembang and show_links:
            use_all_pumps = st.checkbox(
                "Ukur jarak ke pompa rencana jika lebih dekat",
                key="use_all_pumps",
                help="Jika dicentang, garis jarak akan diarahkan ke pompa rencana terdekat apabila posisinya lebih dekat daripada pompa aktif.",
            )

        st.markdown("##### 🧩 Pengolahan Spasial Tambahan")
        show_centroid_snapped = st.checkbox("🎯 Centroid Penyesuaian Badan Air", key="show_centroid_snapped")
        show_garis_badan_air = st.checkbox("↔️ Vektor Pergeseran ke Sempadan", key="show_garis_badan_air")

        # Panduan Cepat Simbol Peta (Padat & Rapi)
        with st.expander("💡 Arti Simbol pada Peta", expanded=False):
            st.markdown(
                """
                <div style="font-size:11.5px; line-height:1.7; color:#334155;">
                  • <b style="color:#D97706;">⭐ Bintang Emas:</b> Centroid K-Means (hasil utama klasterisasi).<br>
                  • <b style="color:#059669;">🎯 Target Hijau (*):</b> Centroid terselaraskan ke sempadan badan air (&le; 1.500 m).<br>
                  • <b style="color:#D97706;">⚠️ Lingkaran Oranye (°):</b> Centroid fallback dipertahankan di posisi asal (air > 1.500 m / lintas rayon).<br>
                  • <b style="color:#059669;">↔️ Garis Putus Hijau:</b> Vektor pergeseran ke sempadan air.<br>
                  • <b style="color:#0284C7;">🌊 Poligon Biru:</b> Jaringan sungai, waduk/boezem, dan saluran terbuka.<br>
                  • <b style="color:#7C3AED;">⭕ Zona Putus DBSCAN (ε):</b> Zona radius jangkauan kepadatan Core Point DBSCAN (ε adaptif per rayon, MinPts=4).<br>
                  • <b style="color:#2563EB;">⭕ Lingkaran Putus K-Means:</b> Radius sebaran anggota cluster K-Means (r_max ke centroid).<br>
                  • <b style="color:#DC2626;">🔺 Segitiga Merah:</b> 71 Rumah pompa operasional aktif (baseline).<br>
                  • <b style="color:#7C3AED;">🟪 Kotak Ungu:</b> 12 Rumah pompa rencana pengembangan.<br>
                  • <b style="color:#2563EB;">🔵 Titik Warna:</b> Titik saluran drainase anggota cluster K-Means.<br>
                  • <b style="color:#8B5CF6;">🟣 Titik Ungu/Warna:</b> Titik saluran klaster kepadatan DBSCAN.<br>
                  • <b style="color:#64748B;">⚪ Titik Abu-abu:</b> Titik saluran noise DBSCAN (di luar cluster).<br>
                  • <b style="color:#1F77B4;">➖ Garis Biru/Ungu:</b> Jarak geometris lurus ke pompa terdekat.<br>
                  • <b style="color:#475569;">⬛ Poligon Abu:</b> Batas poligon rayon pematusan.
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.caption("💡 *Centroid merupakan titik berat spasial saluran, bukan rekomendasi konstruksi fisik final.*")

    # --- SECTION 3: KANVAS PETA INTERAKTIF FOLIUM (UTAMA) ---
    highlight_kandidat: Optional[str] = None
    if "selected_kandidat_inspect" in st.session_state and st.session_state["selected_kandidat_inspect"] != "(Semua Kandidat)":
        highlight_kandidat = st.session_state["selected_kandidat_inspect"]

    map_html = render_cached_map_html(
        selected_rayon=selected_rayon,
        basemap=basemap,
        show_rayon=show_rayon,
        show_saluran_kmeans=show_saluran_kmeans,
        show_saluran_dbscan=show_saluran_dbscan,
        show_subcluster_area=show_subcluster_area,
        show_noise=show_noise,
        show_centroid=show_centroid,
        show_links=show_links,
        show_pompa_aktif=show_pompa_aktif,
        show_pompa_kembang=show_pompa_kembang,
        highlight_kandidat_id=highlight_kandidat,
        show_badan_air=show_badan_air,
        show_centroid_snapped=show_centroid_snapped,
        show_garis_badan_air=show_garis_badan_air,
        use_all_pumps=use_all_pumps,
        show_dbscan_radius=show_dbscan_radius,
    )
    components.html(map_html, height=680, width=None)

    # --- SECTION 4: TATA LETAK 2 KOLOM (EVALUASI & DATA KANDIDAT) ---
    st.markdown("---")

    cen_filtered = gdf_centroid if is_all else gdf_centroid[gdf_centroid["nama_rayon"] == selected_rayon]
    cen_filtered = cen_filtered.sort_values("peringkat_jarak_terjauh").reset_index(drop=True)

    col_left, col_right = st.columns([0.32, 0.68], gap="large")

    # === KOLOM KIRI (32%): KARTU EVALUASI SPASIAL RAMAH AKADEMIS ===
    with col_left:
        st.markdown("### 📊 Ringkasan Evaluasi Spasial")

        if is_all:
            ev_row = df_eval_rayon[df_eval_rayon["id_rayon"] == "MEAN"].iloc[0]
            tot_db = df_dbscan_sum[df_dbscan_sum["id_rayon"] == "TOTAL"].iloc[0]
            k_val_str = "31 Titik"
            sub_k_str = "K = 4 s.d. 5 per Rayon"
            sc_val = float(ev_row["silhouette_score"])
            dbi_val = float(ev_row["davies_bouldin_index"])
            cap_k = "Total 31 kandidat centroid awal hasil clustering K-Means pada 7 rayon pematusan."
            eps_display = "144,3 m s.d. 229,8 m (Adaptif)"
            noise_display = f"{int(tot_db['jumlah_noise'])} titik ({tot_db['persen_noise']:.2f}%)"
            non_noise_display = f"{int(tot_db['jumlah_non_noise']):,} titik"
        else:
            ev_row = df_eval_rayon[df_eval_rayon["nama_rayon"] == selected_rayon].iloc[0]
            db_row = df_dbscan_sum[df_dbscan_sum["nama_rayon"] == selected_rayon].iloc[0]
            km_row = df_kmeans_sum[df_kmeans_sum["nama_rayon"] == selected_rayon].iloc[0]
            k_val = int(ev_row["k_terpilih"])
            k_val_str = f"{k_val} Titik"
            sub_k_str = f"K-Means (K = {k_val})"
            sc_val = float(ev_row["silhouette_score"])
            dbi_val = float(ev_row["davies_bouldin_index"])
            cap_k = f"Rayon {selected_rayon} terbagi menjadi {k_val} subcluster berdasarkan evaluasi Elbow WCSS."
            eps_display = f"{db_row['eps_digunakan_m']:.2f} m"
            noise_display = f"{int(db_row['jumlah_noise'])} titik ({db_row['persen_noise']:.2f}%)"
            non_noise_display = f"{int(db_row['jumlah_non_noise']):,} titik"

        # Kartu 1: Jumlah Kandidat Centroid
        st.metric(
            label="Jumlah Kandidat Centroid",
            value=k_val_str,
            delta=sub_k_str,
            delta_color="off",
            delta_arrow="off",
            help="Jumlah titik pusat massa (centroid) hasil pengelompokan K-Means pada titik saluran non-noise.",
        )
        st.caption(f"💡 *Keterangan: {cap_k}*")

        # Kartu 2: Silhouette Coefficient
        st.metric(
            label="Silhouette Coefficient (SC)",
            value=f"{sc_val:.4f}",
            delta="Kerapatan & Pemisahan Spasial",
            delta_color="off",
            delta_arrow="off",
            help="Silhouette Coefficient mengukur seberapa dekat suatu titik ke klasternya sendiri dibandingkan klaster lain (-1 s.d. +1). Rerata unweighted 7 rayon adalah 0,4627.",
        )
        st.caption("💡 *Keterangan: Mengukur kedekatan internal titik terhadap pemisahan antarklaster.*")

        # Kartu 3: Davies-Bouldin Index
        st.metric(
            label="Davies-Bouldin Index (DBI)",
            value=f"{dbi_val:.4f}",
            delta="Rasio Kesamaan Antarklaster",
            delta_color="off",
            delta_arrow="off",
            help="Davies-Bouldin Index mengukur rasio sebaran internal terhadap jarak antarpusat klaster (nilai lebih rendah lebih baik). Rerata unweighted 7 rayon adalah 0,7436.",
        )
        st.caption("💡 *Keterangan: Nilai < 1.0 menunjukkan jarak antarklaster lebih besar dari sebaran internal.*")

        # Ringkasan Teknis Parameter Wilayah
        st.markdown(
            f"""
            <div style="font-size:12px; color:#334155; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; padding:10px 12px; margin-top:12px; line-height:1.6;">
              <b style="color:#0F172A;">Ringkasan Data & Parameter Spasial:</b><br>
              • Wilayah Aktif: <b>{selected_rayon}</b><br>
              • Ambang Jarak DBSCAN (ε): <b>{eps_display}</b><br>
              • Parameter MinPts DBSCAN: <b>4</b> (Konvensi 2 × Dimensi Koordinat Spasial 2D)<br>
              • Titik Saluran Noise DBSCAN: <b>{noise_display}</b><br>
              • Titik Saluran Non-Noise (K-Means): <b>{non_noise_display}</b><br>
              • Acuan Pompa Operasional Aktif: <b>{len(gdf_pompa_aktif) if is_all else int(df_jarak_sum[df_jarak_sum['nama_rayon'] == selected_rayon]['jumlah_pompa_aktif_di_rayon'].iloc[0])} Stasiun</b>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Penjelasan Elbow Method
        with st.expander("📈 Penjelasan Pemilihan Jumlah Kelompok (Elbow Method)", expanded=False):
            if not is_all:
                km_r = df_kmeans_sum[df_kmeans_sum["nama_rayon"] == selected_rayon].iloc[0]
                st.markdown(
                    f"**Jumlah Subcluster: {int(km_r['k_digunakan'])} Kelompok Spasial**\n\n"
                    f"Data titik saluran pada **{selected_rayon}** dibagi menjadi **{int(km_r['k_digunakan'])} kelompok spasial**. "
                    "Setiap kelompok menghasilkan satu centroid kandidat awal.\n\n"
                    "**Apa itu K?**\n"
                    "K adalah jumlah kelompok pada algoritma K-Means. Jumlah kelompok dipilih secara objektif "
                    "berdasarkan **Elbow Method** dengan melihat perubahan nilai *Within-Cluster Sum of Squares* (WCSS).\n\n"
                    f"• Penurunan WCSS dari K=2: **{km_r['penurunan_wcss_dari_k2_pct']:.1f}%**\n"
                    f"• Status Diagnostik Siku: **{km_r['status_diagnostik_elbow']}**"
                )
            else:
                st.markdown(
                    "**Pemilihan K pada 7 Rayon Pematusan:**\n\n"
                    "Setiap rayon dievaluasi secara mandiri pada rentang K=2 hingga K=10. "
                    "Nilai K optimal ditentukan dari titik siku penurunan variansi WCSS.\n\n"
                    "• Rayon Benowo: K=5 | Rayon Tandes: K=4\n"
                    "• Rayon Wiyung: K=5 | Rayon Jambangan: K=5\n"
                    "• Rayon Rungkut: K=4 | Rayon Genteng: K=4\n"
                    "• Rayon Gubeng: K=4\n\n"
                    "**Total Kandidat Centroid Se-Surabaya: 31 Titik**"
                )
            elbow_fig = FIGURES_DIR / "04_elbow_method_7_rayon.png"
            if elbow_fig.exists():
                st.image(str(elbow_fig), caption="Grafik Elbow Method (K=2..10) di 7 Rayon Pematusan Kota Surabaya", use_container_width=True)

    # === KOLOM KANAN (68%): TABEL URUTAN KANDIDAT & DETAIL INSPEKTOR ===
    with col_right:
        st.markdown(f"### 📋 Daftar Kandidat Centroid Saluran (Berdasarkan Jarak Pompa) — {selected_rayon}")

        acuan_desc = "83 stasiun pompa (71 operasional aktif + 12 rencana pengembangan)" if use_all_pumps else "71 stasiun rumah pompa operasional aktif (baseline utama)"
        st.info(
            f"📌 **Analisis Jarak Geometris:** Daftar diurutkan berdasarkan jarak Euclidean terjauh dari centroid ke {acuan_desc}. "
            "Jarak dihitung menggunakan proyeksi metrik UTM Zone 49S. Hasil ini menunjukkan kedekatan geografis secara geometris dan "
            "tidak menggambarkan jangkauan pelayanan, keterhubungan jaringan drainase, ataupun kapasitas hidrologis rumah pompa.",
            icon="ℹ️",
        )

        # Penyiapan tabel kandidat
        df_penyelarasan: pd.DataFrame = data["penyelarasan"]
        snap_map = {r["kandidat_id"]: r for _, r in df_penyelarasan.iterrows()}
        ctx_map = {r["centroid_id"]: r for _, r in df_dev_ctx.iterrows()}

        calc_candidates = []
        for _, r in cen_filtered.iterrows():
            cid = r["centroid_id"]
            ctx = ctx_map.get(cid, {})
            is_dev_closer = bool(ctx.get("pengembangan_lebih_dekat_dari_aktif", False))

            if use_all_pumps and is_dev_closer:
                p_nama = str(ctx.get("nama_pengembangan_terdekat", r["nama_pompa_aktif_terdekat"]))
                p_dist = float(ctx.get("jarak_pengembangan_terdekat_m", r["jarak_pompa_aktif_terdekat_m"]))
                p_status = "Rencana Baru"
                p_wilayah = str(ctx.get("rayon_pengembangan_terdekat", r["nama_rayon"]))
                p_lintas = "Satu Rayon" if p_wilayah == r["nama_rayon"] else "Lintas Rayon"
            else:
                p_nama = str(r["nama_pompa_aktif_terdekat"])
                p_dist = float(r["jarak_pompa_aktif_terdekat_m"])
                p_status = "Aktif"
                p_lintas = str(r["status_lintas_rayon"])

            calc_candidates.append({
                "orig": r,
                "calc_dist": p_dist,
                "p_nama": p_nama,
                "p_status": p_status,
                "p_lintas": p_lintas,
            })

        # Urutkan berdasarkan jarak terjauh ke pompa terdekat
        calc_candidates.sort(key=lambda x: x["calc_dist"], reverse=True)

        table_rows = []
        for idx, item in enumerate(calc_candidates, start=1):
            r = item["orig"]
            kid = r["kandidat_id"]
            snap_info = snap_map.get(kid, {})
            st_peny = str(snap_info.get("status_penyesuaian", "-"))
            eff_shift = snap_info.get("jarak_pergeseran_efektif_m", 0.0)
            eff_shift_str = f"{eff_shift:,.1f} m" if eff_shift > 0 else "0 m (Asli)"
            tipe_air_str = str(snap_info.get("tipe_badan_air_terdekat", "-"))
            raw_dist_str = f"{float(snap_info.get('jarak_ke_badan_air_terdekat_m', 0.0)):,.1f} m"

            p_disp_label = f"{item['p_nama']} ({item['p_status']})" if use_all_pumps else item["p_nama"]

            table_rows.append({
                "Urutan Jarak di Rayon": idx,
                "Urutan Jarak Se-Kota": idx,
                "ID": r["kandidat_id"],
                "Rayon": r["nama_rayon"],
                "Kandidat": r["kandidat_nomor"],
                "Titik Anggota": f"{int(r['jumlah_titik']):,} titik",
                "Radius Sebaran Cluster (r)": f"{r['jarak_maks_ke_centroid_m']:,.0f} m",
                "Status Penyesuaian Air": st_peny,
                "Badan Air Terdekat": tipe_air_str,
                "Jarak ke Air (m)": raw_dist_str,
                "Pergeseran ke Air": eff_shift_str,
                "Pompa Terdekat": p_disp_label,
                "Jarak Geometris ke Pompa (m)": f"{item['calc_dist']:,.1f} m",
                "Relasi Rayon Pompa": item["p_lintas"],
                "Peringkat Jarak Kota": f"#{idx} dari 31" if is_all else f"#{int(r['peringkat_jarak_terjauh'])} dari 31",
            })
        df_table = pd.DataFrame(table_rows)

        if not is_all:
            cols_show = [
                "Urutan Jarak di Rayon", "ID", "Kandidat", "Titik Anggota", "Radius Sebaran Cluster (r)",
                "Status Penyesuaian Air", "Badan Air Terdekat", "Pergeseran ke Air",
                "Pompa Terdekat", "Jarak Geometris ke Pompa (m)", "Relasi Rayon Pompa", "Peringkat Jarak Kota"
            ]
        else:
            cols_show = [
                "Urutan Jarak Se-Kota", "ID", "Rayon", "Kandidat", "Titik Anggota", "Radius Sebaran Cluster (r)",
                "Status Penyesuaian Air", "Badan Air Terdekat", "Pergeseran ke Air",
                "Pompa Terdekat", "Jarak Geometris ke Pompa (m)", "Relasi Rayon Pompa"
            ]

        st.dataframe(df_table[cols_show], use_container_width=True, hide_index=True)

        # Tombol Unduh CSV & GeoJSON
        slug = "semua_7_rayon" if is_all else selected_rayon.lower().replace(" ", "_")
        csv_bytes = cen_filtered.drop(columns="geometry").to_csv(index=False).encode("utf-8")
        geojson_bytes = cen_filtered.to_json(indent=2).encode("utf-8")

        col_dl1, col_dl2, col_spacer = st.columns([1.6, 1.8, 3.2])
        col_dl1.download_button(
            label="📥 Unduh CSV",
            data=csv_bytes,
            file_name=f"kandidat_centroid_kmeans_{slug}.csv",
            mime="text/csv",
            use_container_width=True,
            help="Mengunduh tabel data kandidat centroid hasil clustering dalam format CSV.",
        )
        col_dl2.download_button(
            label="📥 Unduh GeoJSON",
            data=geojson_bytes,
            file_name=f"kandidat_centroid_kmeans_{slug}.geojson",
            mime="application/geo+json",
            use_container_width=True,
            help="Mengunduh data spasial kandidat centroid lengkap dengan atribut dan koordinat untuk GIS.",
        )

        st.markdown("---")

        # PANEL DETAIL INTERAKTIF TERSTRUKTUR PER KANDIDAT
        st.markdown("#### 🔍 Rincian Terstruktur per Kandidat Centroid")
        cand_list = ["(Semua Kandidat)"] + [f"{r['kandidat_id']} — {r['kandidat_nomor']} ({r['nama_rayon']})" for _, r in cen_filtered.iterrows()]

        selected_inspect = st.selectbox(
            "Pilih kandidat untuk melihat rincian klaster, koordinat geografis, dan status penyesuaian badan air:",
            cand_list,
            index=0,
            key="cand_inspect_selector",
        )

        if selected_inspect != "(Semua Kandidat)":
            kid_pick = selected_inspect.split(" — ")[0].strip()
            r_pick = cen_filtered[cen_filtered["kandidat_id"] == kid_pick].iloc[0]
            rname_pick = r_pick["nama_rayon"]
            ev_r_pick = df_eval_rayon[df_eval_rayon["nama_rayon"] == rname_pick].iloc[0]

            # Siapkan info pompa acuan
            dev_match = df_dev_ctx[df_dev_ctx["kandidat_id"] == kid_pick]
            is_dev_closer = False
            dev_row = {}
            if len(dev_match) > 0:
                dev_row = dev_match.iloc[0]
                is_dev_closer = bool(dev_row["pengembangan_lebih_dekat_dari_aktif"])

            if use_all_pumps and is_dev_closer:
                p_box_name = dev_row["nama_pengembangan_terdekat"]
                p_box_status = "Rencana Pengembangan Baru (12 Pompa)"
                p_box_rayon = dev_row["rayon_pengembangan_terdekat"]
                p_box_dist = dev_row["jarak_pengembangan_terdekat_m"]
                p_box_cross = "Satu Rayon" if p_box_rayon == r_pick["nama_rayon"] else "Lintas Rayon"
                p_box_extra = f"<br>• Pompa Aktif Terdekat: <b>{r_pick['nama_pompa_aktif_terdekat']}</b> ({r_pick['jarak_pompa_aktif_terdekat_m']:,.0f} m)"
            else:
                p_box_name = r_pick["nama_pompa_aktif_terdekat"]
                p_box_status = "Operasional Aktif (71 Pompa — Baseline Utama)"
                p_box_rayon = r_pick["rayon_pompa_aktif_terdekat"]
                p_box_dist = r_pick["jarak_pompa_aktif_terdekat_m"]
                p_box_cross = r_pick["status_lintas_rayon"]
                p_box_extra = ""
                if len(dev_match) > 0:
                    p_box_extra = f"<br>• Rencana Pengembangan Terdekat: {dev_row['nama_pengembangan_terdekat']} ({dev_row['jarak_pengembangan_terdekat_m']:,.0f} m)"

            snap_r = snap_map.get(kid_pick)

            # Bagian 1 & 2 dalam 2 kolom terstruktur
            col_sec1, col_sec2 = st.columns(2, gap="medium")

            with col_sec1:
                st.markdown(
                    f"""
                    <div style="background:#F8FAFC; border:1px solid #CBD5E1; border-top:3px solid #2563EB; border-radius:6px; padding:12px; font-size:12px; line-height:1.6;">
                      <div style="font-weight:700; font-size:13px; color:#1E3A8A; margin-bottom:6px; border-bottom:1px solid #E2E8F0; padding-bottom:4px;">
                        📊 1. Informasi Cluster (Hasil Utama Penelitian)
                      </div>
                      • ID Rayon / Nama: <b>{r_pick['id_rayon']} — {r_pick['nama_rayon']}</b><br>
                      • ID Kandidat Centroid: <b>{r_pick['kandidat_id']}</b> ({r_pick['kandidat_nomor']})<br>
                      • Subcluster K-Means: <b>C{int(r_pick['kmeans_cluster'])}</b> dari K={int(r_pick['k_rayon'])}<br>
                      • Jumlah Anggota Cluster: <b>{int(r_pick['jumlah_titik']):,} titik saluran</b> ({r_pick['persen_non_noise_rayon']:.2f}% dari rayon)<br>
                      • Radius Sebaran Cluster (r_max): <b>{r_pick['jarak_maks_ke_centroid_m']:,.1f} m</b> (Buffer visual: {r_pick['r_visual_m']:,.1f} m)<br>
                      • Rerata Jarak ke Titik: {r_pick['jarak_rerata_ke_centroid_m']:,.1f} m<br>
                      • Silhouette Coefficient Rayon: <b>{float(ev_r_pick['silhouette_score']):.4f}</b><br>
                      • Davies-Bouldin Index Rayon: <b>{float(ev_r_pick['davies_bouldin_index']):.4f}</b>
                      <div style="margin-top:8px; padding-top:6px; border-top:1px dashed #CBD5E1; font-size:10.5px; color:#64748B;">
                        <i>*Visualisasi radius menggambarkan sebaran spasial titik anggota cluster, bukan batas pelayanan hidrologis pompa.</i>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with col_sec2:
                st.markdown(
                    f"""
                    <div style="background:#F8FAFC; border:1px solid #CBD5E1; border-top:3px solid #D97706; border-radius:6px; padding:12px; font-size:12px; line-height:1.6;">
                      <div style="font-weight:700; font-size:13px; color:#92400E; margin-bottom:6px; border-bottom:1px solid #E2E8F0; padding-bottom:4px;">
                        🗺️ 2. Informasi Geografis & Analisis Jarak Pompa
                      </div>
                      • Koordinat Centroid (WGS84): <code>{r_pick['latitude']:.6f}, {r_pick['longitude']:.6f}</code><br>
                      • Koordinat Centroid (UTM 49S): <code>E {r_pick['easting']:,.1f} m, N {r_pick['northing']:,.1f} m</code><br>
                      • Pompa Acuan Terdekat: <b>{p_box_name}</b><br>
                      • Status Pompa Acuan: {p_box_status}<br>
                      • Rayon Pompa Acuan: {p_box_rayon} ({p_box_cross})<br>
                      • Jarak Geometris ke Pompa: <b style="color:#DC2626; font-size:13px;">{p_box_dist:,.1f} meter</b><br>
                      • Peringkat Jarak Se-Kota: <b>#{int(r_pick['peringkat_jarak_terjauh'])} dari 31 kandidat</b>
                      {p_box_extra}
                      <div style="margin-top:8px; padding-top:6px; border-top:1px dashed #CBD5E1; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:4px;">
                        <a href="https://www.google.com/maps/search/?api=1&query={r_pick['latitude']:.6f},{r_pick['longitude']:.6f}" target="_blank" style="padding:4px 9px; background:#1D4ED8; color:white; border-radius:4px; text-decoration:none; font-size:11px; font-weight:600;">📍 Buka Centroid Asli di Street View ↗</a>
                        <span style="font-size:10px; color:#64748B;">*Jarak lurus Euclidean pada proyeksi UTM 49S.</span>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Bagian 3: Komparasi Kedekatan Rumah Pompa (Centroid Asli vs Penyesuaian Badan Air)
            if snap_r is not None:
                st_p = snap_r.get("status_penyesuaian", "")
                if st_p == "Dipertahankan di Centroid Asal":
                    box_bg = "#FEF3C7"
                    box_border = "#FCD34D"
                    box_title_col = "#92400E"
                    title_icon = "⚠️"
                    status_desc = "Penyesuaian dibatalkan secara otomatis demi menjaga representasi klaster asal (badan air terdekat > 1.500 m atau melintasi batas rayon)."
                elif st_p == "Langsung di Sempadan":
                    box_bg = "#ECFDF5"
                    box_border = "#6EE7B7"
                    box_title_col = "#065F46"
                    title_icon = "🟢"
                    status_desc = "Centroid awal sudah berada sangat dekat dengan sempadan badan air (jarak <= 150 meter)."
                else:
                    box_bg = "#F0FDF4"
                    box_border = "#BBF7D0"
                    box_title_col = "#047857"
                    title_icon = "🎯"
                    status_desc = "Centroid berhasil diselaraskan ke sempadan badan air terdekat dalam toleransi representasi klaster."

                dist_orig_pump = float(r_pick["jarak_pompa_aktif_terdekat_m"])
                dist_snap_pump = float(snap_r.get("jarak_pompa_terdekat_dari_rekomendasi_m", 0.0))
                p_near_name = str(snap_r.get("pompa_terdekat_dari_rekomendasi", "-"))
                delta_pump = dist_snap_pump - dist_orig_pump

                if abs(delta_pump) < 0.5:
                    selisih_str = "Tetap (0 m)"
                elif delta_pump < 0:
                    selisih_str = f"<span style='color:#059669; font-weight:700;'>Mendekat {abs(delta_pump):,.1f} m</span>"
                else:
                    selisih_str = f"<span style='color:#D97706; font-weight:700;'>Menjauh {delta_pump:,.1f} m</span>"

                st.markdown(
                    f"""
                    <div style="margin-top:12px; background:{box_bg}; border:1px solid {box_border}; border-left:4px solid {box_title_col}; border-radius:6px; padding:12px; font-size:12px; color:#0F172A; line-height:1.6;">
                      <div style="font-weight:700; font-size:13px; color:{box_title_col}; border-bottom:1px solid rgba(0,0,0,0.1); padding-bottom:4px; margin-bottom:8px;">
                        🌊 3. Informasi Tambahan: Perbandingan Kedekatan Rumah Pompa (Centroid Asli vs Penyesuaian Badan Air)
                      </div>
                      <div style="font-size:11.5px; color:#334155; margin-bottom:8px;">
                        • Status Penyesuaian: <b>{title_icon} {st_p}</b> &mdash; <i>{status_desc}</i><br>
                        • Catatan Algoritma: <i>{snap_r.get('keterangan_penyesuaian', '-')}</i>
                      </div>
                      <table style="width:100%; border-collapse:collapse; font-size:11.5px; background:white; border:1px solid #CBD5E1; border-radius:4px; overflow:hidden;">
                        <thead>
                          <tr style="background:#F1F5F9; border-bottom:1.5px solid #CBD5E1; text-align:left;">
                            <th style="padding:6px 10px; color:#334155;">Parameter Analisis</th>
                            <th style="padding:6px 10px; color:#1E3A8A;">Centroid Asli K-Means (Hasil Utama)</th>
                            <th style="padding:6px 10px; color:#065F46;">Centroid Penyesuaian Badan Air (Tambahan)</th>
                          </tr>
                        </thead>
                        <tbody>
                          <tr style="border-bottom:1px solid #E2E8F0;">
                            <td style="padding:5px 10px; font-weight:600;">Status Posisi</td>
                            <td style="padding:5px 10px;">Titik Berat Spasial Saluran (Centroid Asli)</td>
                            <td style="padding:5px 10px;">{st_p} ({snap_r.get('tipe_badan_air_terdekat', '-')})</td>
                          </tr>
                          <tr style="border-bottom:1px solid #E2E8F0;">
                            <td style="padding:5px 10px; font-weight:600;">Koordinat WGS84</td>
                            <td style="padding:5px 10px;"><code>{r_pick['latitude']:.6f}, {r_pick['longitude']:.6f}</code></td>
                            <td style="padding:5px 10px;"><code>{float(snap_r.get('rekomendasi_latitude', 0.0)):.6f}, {float(snap_r.get('rekomendasi_longitude', 0.0)):.6f}</code></td>
                          </tr>
                          <tr style="border-bottom:1px solid #E2E8F0;">
                            <td style="padding:5px 10px; font-weight:600;">Koordinat UTM Zone 49S</td>
                            <td style="padding:5px 10px;"><code>E {r_pick['easting']:,.1f} m, N {r_pick['northing']:,.1f} m</code></td>
                            <td style="padding:5px 10px;"><code>E {float(snap_r.get('rekomendasi_easting', 0.0)):,.1f} m, N {float(snap_r.get('rekomendasi_northing', 0.0)):,.1f} m</code></td>
                          </tr>
                          <tr style="border-bottom:1px solid #E2E8F0;">
                            <td style="padding:5px 10px; font-weight:600;">Pergeseran ke Sempadan Air</td>
                            <td style="padding:5px 10px;">0 meter (Titik Asli)</td>
                            <td style="padding:5px 10px;"><b>{float(snap_r.get('jarak_pergeseran_efektif_m', 0.0)):,.1f} meter</b> (Raw: {float(snap_r.get('jarak_ke_badan_air_terdekat_m', 0.0)):,.1f} m)</td>
                          </tr>
                          <tr style="border-bottom:1px solid #E2E8F0;">
                            <td style="padding:5px 10px; font-weight:600;">Objek Badan Air Terdekat</td>
                            <td style="padding:5px 10px;">-</td>
                            <td style="padding:5px 10px;"><b>{snap_r.get('tipe_badan_air_terdekat', '-')}</b> (ID: {snap_r.get('id_badan_air_terdekat', '-')})</td>
                          </tr>
                          <tr style="border-bottom:1px solid #E2E8F0;">
                            <td style="padding:5px 10px; font-weight:600;">Rumah Pompa Aktif Terdekat</td>
                            <td style="padding:5px 10px;"><b>{r_pick['nama_pompa_aktif_terdekat']}</b></td>
                            <td style="padding:5px 10px;"><b>{p_near_name}</b></td>
                          </tr>
                          <tr style="border-bottom:1px solid #E2E8F0;">
                            <td style="padding:5px 10px; font-weight:600;">Jarak Geometris ke Pompa</td>
                            <td style="padding:5px 10px;"><b style="color:#DC2626;">{dist_orig_pump:,.1f} meter</b></td>
                            <td style="padding:5px 10px;"><b style="color:#059669;">{dist_snap_pump:,.1f} meter</b></td>
                          </tr>
                          <tr>
                            <td style="padding:5px 10px; font-weight:600;">Perubahan Kedekatan Pompa</td>
                            <td style="padding:5px 10px;">Baseline Acuan</td>
                            <td style="padding:5px 10px;">{selisih_str}</td>
                          </tr>
                        </tbody>
                      </table>
                      <div style="margin-top:10px; padding-top:6px; border-top:1px dashed rgba(0,0,0,0.12); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">
                        <span style="font-size:10.5px; color:#475569;">
                          <i>*Catatan Analisis: Jarak yang ditampilkan merupakan jarak lurus geometris Euclidean pada sistem koordinat proyeksi UTM Zone 49S (EPSG:32749). Hasil disajikan murni sebagai informasi analisis spasial kedekatan terhadap infrastruktur eksisting dan bukan penentu kelayakan teknis stasiun pompa.</i>
                        </span>
                        <a href="https://www.google.com/maps/search/?api=1&query={float(snap_r.get('rekomendasi_latitude', 0.0)):.6f},{float(snap_r.get('rekomendasi_longitude', 0.0)):.6f}" target="_blank" style="padding:4px 9px; background:#047857; color:white; border-radius:4px; text-decoration:none; font-size:11px; font-weight:600;">📍 Buka Sempadan Air di Google Maps ↗</a>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # --- DOKUMENTASI & ANALISIS PENDUKUNG LANJUTAN (EXPANDER DI BAWAH) ---
    st.markdown("---")
    with st.expander("ℹ️ Lihat Dokumentasi & Analisis Pendukung Lanjutan", expanded=False):
        subtab1, subtab2, subtab3, subtab4 = st.tabs([
            "Rekapitulasi Parameter DBSCAN & K-Means (7 Rayon)",
            "Konteks 12 Pompa Pengembangan Baru (Terpisah)",
            "Penyelarasan Sempadan Sungai & Badan Air (123 Poligon DSDABM)",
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
                "jumlah_noise": "Titik Noise DBSCAN",
                "persen_noise": "% Noise",
                "k_digunakan": "K Terpilih",
                "wcss_terpilih_1e9_m2": "WCSS (10⁹ m²)",
                "silhouette_score": "Silhouette Score",
                "kategori_silhouette": "Kategori SC",
                "davies_bouldin_index": "Davies-Bouldin Index",
                "jumlah_pompa_aktif_di_rayon": "Pompa Aktif di Rayon",
                "jarak_min_m": "Jarak Geometris Min (m)",
                "jarak_rerata_m": "Rerata Jarak Geometris (m)",
                "jarak_max_m": "Jarak Geometris Maks (m)",
            })
            st.dataframe(merged_sum_disp, use_container_width=True, hide_index=True)

            st.markdown(f"##### Rincian Silhouette Score per Subkelompok Saluran — {selected_rayon}")
            sub_eval_view = df_eval_sub if is_all else df_eval_sub[df_eval_sub["nama_rayon"] == selected_rayon]
            sub_eval_disp = sub_eval_view.rename(columns={
                "kandidat_id": "ID Kandidat",
                "centroid_id": "ID Teknis",
                "id_rayon": "ID Rayon",
                "nama_rayon": "Rayon",
                "kmeans_cluster": "Subcluster",
                "jumlah_titik": "Titik Anggota",
                "sil_mean": "Rerata Silhouette",
                "sil_median": "Median Silhouette",
                "sil_min": "Min Silhouette",
                "sil_max": "Maks Silhouette",
                "jumlah_sil_negatif": "Jumlah Sil < 0",
                "persen_sil_negatif": "% Sil < 0",
            })
            st.dataframe(sub_eval_disp, use_container_width=True, hide_index=True)

        with subtab2:
            st.markdown("##### Analisis Sekunder Terpisah: Konteks 12 Lokasi Rumah Pompa Pengembangan Baru")
            st.caption(
                "Sebanyak 12 lokasi rumah pompa berstatus `Pengembangan Baru` **tidak dicampur** ke dalam perhitungan jarak acuan utama ke 71 rumah pompa aktif. "
                "Tabel berikut disajikan untuk memberikan wawasan tambahan mengenai relasi spasial titik tengah kelompok saluran terhadap rencana pengembangan dinas."
            )
            dev_view = df_dev_ctx if is_all else df_dev_ctx[df_dev_ctx["nama_rayon"] == selected_rayon]
            dev_sorted = dev_view.sort_values("selisih_jarak_aktif_minus_kembang_m", ascending=False).reset_index(drop=True)
            dev_disp = dev_sorted.rename(columns={
                "kandidat_id": "ID Kandidat",
                "centroid_id": "ID Teknis",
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
            st.dataframe(dev_disp, use_container_width=True, hide_index=True)

        with subtab3:
            st.markdown("##### Penyelarasan Spasial Centroid K-Means ke Jaringan Sungai & Badan Air (123 Poligon DSDABM)")
            st.caption(
                "Penyesuaian centroid terhadap badan air merupakan pendekatan spasial tambahan pasca-clustering untuk "
                "memperoleh kandidat koordinat yang lebih dekat dengan objek badan air penerima debit pompa terpetakan. "
                "Centroid K-Means awal diselaraskan secara berbatas ambang jarak (*threshold-constrained*) ke sempadan badan air terdekat menggunakan proyeksi UTM Zona 49S (`EPSG:32749`). "
                "Jika jarak terlalu jauh (>1.500 m / rasio perpindahan melebihi batas / lintas batas rayon), titik **tetap dipertahankan di centroid asal** agar tidak kehilangan representasi klaster."
            )

            # Ringkasan Metrik Penyelarasan
            c_sn1, c_sn2, c_sn3, c_sn4 = st.columns(4)
            n_direct = int((df_penyelarasan["status_penyesuaian"] == "Langsung di Sempadan").sum()) if "status_penyesuaian" in df_penyelarasan.columns else 0
            n_snapped = int((df_penyelarasan["status_penyesuaian"] == "Terselaraskan ke Sempadan").sum()) if "status_penyesuaian" in df_penyelarasan.columns else 0
            n_retained = int((df_penyelarasan["status_penyesuaian"] == "Dipertahankan di Centroid Asal").sum()) if "status_penyesuaian" in df_penyelarasan.columns else 0
            adj_dists = df_penyelarasan[df_penyelarasan["is_adjusted"]]["jarak_pergeseran_efektif_m"] if "is_adjusted" in df_penyelarasan.columns else pd.Series(dtype=float)

            mean_str = f"{adj_dists.mean():.1f} m" if len(adj_dists) > 0 else "0 m"
            max_str = f"Maksimal: {adj_dists.max():.1f} m" if len(adj_dists) > 0 else "-"

            c_sn1.metric("Langsung di Sempadan", f"{n_direct} Titik", "Jarak <= 150m")
            c_sn2.metric("Terselaraskan", f"{n_snapped} Titik", "Dalam toleransi representasi")
            c_sn3.metric("Dipertahankan Asli", f"{n_retained} Titik", "Jaga representasi klaster")
            c_sn4.metric("Rerata Geser Efektif", mean_str, max_str)

            peny_view = df_penyelarasan.copy() if is_all else df_penyelarasan[df_penyelarasan["nama_rayon"] == selected_rayon].copy()
            peny_disp = peny_view.rename(columns={
                "kandidat_id": "ID",
                "nama_rayon": "Rayon",
                "kmeans_cluster": "Subcluster",
                "status_penyesuaian": "Status Penyesuaian",
                "tipe_badan_air_terdekat": "Badan Air Terdekat",
                "jarak_ke_badan_air_terdekat_m": "Jarak ke Air (Raw) (m)",
                "jarak_pergeseran_efektif_m": "Pergeseran Efektif (m)",
                "status_lintas_rayon_air": "Status Rayon Air",
                "rekomendasi_longitude": "Longitude Penyesuaian",
                "rekomendasi_latitude": "Latitude Penyesuaian",
                "jarak_pompa_terdekat_dari_rekomendasi_m": "Jarak Pompa dari Titik (m)",
            })
            cols_peny_show = [
                c for c in [
                    "ID", "Rayon", "Subcluster", "Status Penyesuaian", "Badan Air Terdekat",
                    "Jarak ke Air (Raw) (m)", "Pergeseran Efektif (m)", "Status Rayon Air",
                    "Longitude Penyesuaian", "Latitude Penyesuaian", "Jarak Pompa dari Titik (m)"
                ] if c in peny_disp.columns
            ]
            st.dataframe(peny_disp[cols_peny_show], use_container_width=True, hide_index=True)

        with subtab4:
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
                        st.image(str(path), use_container_width=True)

    # --- FOOTER: PERINGATAN & BATASAN INTERPRETASI PENELITIAN (DISCLAIMER) ---
    st.markdown("---")
    st.warning(
        "**Batasan Interpretasi Penelitian:**\n\n"
        "• WebGIS ini menampilkan visualisasi hasil klasterisasi spasial data titik saluran drainase (DBSCAN dan K-Means). "
        "Centroid klaster merupakan **kandidat awal referensi spasial**, **BUKAN** rekomendasi final lokasi pembangunan rumah pompa "
        "dan belum melalui kajian kelayakan teknis sipil, hidrologis, maupun geoteknis.\n"
        "• Visualisasi radius dan batas sebaran menggambarkan **distribusi titik anggota cluster**, bukan batas wilayah pelayanan rumah pompa, "
        "catchment area hidrologis, ataupun jangkauan aliran air.\n"
        "• Titik Noise DBSCAN adalah **titik yang tidak memenuhi kriteria kepadatan spasial** untuk masuk dalam kelompok, bukan indikator wilayah tidak terlayani atau area genangan.\n"
        "• Jarak yang ditampilkan merupakan **jarak lurus geometris (Euclidean)** pada sistem koordinat proyeksi UTM Zona 49S (`EPSG:32749`), "
        "bukan penelusuran hidraulik jaringan saluran.\n"
        "• Penyesuaian ke sempadan badan air merupakan **analisis spasial tambahan pasca-clustering** dan tidak mengubah hasil pemodelan klaster utama."
    )


if __name__ == "__main__":
    main()
