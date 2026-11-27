"""
Modul Tahap 7 — Penyelarasan Spasial Centroid K-Means ke Jaringan Sungai & Badan Air
Penelitian: Penentuan Lokasi Rumah Pompa Air Pengendali Banjir Menggunakan
Klasterisasi DBSCAN dan K-Means (Studi Kasus: Kota Surabaya)

Prinsip Metodologis Ketat (Scientific & Contextual Spatial Adjustment):
1. Centroid asli hasil K-Means TETAP dipertahankan sebagai artefak utama penelitian
   (geometric center dari titik saluran drainase).
2. Penyesuaian ke jaringan Badan_Air adalah proses sekunder/tambahan pasca-clustering
   untuk memberikan konteks hidrologis (kebutuhan receiving water body / outlet pompa).
3. Penyesuaian dibatasi oleh ambang batas jarak (threshold-constrained):
   - Jika jarak ke badan air <= 150 m: "Langsung di Sempadan" (pergeseran minimal).
   - Jika 150 m < jarak <= 1.500 m, rasio jarak / r_max <= 1.5, dan masih satu rayon:
     "Terselaraskan ke Sempadan" (penyesuaian wajar dan representatif).
   - Jika jarak > 1.500 m, rasio geser > 1.5x radius klaster, ATAU melompati batas rayon:
     "Dipertahankan di Centroid Asal" (penyesuaian dibatalkan demi menjaga representasi klaster).
4. Tidak mengklaim sebagai titik konstruksi final atau desain rinci teknis sipil, melainkan
   kandidat awal yang kontekstual terhadap jaringan badan air.
5. CRS seragam: UTM Zona 49S (EPSG:32749).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point
from shapely.ops import nearest_points


CRS_PROJECTED = "EPSG:32749"
CRS_GEOGRAPHIC = "EPSG:4326"

# Parameter Ambang Batas Penyesuaian Spasial
THRESHOLD_CLOSE_M = 150.0          # <= 150 m dianggap sudah langsung di sempadan
MAX_DISTANCE_TOLERANCE_M = 1500.0  # > 1.500 m dianggap terlalu jauh dari klaster
MAX_RATIO_RMAX = 1.5               # Rasio jarak geser terhadap radius klaster maks 1.5x


def align_centroids_to_water_bodies(
    gdf_centroids_utm: gpd.GeoDataFrame,
    gdf_water_utm: gpd.GeoDataFrame,
    gdf_pompa_aktif_utm: gpd.GeoDataFrame,
    gdf_rayon_utm: gpd.GeoDataFrame,
) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, pd.DataFrame]:
    """
    Menyelaraskan (snapping) 31 centroid K-Means ke sempadan poligon badan air terdekat
    dengan pembatasan ambang batas jarak dan status representasi klaster.

    Returns:
    - gdf_snapped: GeoDataFrame 31 titik kandidat kontekstual lengkap dengan status
    - gdf_displacement_lines: GeoDataFrame LineString garis pergeseran (hanya untuk yang bergeser)
    - df_summary: Tabel ringkasan komparasi sebelum vs sesudah penyesuaian
    """
    # Validasi CRS
    for name, gdf in [
        ("centroids", gdf_centroids_utm),
        ("water", gdf_water_utm),
        ("pompa_aktif", gdf_pompa_aktif_utm),
        ("rayon", gdf_rayon_utm),
    ]:
        if gdf.crs is None or gdf.crs.to_epsg() != 32749:
            raise ValueError(f"CRS {name} harus EPSG:32749, ditemukan: {gdf.crs}")

    snapped_records: List[Dict[str, object]] = []
    line_records: List[Dict[str, object]] = []

    pmp_xy = gdf_pompa_aktif_utm[["easting", "northing"]].to_numpy(dtype=float)

    for idx, c in gdf_centroids_utm.iterrows():
        p_orig = c.geometry
        cid = c["centroid_id"]
        rayon_name = c["nama_rayon"]
        rmax = float(c.get("jarak_maks_ke_centroid_m", 0.0))

        # 1. Hitung jarak ke seluruh 123 poligon badan air
        distances = gdf_water_utm.geometry.distance(p_orig)
        min_idx = distances.idxmin()
        raw_dist_to_water = float(distances.loc[min_idx])
        nearest_poly = gdf_water_utm.geometry.loc[min_idx]
        water_row = gdf_water_utm.loc[min_idx]

        # 2. Cari titik terdekat pada badan air (sempadan)
        p_snap = nearest_points(p_orig, nearest_poly)[1]

        # 3. Cek apakah sempadan masih berada di rayon yang sama
        snap_rayon = "Di Luar Batas"
        for _, r_row in gdf_rayon_utm.iterrows():
            if (
                r_row.geometry.contains(p_snap)
                or r_row.geometry.touches(p_snap)
                or r_row.geometry.distance(p_snap) < 5.0
            ):
                snap_rayon = r_row["nama_rayon"]
                break

        same_rayon = (snap_rayon == rayon_name)
        ratio_rmax = (raw_dist_to_water / rmax) if rmax > 0 else 0.0

        # 4. Evaluasi Kriteria Penyelarasan (Threshold-Constrained Decision)
        if raw_dist_to_water <= THRESHOLD_CLOSE_M:
            status_penyesuaian = "Langsung di Sempadan"
            is_adjusted = True
            final_geom = p_snap
            eff_shift_m = raw_dist_to_water
            keterangan = f"Centroid awal sudah sangat dekat ({raw_dist_to_water:.1f} m <= {THRESHOLD_CLOSE_M:.0f} m) dengan sempadan {water_row['Tipe_RTH']}."
        elif (
            raw_dist_to_water <= MAX_DISTANCE_TOLERANCE_M
            and ratio_rmax <= MAX_RATIO_RMAX
            and same_rayon
        ):
            status_penyesuaian = "Terselaraskan ke Sempadan"
            is_adjusted = True
            final_geom = p_snap
            eff_shift_m = raw_dist_to_water
            keterangan = (
                f"Diselaraskan sejauh {raw_dist_to_water:.1f} m ke {water_row['Tipe_RTH']} "
                f"di dalam {rayon_name} (Rasio geser/r_max: {ratio_rmax:.2f}x <= {MAX_RATIO_RMAX}x)."
            )
        else:
            status_penyesuaian = "Dipertahankan di Centroid Asal"
            is_adjusted = False
            final_geom = p_orig  # TETAP DI TITIK ASLI K-MEANS
            eff_shift_m = 0.0
            batal_reasons = []
            if raw_dist_to_water > MAX_DISTANCE_TOLERANCE_M:
                batal_reasons.append(f"jarak ke air ({raw_dist_to_water:.0f} m) > batas toleransi {MAX_DISTANCE_TOLERANCE_M:.0f} m")
            if ratio_rmax > MAX_RATIO_RMAX:
                batal_reasons.append(f"rasio geser/r_max ({ratio_rmax:.2f}x) > {MAX_RATIO_RMAX}x")
            if not same_rayon:
                batal_reasons.append(f"badan air terdekat berada di {snap_rayon} (lintas batas rayon)")
            keterangan = (
                "Penyesuaian dibatalkan demi mempertahankan representasi klaster asal: "
                + "; ".join(batal_reasons)
                + "."
            )

        # 5. Hitung jarak dari titik rekomendasi final ke pompa aktif terdekat
        final_xy = np.array([[final_geom.x, final_geom.y]])
        d_pumps = np.hypot(final_xy[:, 0:1] - pmp_xy[None, :, 0], final_xy[:, 1:2] - pmp_xy[None, :, 1])[0]
        min_pmp_idx = int(np.argmin(d_pumps))
        nearest_pmp_dist = float(d_pumps[min_pmp_idx])
        nearest_pmp = gdf_pompa_aktif_utm.loc[min_pmp_idx]

        record = dict(c)
        record.update({
            "geometry": final_geom,
            "status_penyesuaian": status_penyesuaian,
            "is_adjusted": is_adjusted,
            "keterangan_penyesuaian": keterangan,
            "orig_easting": round(p_orig.x, 2),
            "orig_northing": round(p_orig.y, 2),
            "orig_longitude": c.get("longitude", None),
            "orig_latitude": c.get("latitude", None),
            "rekomendasi_easting": round(final_geom.x, 2),
            "rekomendasi_northing": round(final_geom.y, 2),
            "jarak_ke_badan_air_terdekat_m": round(raw_dist_to_water, 2),
            "jarak_pergeseran_efektif_m": round(eff_shift_m, 2),
            "rasio_geser_ke_rmax": round(ratio_rmax, 2),
            "tipe_badan_air_terdekat": water_row["Tipe_RTH"],
            "id_badan_air_terdekat": int(water_row["OBJECTID"]),
            "luas_badan_air_ha": round(float(water_row["Luas"]), 2),
            "rayon_badan_air": snap_rayon,
            "status_lintas_rayon_air": "Satu Rayon" if same_rayon else "Lintas Rayon",
            "pompa_terdekat_dari_rekomendasi": nearest_pmp["nama_stasiun_pompa"],
            "jarak_pompa_terdekat_dari_rekomendasi_m": round(nearest_pmp_dist, 2),
        })
        snapped_records.append(record)

        # Hanya buat garis displacement jika titik memang mengalami pergeseran efektif
        if is_adjusted and eff_shift_m > 0:
            line_records.append({
                "centroid_id": cid,
                "nama_rayon": rayon_name,
                "kmeans_cluster": c.get("kmeans_cluster", None),
                "status_penyesuaian": status_penyesuaian,
                "jarak_pergeseran_m": round(eff_shift_m, 2),
                "tipe_badan_air": water_row["Tipe_RTH"],
                "status_lintas_rayon": "Satu Rayon" if same_rayon else "Lintas Rayon",
                "geometry": LineString([p_orig, p_snap]),
            })

    gdf_snapped = gpd.GeoDataFrame(snapped_records, crs=CRS_PROJECTED)
    gdf_lines = gpd.GeoDataFrame(line_records, crs=CRS_PROJECTED) if line_records else gpd.GeoDataFrame(columns=["centroid_id", "geometry"], crs=CRS_PROJECTED)

    # Tambahkan koordinat WGS84 untuk titik rekomendasi final
    gdf_snapped_wgs84 = gdf_snapped.to_crs(CRS_GEOGRAPHIC)
    gdf_snapped["rekomendasi_longitude"] = gdf_snapped_wgs84.geometry.x.round(6)
    gdf_snapped["rekomendasi_latitude"] = gdf_snapped_wgs84.geometry.y.round(6)

    # Ringkasan tabel
    df_summary = gdf_snapped[[
        "centroid_id",
        "nama_rayon",
        "kmeans_cluster",
        "status_penyesuaian",
        "is_adjusted",
        "orig_easting",
        "orig_northing",
        "rekomendasi_easting",
        "rekomendasi_northing",
        "rekomendasi_longitude",
        "rekomendasi_latitude",
        "jarak_ke_badan_air_terdekat_m",
        "jarak_pergeseran_efektif_m",
        "rasio_geser_ke_rmax",
        "tipe_badan_air_terdekat",
        "id_badan_air_terdekat",
        "status_lintas_rayon_air",
        "keterangan_penyesuaian",
        "pompa_terdekat_dari_rekomendasi",
        "jarak_pompa_terdekat_dari_rekomendasi_m",
    ]].copy()

    return gdf_snapped, gdf_lines, df_summary


def export_water_alignment_artifacts(
    gdf_snapped_utm: gpd.GeoDataFrame,
    gdf_lines_utm: gpd.GeoDataFrame,
    gdf_water_utm: gpd.GeoDataFrame,
    df_summary: pd.DataFrame,
    geojson_dir: Path,
    tables_dir: Path,
) -> None:
    """Mengekspor GeoJSON (WGS84) dan CSV hasil analisis penyesuaian badan air."""
    geojson_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. GeoJSON Titik Rekomendasi Sempadan Air (WGS84)
    gdf_snapped_wgs = gdf_snapped_utm.to_crs(CRS_GEOGRAPHIC)
    gdf_snapped_wgs.to_file(
        geojson_dir / "31_centroid_diselaraskan_badan_air.geojson",
        driver="GeoJSON",
    )

    # 2. GeoJSON Garis Pergeseran Spasial (WGS84)
    if len(gdf_lines_utm) > 0:
        gdf_lines_wgs = gdf_lines_utm.to_crs(CRS_GEOGRAPHIC)
        gdf_lines_wgs.to_file(
            geojson_dir / "31_garis_pergeseran_badan_air.geojson",
            driver="GeoJSON",
        )

    # 3. GeoJSON Poligon Badan Air Surabaya (WGS84)
    gdf_water_wgs = gdf_water_utm.to_crs(CRS_GEOGRAPHIC)
    gdf_water_wgs.to_file(
        geojson_dir / "badan_air_surabaya.geojson",
        driver="GeoJSON",
    )

    # 4. Tabel CSV Komparasi Penyesuaian
    df_summary.to_csv(
        tables_dir / "07_penyelarasan_centroid_badan_air.csv",
        index=False,
    )
    print("Semua artefak penyesuaian badan air berhasil diperbarui dan diekspor!")
