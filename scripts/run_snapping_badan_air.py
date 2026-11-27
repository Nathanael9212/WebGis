import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import geopandas as gpd
from src.snapping_badan_air import align_centroids_to_water_bodies, export_water_alignment_artifacts

WATER_SHP = BASE_DIR / "Badan Air" / "Badan_Air.shp"
CENTROID_GEOJSON = BASE_DIR / "outputs" / "geojson" / "31_centroid_kandidat_jarak.geojson"
POMPA_GEOJSON = BASE_DIR / "outputs" / "geojson" / "71_rumah_pompa_aktif.geojson"
RAYON_GEOJSON = BASE_DIR / "outputs" / "geojson" / "7_rayon_pematusan_ringkasan.geojson"

GEOJSON_OUT = BASE_DIR / "outputs" / "geojson"
TABLES_OUT = BASE_DIR / "outputs" / "tables"

def main():
    print("Memuat data spasial...")
    gdf_water = gpd.read_file(WATER_SHP)
    gdf_centroids = gpd.read_file(CENTROID_GEOJSON).to_crs("EPSG:32749")
    gdf_pompa = gpd.read_file(POMPA_GEOJSON).to_crs("EPSG:32749")
    gdf_rayon = gpd.read_file(RAYON_GEOJSON).to_crs("EPSG:32749")

    print(f"Centroids: {len(gdf_centroids)} titik")
    print(f"Badan Air: {len(gdf_water)} poligon")

    gdf_snapped, gdf_lines, df_summary = align_centroids_to_water_bodies(
        gdf_centroids_utm=gdf_centroids,
        gdf_water_utm=gdf_water,
        gdf_pompa_aktif_utm=gdf_pompa,
        gdf_rayon_utm=gdf_rayon,
    )

    print("\n--- RINGKASAN STATUS PENYESUAIAN SPASIAL ---")
    print(df_summary["status_penyesuaian"].value_counts())

    print("\n--- STATISTIK JARAK KE BADAN AIR TERDEKAT (RAW) ---")
    raw_dist = df_summary["jarak_ke_badan_air_terdekat_m"]
    print(f"Jarak Terdekat : {raw_dist.min():.2f} m")
    print(f"Jarak Rerata   : {raw_dist.mean():.2f} m")
    print(f"Jarak Median   : {raw_dist.median():.2f} m")
    print(f"Jarak Terjauh  : {raw_dist.max():.2f} m")

    print("\n--- STATISTIK PERGESERAN EFEKTIF (BAGI YANG DISESUAIKAN) ---")
    adj_series = df_summary[df_summary["is_adjusted"]]["jarak_pergeseran_efektif_m"]
    print(f"Jumlah Titik Disesuaikan : {len(adj_series)} titik")
    print(f"Pergeseran Efektif Min   : {adj_series.min():.2f} m")
    print(f"Pergeseran Efektif Rerata: {adj_series.mean():.2f} m")
    print(f"Pergeseran Efektif Maks  : {adj_series.max():.2f} m")

    export_water_alignment_artifacts(
        gdf_snapped_utm=gdf_snapped,
        gdf_lines_utm=gdf_lines,
        gdf_water_utm=gdf_water,
        df_summary=df_summary,
        geojson_dir=GEOJSON_OUT,
        tables_dir=TABLES_OUT,
    )

if __name__ == "__main__":
    main()
