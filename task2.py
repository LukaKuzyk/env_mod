"""
Новый вариант ЧАСТИ 1:
для каждой площадки отдельно берём дороги OSM в радиусе dist_m
и считаем расстояние до ближайшей дороги.

Результат: sites_with_distance.csv с колонкой dist_infra_km.
"""

import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import osmnx as ox

# --- 0. Настройки OSMNX (по желанию) ---
# лог в консоль, кэш — чтобы повторные запросы использовали локальный cache
ox.settings.log_console = True
ox.settings.use_cache = True

# --- 1. Загружаем исходные площадки ---

INPUT_SITES_CSV = "sites_average_selected.csv"
df_sites = pd.read_csv(INPUT_SITES_CSV)

print("Прочитано площадок:", len(df_sites))
print(df_sites.head())

required_cols = ["site_id", "lon", "lat"]
missing = [c for c in required_cols if c not in df_sites.columns]
if missing:
    raise ValueError(f"В CSV не хватает колонок: {missing}")

# будем хранить расстояния сюда
dist_km_list = []

# радиус вокруг площадки, внутри которого ищем дороги (метры)
DIST_M = 5000  # 3 км — достаточно, и по площади укладывается в лимиты Overpass

# CRS для расчёта расстояний (в метрах)
TARGET_CRS = "EPSG:3857"

for idx, row in df_sites.iterrows():
    site_id = row["site_id"]
    lat = row["lat"]
    lon = row["lon"]

    print(f"\n=== Обрабатываем площадку {site_id} (lat={lat}, lon={lon}) ===")

    # 1) качаем граф дорог вокруг точки (3 км радиус)
    try:
        G = ox.graph_from_point(
            (lat, lon),
            dist=DIST_M,
            network_type="drive"  # автомобильные дороги
        )
    except Exception as e:
        print(f"  Ошибка при запросе OSM для {site_id}: {e}")
        dist_km_list.append(None)
        continue

    # 2) рёбра графа -> GeoDataFrame
    gdf_edges = ox.graph_to_gdfs(G, nodes=False, edges=True)

    if gdf_edges.empty:
        print(f"  Для {site_id} не найдено ни одной дороги в радиусе {DIST_M} м.")
        dist_km_list.append(None)
        continue

    # 3) Проецируем площадку и дороги в метры
    gdf_site = gpd.GeoDataFrame(
        {"site_id": [site_id]},
        geometry=[Point(lon, lat)],
        crs="EPSG:4326"
    ).to_crs(TARGET_CRS)

    gdf_edges_proj = gdf_edges.to_crs(TARGET_CRS)

    # 4) Объединяем все дорожные линии в один объект (unary_union)
    roads_union = gdf_edges_proj.geometry.unary_union

    # 5) Считаем расстояние от площадки до объединённой геометрии
    dist_m = gdf_site.geometry.distance(roads_union).iloc[0]
    dist_km = dist_m / 1000.0

    print(f"  Расстояние до ближайшей дороги: {dist_km:.3f} км")
    dist_km_list.append(dist_km)

# --- 2. Добавляем колонку dist_infra_km и сохраняем ---

df_sites["dist_infra_km"] = dist_km_list

OUTPUT_SITES_WITH_DIST_CSV = "sites_with_distance.csv"
df_sites.to_csv(OUTPUT_SITES_WITH_DIST_CSV, index=False)

print(f"\nГотово. Обновлённый файл сохранён как: {OUTPUT_SITES_WITH_DIST_CSV}")
