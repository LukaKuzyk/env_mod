"""
Task 3: Visualization of Selected Sites and Shortest Paths Between Them

This script:
1. Loads the selected sites from sites_with_selection_flag.csv
2. Creates an interactive map with folium showing selected and non-selected sites
3. Computes shortest paths between selected sites using OSM road network and Dijkstra algorithm
4. Adds the paths to the map for visualization
"""

import pandas as pd
import folium
import osmnx as ox
import networkx as nx
from shapely.geometry import Point
from sklearn.cluster import KMeans

# --- 1. Load data ---
df = pd.read_csv("sites_with_selection_flag.csv")
selected = df[df["selected"] == 1]
non_selected = df[df["selected"] == 0]

print(f"Total sites: {len(df)}, Selected: {len(selected)}")

# --- Clustering selected sites ---
n_clusters = 3  # number of clusters/hubs
coords = selected[['lon', 'lat']].values
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
selected = selected.copy()  # to avoid modifying original
selected['cluster'] = kmeans.fit_predict(coords)

# Compute centroids as hubs
centroids = kmeans.cluster_centers_
hubs = []
for i, centroid in enumerate(centroids):
    hubs.append({'lon': centroid[0], 'lat': centroid[1], 'cluster': i})
hubs_df = pd.DataFrame(hubs)

print(f"Clustered into {n_clusters} groups:")
for cluster in range(n_clusters):
    sites_in_cluster = selected[selected['cluster'] == cluster]
    print(f"  Cluster {cluster}: {len(sites_in_cluster)} sites")

# --- 2. Create interactive map ---
# Center on the mean of selected sites
center_lat = selected["lat"].mean()
center_lon = selected["lon"].mean()
m = folium.Map(location=[center_lat, center_lon], zoom_start=10)

# Colors for clusters
cluster_colors = ['red', 'blue', 'green', 'purple', 'orange']

# Add selected sites (colored by cluster)
for _, row in selected.iterrows():
    color = cluster_colors[row['cluster'] % len(cluster_colors)]
    folium.Marker(
        location=[row["lat"], row["lon"]],
        popup=f"ID: {row['site_id']}<br>Cluster: {row['cluster']}<br>Area: {row['area_ha']} ha<br>Dist to road: {row['dist_infra_km']:.2f} km<br>PV: {row['pv_avg']:.2f}<br>Suitability: {row['suitability_avg']:.2f}",
        icon=folium.Icon(color=color, icon="sun")
    ).add_to(m)

# Add hubs (centroids)
for _, hub in hubs_df.iterrows():
    color = cluster_colors[int(hub['cluster']) % len(cluster_colors)]
    folium.Marker(
        location=[hub["lat"], hub["lon"]],
        popup=f"Hub for Cluster {int(hub['cluster'])}",
        icon=folium.Icon(color=color, icon="home")
    ).add_to(m)

# Add non-selected sites (gray markers, optional for context)
for _, row in non_selected.iterrows():
    folium.Marker(
        location=[row["lat"], row["lon"]],
        popup=f"ID: {row['site_id']} (Not selected)<br>Area: {row['area_ha']} ha<br>Dist to road: {row['dist_infra_km']:.2f} km",
        icon=folium.Icon(color="gray", icon="circle")
    ).add_to(m)

# --- 3. Compute shortest paths between selected sites ---
# Download road network by composing graphs around each selected site
print("Downloading road network around each selected site...")
G = None
for idx, row in selected.iterrows():
    print(f"Downloading graph for site {row['site_id']}...")
    g = ox.graph_from_point((row["lat"], row["lon"]), dist=10000, network_type="drive", simplify=True)  # 10km radius
    if G is None:
        G = g
    else:
        G = nx.compose(G, g)  # compose graphs

# Get node coordinates for mapping
nodes_gdf = ox.graph_to_gdfs(G, nodes=True, edges=False)

# Find nearest nodes for each selected site
site_nodes = []
for _, row in selected.iterrows():
    nearest_node = ox.distance.nearest_nodes(G, row["lon"], row["lat"])
    site_nodes.append(nearest_node)

print(f"Site nodes: {site_nodes}")

# Find nearest nodes for hubs
hub_nodes = []
for _, hub in hubs_df.iterrows():
    nearest_node = ox.distance.nearest_nodes(G, hub["lon"], hub["lat"])
    hub_nodes.append(nearest_node)

print(f"Hub nodes: {hub_nodes}")

# Compute shortest paths from each site to its cluster hub
paths_info = {}
cluster_colors = ['red', 'blue', 'green', 'purple', 'orange']

for i, (idx, row) in enumerate(selected.iterrows()):
    site_id = row['site_id']
    cluster = row['cluster']
    site_node = site_nodes[i]
    hub_node = hub_nodes[cluster]
    try:
        # Dijkstra shortest path
        path_nodes = nx.shortest_path(G, site_node, hub_node, weight="length")
        path_length = nx.shortest_path_length(G, site_node, hub_node, weight="length") / 1000  # km

        # Get coordinates for the path
        path_coords = [(nodes_gdf.loc[node, 'y'], nodes_gdf.loc[node, 'x']) for node in path_nodes]

        paths_info[site_id] = {
            "path_nodes": path_nodes,
            "path_coords": path_coords,
            "length_km": path_length,
            "cluster": cluster
        }

        # Add path to map
        color = cluster_colors[cluster % len(cluster_colors)]
        folium.PolyLine(
            locations=path_coords,
            color=color,
            weight=3,
            opacity=0.7,
            popup=f"Path from {site_id} to Hub {cluster}<br>Length: {path_length:.2f} km"
        ).add_to(m)

        print(f"Path {site_id} to Hub {cluster}: {path_length:.2f} km")

    except nx.NetworkXNoPath:
        print(f"No path found from {site_id} to Hub {cluster}")
        continue

# --- 4. Save the map ---
m.save("selected_sites_and_paths_map.html")
print("Map saved as selected_sites_and_paths_map.html")

# Optional: Print summary of paths
print("\nPaths summary:")
for site_id, info in paths_info.items():
    print(f"{site_id} to Hub {info['cluster']}: {info['length_km']:.2f} km")

print("Done!")