"""
Task 3: Visualization of Selected Sites and Shortest Paths Between Them

This script:
1. Loads the selected sites from sites_with_selection_flag.csv
2. Creates an interactive map with folium showing selected and non-selected sites
3. Computes shortest paths between selected sites using OSM road network and Dijkstra algorithm
4. Adds the paths to the map for visualization
"""
import datetime

import pandas as pd
import folium
import osmnx as ox
import networkx as nx
from shapely.geometry import Point
from sklearn.cluster import KMeans
from sympy import false

# --- 1. Load data ---
df = pd.read_csv("sites_with_selection_flag.csv")
df.columns = df.columns.str.strip()  # remove trailing spaces in column names
selected = df[df["selected"] == 1]
non_selected = df[df["selected"] == 0]

print(f"Total sites: {len(df)}, Selected: {len(selected)}")

# --- Clustering selected sites ---
n_clusters = 2  # number of clusters/hubs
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
m = folium.Map(location=[center_lat, center_lon], zoom_start=10, tiles='cartodbpositron')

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
    print(datetime.datetime.now(), f"Downloading graph for site {row['site_id']}...")
    g = ox.graph_from_point((row["lat"], row["lon"]), dist=25000, network_type="all", simplify=True)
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

# Compute all pairs shortest paths for optimization
all_paths_info = {}
for i in range(len(site_nodes)):
    for j in range(i+1, len(site_nodes)):
        node1 = site_nodes[i]
        node2 = site_nodes[j]
        try:
            path_nodes = nx.shortest_path(G, node1, node2, weight="length")
            path_length = nx.shortest_path_length(G, node1, node2, weight="length") / 1000
            all_paths_info[(i, j)] = {
                "length_km": path_length,
                "site_ids": (selected.iloc[i]["site_id"], selected.iloc[j]["site_id"])
            }
            print(f"All pairs: {selected.iloc[i]['site_id']} - {selected.iloc[j]['site_id']}: {path_length:.2f} km")
        except nx.NetworkXNoPath:
            all_paths_info[(i, j)] = {"length_km": float('inf')}

# --- Optimize hub locations within clusters ---
# Build distance matrix from all_paths_info
dist_matrix = {}
for key, info in all_paths_info.items():
    if 'site_ids' in info:
        i, j = key
        dist = info['length_km']
        site_i = info['site_ids'][0]
        site_j = info['site_ids'][1]
        dist_matrix[(site_i, site_j)] = dist
        dist_matrix[(site_j, site_i)] = dist

# For each cluster, find the site that minimizes sum of distances to others
optimized_hubs = {}
for cluster in range(n_clusters):
    sites_in_cluster = selected[selected['cluster'] == cluster]
    site_ids_in_cluster = sites_in_cluster['site_id'].tolist()
    if len(site_ids_in_cluster) == 1:
        optimized_hubs[cluster] = site_ids_in_cluster[0]
        continue
    min_sum = float('inf')
    best_hub = None
    for hub_candidate in site_ids_in_cluster:
        total_dist = 0
        for site in site_ids_in_cluster:
            if site != hub_candidate:
                total_dist += dist_matrix.get((hub_candidate, site), float('inf'))
        if total_dist < min_sum:
            min_sum = total_dist
            best_hub = hub_candidate
    if best_hub is None:
        best_hub = site_ids_in_cluster[0]  # fallback to first site
        min_sum = float('inf')
    optimized_hubs[cluster] = best_hub
    print(f"  Optimized hub for cluster {cluster}: {best_hub} (total dist: {min_sum:.2f} km)")

# Use centroids as hubs, but place them on the nearest roads for accessibility
hubs_df = pd.DataFrame()
hub_nodes = []
for i, centroid in enumerate(centroids):
    nearest_node = ox.distance.nearest_nodes(G, centroid[0], centroid[1])  # lon, lat
    # Use coordinates of the nearest road node for hub location
    hub_lat = nodes_gdf.loc[nearest_node, 'y']
    hub_lon = nodes_gdf.loc[nearest_node, 'x']
    hubs_df = pd.concat([hubs_df, pd.DataFrame([{
        'lon': hub_lon,
        'lat': hub_lat,
        'cluster': i,
        'site_id': f'Centroid_{i}'  # label as centroid
    }])], ignore_index=True)
    hub_nodes.append(nearest_node)

# Find nearest nodes for optimized hubs
hub_nodes = []
for _, hub in hubs_df.iterrows():
    nearest_node = ox.distance.nearest_nodes(G, hub["lon"], hub["lat"])
    hub_nodes.append(nearest_node)

print(f"Optimized Hub nodes: {hub_nodes}")

# Compute shortest paths from each site to its optimized cluster hub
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