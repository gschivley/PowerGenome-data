#!/usr/bin/env python3
"""
Cluster ReEDS regions based on transmission capacity.

This script uses spectral and hierarchical clustering to group regions,
respecting regional group constraints from a hierarchy file.
"""

import argparse
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import yaml
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import SpectralClustering

try:
    import geopandas as gpd  # noqa: F401
    import matplotlib.pyplot as plt  # noqa: F401

    HAS_GEO = True
except ImportError:
    HAS_GEO = False


def load_and_validate_data(
    hierarchy_file: str, transmission_file: str, zone_set: str = "z134"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate hierarchy and transmission files."""
    try:
        hierarchy = pd.read_csv(hierarchy_file)
        transmission = pd.read_csv(transmission_file)
    except FileNotFoundError as e:
        print(f"Error: File not found: {e}", file=sys.stderr)
        sys.exit(1)
    except pd.errors.ParserError as e:
        print(f"Error: Failed to parse CSV file: {e}", file=sys.stderr)
        sys.exit(1)

    if "zone_set" in transmission:
        transmission = transmission.loc[transmission["zone_set"] == zone_set].copy()
        if transmission.empty:
            sys.exit(f"Error: No transmission rows found for zone set {zone_set!r}")
    elif zone_set != "z134":
        sys.exit(
            f"Error: Cannot select {zone_set!r} from a transmission file without zone_set"
        )

    if "zone_set" in hierarchy:
        # Multi-resolution catalog such as data/reeds_zone_geography.csv.
        hierarchy = hierarchy.loc[hierarchy["zone_set"] == zone_set].copy()
        if hierarchy.empty:
            sys.exit(f"Error: No hierarchy rows found for zone set {zone_set!r}")
        hierarchy = hierarchy.rename(columns={"region": "ba"})
    elif zone_set != "z134" and "ba" not in hierarchy and "r" in hierarchy:
        hierarchy = hierarchy.rename(columns={"r": "ba"})

    return hierarchy, transmission


def filter_transmission_to_hierarchy(
    transmission: pd.DataFrame, hierarchy_bas: Set[str]
) -> pd.DataFrame:
    """Keep only transmission rows where both endpoints are in the hierarchy list."""
    mask = transmission["region_from"].isin(hierarchy_bas) & transmission[
        "region_to"
    ].isin(hierarchy_bas)
    filtered = transmission.loc[mask].copy()
    return filtered


def validate_columns(
    hierarchy: pd.DataFrame,
    transmission: pd.DataFrame,
    grouping_column: str,
) -> None:
    """Validate that required columns exist."""
    if grouping_column not in hierarchy.columns:
        print(
            f"Error: Column '{grouping_column}' not found in hierarchy. "
            f"Available columns: {', '.join(hierarchy.columns)}",
            file=sys.stderr,
        )
        sys.exit(1)

    required_transmission_cols = {"region_from", "region_to", "firm_ttc_mw"}
    missing_cols = required_transmission_cols - set(transmission.columns)
    if missing_cols:
        print(
            f"Error: Missing columns in transmission file: {missing_cols}",
            file=sys.stderr,
        )
        sys.exit(1)


def validate_bas(hierarchy: pd.DataFrame, transmission: pd.DataFrame) -> None:
    """Validate that all BAs in transmission file exist in hierarchy."""
    hierarchy_bas = set(hierarchy["ba"].unique())
    transmission_bas = set(
        pd.concat([transmission["region_from"], transmission["region_to"]]).unique()
    )

    missing_bas = transmission_bas - hierarchy_bas
    if missing_bas:
        print(
            f"Warning: {len(missing_bas)} BAs in transmission file "
            f"not found in hierarchy: {sorted(missing_bas)[:10]}...",
            file=sys.stderr,
        )


def build_transmission_graph(transmission: pd.DataFrame) -> nx.Graph:
    """Build undirected weighted graph from transmission data."""
    G = nx.Graph()

    for _, row in transmission.iterrows():
        p1, p2 = row["region_from"], row["region_to"]
        capacity = row["firm_ttc_mw"]

        if G.has_edge(p1, p2):
            G[p1][p2]["weight"] += capacity
        else:
            G.add_edge(p1, p2, weight=capacity)

    return G


def get_regional_groups(
    hierarchy: pd.DataFrame, grouping_column: str, graph: nx.Graph
) -> Dict[str, Set[str]]:
    """Map regional groups to their BAs from the graph."""
    groups = {}
    ba_to_group = dict(zip(hierarchy["ba"], hierarchy[grouping_column]))

    for ba in graph.nodes():
        if ba in ba_to_group:
            group = ba_to_group[ba]
            if group not in groups:
                groups[group] = set()
            groups[group].add(ba)

    return groups


def filter_to_included_groups(
    graph: nx.Graph,
    hierarchy: pd.DataFrame,
    grouping_column: str,
    include_groups: List[str],
    verbose: bool = False,
) -> Tuple[nx.Graph, Dict[str, Set[str]]]:
    """Filter the graph to only include BAs from specified regional groups.

    Parameters
    ----------
    graph : nx.Graph
        Original BA connectivity graph
    hierarchy : pd.DataFrame
        Hierarchy data containing BA and group information
    grouping_column : str
        Column name for regional groups
    include_groups : List[str]
        List of group names to include
    verbose : bool
        Whether to print verbose output

    Returns
    -------
    tuple
        Filtered graph and regional groups mapping
    """
    ba_to_group = dict(zip(hierarchy["ba"], hierarchy[grouping_column]))

    # Find BAs in included groups
    included_bas = set()
    for ba, group in ba_to_group.items():
        if group in include_groups:
            included_bas.add(ba)

    # Find excluded BAs
    all_bas = set(graph.nodes())
    excluded_bas = all_bas - included_bas

    if excluded_bas:
        print(
            f"Filtering to {len(include_groups)} regional group(s): {', '.join(sorted(include_groups))}",
            file=sys.stderr,
        )
        print(
            f"Excluding {len(excluded_bas)} BA(s) from other groups",
            file=sys.stderr,
        )
        if verbose:
            excluded_by_group = {}
            for ba in excluded_bas:
                group = ba_to_group.get(ba, "unknown")
                if group not in excluded_by_group:
                    excluded_by_group[group] = []
                excluded_by_group[group].append(ba)
            for group in sorted(excluded_by_group.keys()):
                print(
                    f"  {group}: {', '.join(sorted(excluded_by_group[group]))}",
                    file=sys.stderr,
                )

    # Create filtered graph
    filtered_graph = graph.subgraph(included_bas).copy()

    # Get groups from filtered graph
    filtered_groups = get_regional_groups(hierarchy, grouping_column, filtered_graph)

    if verbose:
        print(
            f"Filtered graph: {len(filtered_graph.nodes())} nodes, "
            f"{len(filtered_graph.edges())} edges",
            file=sys.stderr,
        )

    return filtered_graph, filtered_groups


def merge_weak_groups(
    groups: Dict[str, Set[str]],
    graph: nx.Graph,
    num_groups_target: int,
) -> Dict[str, Set[str]]:
    """Merge regional groups with weakest inter-group connections."""
    if len(groups) <= num_groups_target:
        return groups

    groups_merged = {name: bas.copy() for name, bas in groups.items()}
    group_names_list = list(groups_merged.keys())

    while len(groups_merged) > num_groups_target:
        min_capacity = float("inf")
        merge_group1, merge_group2 = None, None

        for i, g1 in enumerate(group_names_list):
            for g2 in group_names_list[i + 1 :]:
                capacity = sum(
                    graph[n1][n2]["weight"]
                    for n1 in groups_merged[g1]
                    for n2 in groups_merged[g2]
                    if graph.has_edge(n1, n2)
                )
                if capacity < min_capacity:
                    min_capacity = capacity
                    merge_group1, merge_group2 = g1, g2

        if merge_group1 is None:
            break

        new_name = "+".join(sorted([merge_group1, merge_group2]))
        groups_merged[new_name] = (
            groups_merged[merge_group1] | groups_merged[merge_group2]
        )
        del groups_merged[merge_group1]
        del groups_merged[merge_group2]
        group_names_list = list(groups_merged.keys())

    return groups_merged


def spectral_cluster(
    graph: nx.Graph, n_clusters: int, verbose: bool = False
) -> Dict[int, Set[str]]:
    """Perform spectral clustering using normalized Laplacian."""
    nodes = sorted(graph.nodes())

    # Use the affinity matrix directly instead of precomputed Laplacian
    # sklearn's SpectralClustering will compute the Laplacian internally
    A = nx.to_numpy_array(graph, nodelist=nodes, weight="weight")

    # Check for isolated nodes or zero-degree nodes
    degrees = A.sum(axis=1)
    if np.any(degrees == 0):
        # Filter out isolated nodes
        connected_mask = degrees > 0
        connected_indices = np.where(connected_mask)[0]
        connected_nodes = [nodes[i] for i in connected_indices]
        A_connected = A[np.ix_(connected_indices, connected_indices)]

        if verbose:
            isolated_nodes = [
                nodes[i] for i in range(len(nodes)) if not connected_mask[i]
            ]
            print(
                f"Warning: Found {len(isolated_nodes)} isolated nodes, clustering only connected nodes",
                file=sys.stderr,
            )

        # Adjust number of clusters if needed
        effective_n_clusters = min(n_clusters, len(connected_nodes))

        clusterer = SpectralClustering(
            n_clusters=effective_n_clusters,
            affinity="precomputed",
            assign_labels="kmeans",
            random_state=42,
        )
        labels = clusterer.fit_predict(A_connected)

        # Map back to original nodes
        clusters = {}
        for label in set(labels):
            mask = labels == label
            cluster_nodes = [
                connected_nodes[i] for i in range(len(connected_nodes)) if mask[i]
            ]
            clusters[label] = set(cluster_nodes)

        # Add isolated nodes as separate clusters
        next_label = max(clusters.keys()) + 1 if clusters else 0
        for node in isolated_nodes:
            clusters[next_label] = {node}
            next_label += 1
    else:
        clusterer = SpectralClustering(
            n_clusters=n_clusters,
            affinity="precomputed",
            assign_labels="kmeans",
            random_state=42,
        )
        labels = clusterer.fit_predict(A)

        clusters = {}
        for label in set(labels):
            mask = labels == label
            cluster_nodes = [nodes[i] for i in range(len(nodes)) if mask[i]]
            clusters[label] = set(cluster_nodes)

    return clusters


def hierarchical_cluster(
    graph: nx.Graph, n_clusters: int, verbose: bool = False
) -> Dict[int, Set[str]]:
    """Perform hierarchical clustering using Ward's method."""
    nodes = sorted(graph.nodes())
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    n = len(nodes)

    distances = np.zeros((n, n))
    for i, n1 in enumerate(nodes):
        for j, n2 in enumerate(nodes):
            if i < j:
                if graph.has_edge(n1, n2):
                    capacity = graph[n1][n2]["weight"]
                    distances[i, j] = 1.0 / (capacity + 1e-6)
                else:
                    distances[i, j] = 1.0 / 1e-6
                distances[j, i] = distances[i, j]

    dist_vector = squareform(distances)
    Z = linkage(dist_vector, method="ward")

    labels = fcluster(Z, n_clusters, criterion="maxclust") - 1

    clusters = {}
    for label in set(labels):
        mask = labels == label
        cluster_nodes = [nodes[i] for i in range(len(nodes)) if mask[i]]
        clusters[label] = set(cluster_nodes)

    return clusters


def compare_clusterings(
    spectral: Dict[int, Set[str]],
    hierarchical: Dict[int, Set[str]],
) -> bool:
    """Check if two clustering results are identical."""
    if len(spectral) != len(hierarchical):
        return False

    spectral_sets = sorted([frozenset(c) for c in spectral.values()])
    hier_sets = sorted([frozenset(c) for c in hierarchical.values()])

    return spectral_sets == hier_sets


def calculate_quality_metrics(
    clusters: Dict[int, Set[str]], graph: nx.Graph
) -> Dict[int, Dict[str, float]]:
    """Calculate quality metrics for each cluster."""
    metrics = {}

    for label, nodes in clusters.items():
        nodes_list = list(nodes)

        internal_capacity = sum(
            graph[n1][n2]["weight"]
            for n1 in nodes_list
            for n2 in nodes_list
            if n1 < n2 and graph.has_edge(n1, n2)
        )

        cut_capacity = sum(
            graph[n1][n2]["weight"]
            for n1 in nodes_list
            for n2 in graph.nodes()
            if n2 not in nodes and graph.has_edge(n1, n2)
        )

        total_degree = sum(graph.degree(n, weight="weight") for n in nodes_list)

        metrics[label] = {
            "internal_capacity": internal_capacity,
            "cut_capacity": cut_capacity,
            "size": len(nodes_list),
            "total_degree": total_degree,
        }

    return metrics


def generate_cluster_names(
    clusters: Dict[int, Set[str]],
    groups: Dict[str, Set[str]],
    graph: nx.Graph,
) -> Dict[int, str]:
    """Generate meaningful cluster names based on regional groups."""
    metrics = calculate_quality_metrics(clusters, graph)
    sorted_labels = sorted(
        metrics.keys(), key=lambda l: metrics[l]["total_degree"], reverse=True
    )

    cluster_names = {}
    group_counts = {}

    for label in sorted_labels:
        nodes = clusters[label]
        relevant_groups = []

        for group_name, group_nodes in groups.items():
            if nodes & group_nodes:
                relevant_groups.append(group_name)

        relevant_groups.sort()

        if len(relevant_groups) == 1:
            base_name = relevant_groups[0]
        else:
            base_name = "+".join(relevant_groups)

        if base_name not in group_counts:
            group_counts[base_name] = 0

        group_counts[base_name] += 1

        if group_counts[base_name] > 1:
            name = f"{base_name}_{group_counts[base_name]}"
        else:
            name = base_name

        cluster_names[label] = name

    return cluster_names


def clusters_to_dict(
    clusters: Dict[int, Set[str]], cluster_names: Dict[int, str]
) -> Dict[str, List[str]]:
    """Convert cluster labels to sorted BA lists with names."""
    result = {}
    for label, nodes in clusters.items():
        name = cluster_names[label]
        result[name] = sorted(list(nodes))
    return result


def filter_isolated_nodes(graph: nx.Graph) -> nx.Graph:
    """Remove isolated nodes from graph."""
    isolated = list(nx.isolates(graph))
    if isolated:
        print(
            f"Removing {len(isolated)} isolated nodes: {isolated[:5]}...",
            file=sys.stderr,
        )
        graph.remove_nodes_from(isolated)
    return graph


def write_output(
    model_regions: List[str],
    spectral_result: Dict[str, List[str]],
    output_file: str,
) -> None:
    """Write clustering results to YAML file with model_regions and region_aggregations."""
    output = {
        "model_regions": model_regions,
        "region_aggregations": spectral_result,
    }

    with open(output_file, "w") as f:
        yaml.dump(output, f, default_flow_style=False, sort_keys=False)

    print(f"Results written to {output_file}")


def print_summary(
    clusters: Dict[int, Set[str]],
    cluster_names: Dict[int, str],
    graph: nx.Graph,
    verbose: bool = False,
) -> None:
    """Print summary of clustering results."""
    print("\nClustering Summary:")
    print("-" * 70)

    metrics = calculate_quality_metrics(clusters, graph)

    for label in sorted(
        metrics.keys(), key=lambda l: metrics[l]["total_degree"], reverse=True
    ):
        name = cluster_names[label]
        size = metrics[label]["size"]
        internal = metrics[label]["internal_capacity"]
        cut = metrics[label]["cut_capacity"]
        degree = metrics[label]["total_degree"]

        print(
            f"  {name:35s}: {size:3d} BAs  "
            f"Internal: {internal:9.0f} MW  Cut: {cut:9.0f} MW"
        )

    print("-" * 70)

    cluster_sizes = [metrics[l]["size"] for l in metrics.keys()]
    avg_size = np.mean(cluster_sizes)
    std_size = np.std(cluster_sizes)
    print(f"Average cluster size: {avg_size:.1f} ± {std_size:.1f} BAs")

    total_cut = sum(m["cut_capacity"] for m in metrics.values()) / 2
    total_capacity = sum(m["internal_capacity"] for m in metrics.values()) + total_cut
    print(f"Total internal capacity: {total_capacity - total_cut:.0f} MW")
    print(f"Total cut capacity: {total_cut:.0f} MW")


def create_region_map(
    shapefile_path: str,
    region_aggregations: Dict[str, List[str]],
    output_png: str,
    hierarchy: pd.DataFrame,
    unclustered_bas: Optional[Set[str]] = None,
    verbose: bool = False,
) -> None:
    """
    Create a map visualization of the model regions.

    Aggregates BAs within each model region into unified polygons and colors
    each region distinctly. Unclustered BAs are shown with a distinct marker style.

    Args:
        shapefile_path: Path to the shapefile
        region_aggregations: Dictionary mapping region names to lists of BAs
        output_png: Path for the output PNG file
        hierarchy: Hierarchy dataframe with BA information
        unclustered_bas: Optional set of BA names that remain unclustered
        verbose: If True, print progress information
    """
    if not HAS_GEO:
        print(
            "Warning: geopandas and matplotlib not available. Skipping map generation.",
            file=sys.stderr,
        )
        return

    try:
        if verbose:
            print(f"Loading shapefile from {shapefile_path}...")

        # Load shapefile
        gdf = gpd.read_file(shapefile_path)

        # Check if shapefile has BA column
        ba_columns = [
            col for col in gdf.columns if col.lower() in ["ba", "id", "name", "rb"]
        ]
        if not ba_columns:
            print(
                "Warning: Could not identify BA column in shapefile. Available columns: "
                + ", ".join(gdf.columns),
                file=sys.stderr,
            )
            return

        ba_column = ba_columns[0]
        if verbose:
            print(f"Using '{ba_column}' column for BA identification")

        # Create region mapping: BA -> region name
        ba_to_region = {}
        for region_name, bas in region_aggregations.items():
            for ba in bas:
                ba_to_region[ba] = region_name

        # Normalize unclustered_bas set
        if unclustered_bas is None:
            unclustered_bas = set()

        # Add region column to shapefile
        # For unclustered BAs, use the BA name as the region
        gdf["region"] = gdf[ba_column].apply(
            lambda ba: ba if ba in unclustered_bas else ba_to_region.get(ba)
        )
        gdf["is_unclustered"] = gdf[ba_column].isin(unclustered_bas)

        # Remove BAs not in any region (if any)
        gdf_mapped = gdf[gdf["region"].notna()].copy()

        if verbose:
            clustered_count = len(gdf_mapped[~gdf_mapped["is_unclustered"]])
            unclustered_count = len(gdf_mapped[gdf_mapped["is_unclustered"]])
            print(
                f"Mapped {len(gdf_mapped)} of {len(gdf)} shapes to regions "
                f"({clustered_count} clustered, {unclustered_count} unclustered)"
            )

        # Aggregate clustered BAs within each region by dissolving boundaries
        clustered_gdf = gdf_mapped[~gdf_mapped["is_unclustered"]].copy()
        if len(clustered_gdf) > 0:
            regions_gdf = clustered_gdf.dissolve(by="region", as_index=False)
            regions_gdf["is_unclustered"] = False
        else:
            regions_gdf = gpd.GeoDataFrame(columns=gdf.columns)

        # Keep unclustered BAs as individual shapes
        unclustered_gdf = gdf_mapped[gdf_mapped["is_unclustered"]].copy()
        unclustered_gdf["is_unclustered"] = True

        # Combine aggregated and unclustered for visualization
        if len(regions_gdf) > 0:
            all_regions = pd.concat([regions_gdf, unclustered_gdf], ignore_index=True)
        else:
            all_regions = unclustered_gdf

        if verbose:
            print(
                f"Creating map with {len(regions_gdf)} aggregated clusters and {len(unclustered_gdf)} unclustered BAs..."
            )

        # Create distinct color palette for regions
        # Use a colormap with good color separation
        # Exclude unclustered BAs from the color mapping (they get their own treatment)
        clustered_regions = sorted(
            set(all_regions[~all_regions["is_unclustered"]]["region"].unique())
        )
        n_regions = len(clustered_regions)

        if n_regions <= 10:
            cmap = plt.cm.tab10
        elif n_regions <= 20:
            cmap = plt.cm.tab20
        else:
            # For > 20 regions, use hsv with evenly spaced hues
            cmap = plt.cm.get_cmap("hsv", n_regions)

        region_colors = {
            region_name: cmap(i / max(1, n_regions - 1))
            for i, region_name in enumerate(clustered_regions)
        }

        # Create figure
        fig, ax = plt.subplots(figsize=(18, 12))

        # Set background color to light gray
        ax.set_facecolor("#f0f0f0")

        # Plot aggregated (clustered) regions with distinct colors
        for idx, row in all_regions[~all_regions["is_unclustered"]].iterrows():
            region_name = row["region"]
            geometry = row.geometry

            # Plot the aggregated region polygon
            gpd.GeoSeries([geometry]).plot(
                ax=ax,
                color=region_colors[region_name],
                edgecolor="#333333",
                linewidth=1.5,
                alpha=0.8,
                label=region_name,
            )

        # Plot unclustered BAs with a neutral color and distinct styling
        unclustered = all_regions[all_regions["is_unclustered"]]
        if len(unclustered) > 0:
            unclustered.plot(
                ax=ax,
                color="#e8e8e8",  # Light gray/beige
                edgecolor="#555555",
                linewidth=1.2,
                alpha=0.6,
                # hatch="//",  # Add subtle hatching pattern
            )

        # Add subtle outline of all individual BAs for reference
        gdf_mapped.plot(
            ax=ax,
            facecolor="none",
            edgecolor="#cccccc",
            linewidth=0.3,
            alpha=0.4,
        )

        ax.set_title(
            "Model Regions Aggregation Map", fontsize=18, fontweight="bold", pad=20
        )
        ax.set_xlabel("Longitude", fontsize=12)
        ax.set_ylabel("Latitude", fontsize=12)

        # Create legend with clustered regions and unclustered indicator
        handles, labels = ax.get_legend_handles_labels()

        # Add unclustered BAs to legend if any exist
        if len(unclustered) > 0:
            from matplotlib.patches import Patch

            unclustered_patch = Patch(
                facecolor="#e8e8e8",
                edgecolor="#555555",
                alpha=0.6,
                # hatch="//",
                label="Unclustered BAs",
            )
            handles.append(unclustered_patch)
            labels.append("Unclustered BAs")

        ax.legend(
            handles,
            labels,
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            fontsize=9,
            framealpha=0.95,
            title="Regions",
            title_fontsize=10,
        )

        # Remove axis spines for cleaner look
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        plt.tight_layout()

        if verbose:
            print(f"Saving map to {output_png}...")

        plt.savefig(output_png, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close()

        print(f"Map written to {output_png}")

    except Exception as e:
        print(f"Error creating map: {e}", file=sys.stderr)


def parse_exclude_groups(
    exclude_specs: List[str], hierarchy: pd.DataFrame, default_column: str
) -> Set[str]:
    """
    Parse exclude_groups specifications into a set of BAs to exclude.

    Args:
        exclude_specs: List of exclusion specifications. Each can be:
            - Simple group name (uses default_column): "SPP", "WECC"
            - Column/value pair with slash: "st/FL", "nercr/TRE"
            - Column/value pair with comma: "st,FL", "nercr,TRE"
        hierarchy: DataFrame containing BA metadata
        default_column: Column to use for simple group names

    Returns:
        Set of BA identifiers to exclude

    Examples:
        >>> parse_exclude_groups(["SPP", "st/FL"], hierarchy, "nercr")
        # Returns all BAs where nercr="SPP" OR st="FL"
    """
    excluded_bas = set()

    for spec in exclude_specs:
        # Check for column/value pair formats
        if "/" in spec:
            column, value = spec.split("/", 1)
            column = column.strip()
            value = value.strip()
        elif "," in spec:
            column, value = spec.split(",", 1)
            column = column.strip()
            value = value.strip()
        else:
            # Simple group name - use default column
            column = default_column
            value = spec.strip()

        # Validate column exists
        if column not in hierarchy.columns:
            raise ValueError(
                f"Column '{column}' not found in hierarchy. Available columns: {', '.join(hierarchy.columns)}"
            )

        # Get BAs matching this exclusion spec
        matching_bas = hierarchy.loc[hierarchy[column] == value, "ba"].tolist()
        if not matching_bas:
            print(
                f"Warning: No BAs found for {column}='{value}'",
                file=sys.stderr,
            )
        excluded_bas.update(matching_bas)

    return excluded_bas


def cluster_regions(
    hierarchy_file: str,
    transmission_file: str,
    target_regions: int,
    grouping_column: str,
    include_groups: Optional[List[str]] = None,
    exclude_groups: Optional[List[str]] = None,
    no_cluster: Optional[List[str]] = None,
    output: str = "region_aggregations.yml",
    shapefile: Optional[str] = None,
    validate: bool = False,
    verbose: bool = False,
    zone_set: str = "z134",
) -> Dict[str, any]:
    """
    Core clustering function (programmatically callable).

    This function can be imported and called from other Python scripts.

    Args:
        hierarchy_file: Path to hierarchy CSV file
        transmission_file: Path to transmission capacity CSV file
        target_regions: Target number of clusters
        grouping_column: Column from hierarchy to use for regional groups
        include_groups: Optional whitelist of regional groups to include
        exclude_groups: Optional blacklist of regional groups to exclude (can include column/value pairs)
        no_cluster: Optional list of groups to keep unclustered
        output: Path for output YAML file
        shapefile: Optional path to shapefile for generating map
        validate: If True, run hierarchical clustering for validation
        verbose: If True, print progress information
        zone_set: Resolution to select from a multi-resolution transmission file

    Returns:
        Dictionary with keys 'model_regions' and 'region_aggregations'

    Raises:
        ValueError: If validation fails or mutually exclusive options are provided
    """
    # Normalize None values
    if include_groups is None:
        include_groups = []
    if exclude_groups is None:
        exclude_groups = []
    if no_cluster is None:
        no_cluster = []

    # Validate mutually exclusive filtering options
    if include_groups and exclude_groups:
        raise ValueError(
            "--include_groups and --exclude_groups cannot be used together"
        )

    if verbose:
        print("Loading data...")

    hierarchy, transmission = load_and_validate_data(
        hierarchy_file, transmission_file, zone_set
    )

    if verbose:
        print(f"Hierarchy shape: {hierarchy.shape}")
        print(f"Transmission shape: {transmission.shape}")

    validate_columns(hierarchy, transmission, grouping_column)
    validate_bas(hierarchy, transmission)

    # Filter transmission to BAs present in hierarchy
    hierarchy_bas = set(hierarchy["ba"].unique())
    transmission = filter_transmission_to_hierarchy(transmission, hierarchy_bas)
    if verbose:
        print(f"Filtered transmission shape: {transmission.shape}")

    if verbose:
        print("Building transmission graph...")

    graph = build_transmission_graph(transmission)
    graph = filter_isolated_nodes(graph)

    if verbose:
        print(
            f"Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges"
        )

    # Filter to included groups if specified
    if include_groups:
        if verbose:
            print(f"Filtering to regional groups: {', '.join(include_groups)}")
        graph, groups = filter_to_included_groups(
            graph,
            hierarchy,
            grouping_column,
            include_groups,
            verbose=verbose,
        )
        # Also trim hierarchy to included groups only
        hierarchy = hierarchy[hierarchy[grouping_column].isin(include_groups)].copy()
    elif exclude_groups:
        if verbose:
            print(f"Excluding specifications: {', '.join(exclude_groups)}")
        # Parse exclude specifications into set of BAs
        excluded_bas = parse_exclude_groups(exclude_groups, hierarchy, grouping_column)
        if verbose:
            print(f"Removing {len(excluded_bas)} BAs from excluded groups")
        graph.remove_nodes_from(excluded_bas)
        # Also trim hierarchy to non-excluded BAs
        hierarchy = hierarchy[~hierarchy["ba"].isin(excluded_bas)].copy()
        groups = get_regional_groups(hierarchy, grouping_column, graph)
    else:
        groups = get_regional_groups(hierarchy, grouping_column, graph)

    # Identify BAs that must remain unclustered (no_cluster groups)
    bas_no_cluster: Set[str] = set()
    if no_cluster:
        group_set = set(no_cluster)
        bas_no_cluster = set(
            hierarchy.loc[hierarchy[grouping_column].isin(group_set), "ba"].tolist()
        )
        if verbose:
            print(
                f"Keeping {len(bas_no_cluster)} BAs unclustered from groups: {', '.join(no_cluster)}"
            )
        # Remove these nodes from the graph before clustering
        graph.remove_nodes_from(bas_no_cluster)

    # Recompute groups from the filtered graph (excluding no_cluster nodes)
    groups = get_regional_groups(hierarchy, grouping_column, graph)

    if verbose:
        print(f"Regional groups used for clustering: {len(groups)}")
        for name, bas in sorted(groups.items()):
            print(f"  {name}: {len(bas)} BAs")

    # Merge groups if target is smaller than group count
    if target_regions < len(groups):
        if verbose:
            print(f"Merging regional groups ({len(groups)} -> {target_regions})...")
        groups = merge_weak_groups(groups, graph, target_regions)

    if verbose:
        print(f"After merging: {len(groups)} groups")

    # Check if graph is connected
    if not nx.is_connected(graph):
        n_components = nx.number_connected_components(graph)
        if verbose:
            print(
                f"Warning: Graph has {n_components} disconnected components",
                file=sys.stderr,
            )
            for i, component in enumerate(nx.connected_components(graph), 1):
                print(f"  Component {i}: {len(component)} nodes", file=sys.stderr)

    # Determine required clusters after removing no_cluster BAs
    remaining_nodes = list(graph.nodes())
    needed_clusters = max(0, target_regions - len(bas_no_cluster))

    if len(bas_no_cluster) > target_regions:
        print(
            f"Warning: --no_cluster BAs ({len(bas_no_cluster)}) exceed target_regions ({target_regions}); truncating to first {target_regions}.",
            file=sys.stderr,
        )
        bas_no_cluster = set(sorted(bas_no_cluster)[:target_regions])
        needed_clusters = 0

    if needed_clusters == 0 or len(remaining_nodes) == 0:
        spectral_result = {}
        spectral_clusters = {}
        spectral_names = {}
    else:
        effective_clusters = min(needed_clusters, len(remaining_nodes))
        if effective_clusters < needed_clusters:
            print(
                f"Warning: Only {len(remaining_nodes)} nodes available; using {effective_clusters} clusters instead of requested {needed_clusters}.",
                file=sys.stderr,
            )
        if verbose:
            print(
                f"Running spectral clustering with {effective_clusters} clusters on {len(remaining_nodes)} nodes..."
            )

        spectral_clusters = spectral_cluster(graph, effective_clusters, verbose)
        spectral_names = generate_cluster_names(spectral_clusters, groups, graph)
        spectral_result = clusters_to_dict(spectral_clusters, spectral_names)

        # Run hierarchical clustering for validation if requested
        if validate:
            if verbose:
                print(
                    f"Running hierarchical clustering with {effective_clusters} clusters for validation..."
                )
            hierarchical_clusters = hierarchical_cluster(
                graph, effective_clusters, verbose
            )
            hierarchical_names = generate_cluster_names(
                hierarchical_clusters, groups, graph
            )
            hierarchical_result = clusters_to_dict(
                hierarchical_clusters, hierarchical_names
            )

            # Compare results
            if compare_clusterings(spectral_clusters, hierarchical_clusters):
                if verbose:
                    print("✓ Spectral and hierarchical clustering results match")
            else:
                print(
                    "Note: Spectral and hierarchical clustering produced different results",
                    file=sys.stderr,
                )
                if verbose:
                    print(
                        f"  Spectral: {len(spectral_result)} clusters",
                        file=sys.stderr,
                    )
                    print(
                        f"  Hierarchical: {len(hierarchical_result)} clusters",
                        file=sys.stderr,
                    )

    # Build model_regions: unclustered BAs + clustered region names
    model_regions_list = sorted(bas_no_cluster) + sorted(spectral_result.keys())
    if len(model_regions_list) != target_regions:
        print(
            f"Warning: model_regions count {len(model_regions_list)} differs from target_regions {target_regions}.",
            file=sys.stderr,
        )

    write_output(model_regions_list, spectral_result, output)
    print_summary(spectral_clusters, spectral_names, graph, verbose)

    # Create map if shapefile provided
    if shapefile:
        output_png = str(Path(output).with_suffix(".png"))
        create_region_map(
            shapefile,
            spectral_result,
            output_png,
            hierarchy,
            unclustered_bas=bas_no_cluster,
            verbose=verbose,
        )

    if verbose:
        print(f"\nOutput written to {output}")

    return {"model_regions": model_regions_list, "region_aggregations": spectral_result}


def main():
    """Cluster ReEDS regions based on transmission capacity."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "hierarchy_file",
        help="Path to a hierarchy CSV, or data/reeds_zone_geography.csv for any zone set",
    )
    parser.add_argument("transmission_file", help="Path to the transmission CSV file")
    parser.add_argument("target_regions", type=int, help="Target number of clusters")
    parser.add_argument("grouping_column", help="Hierarchy column for regional groups")
    parser.add_argument(
        "--zone-set",
        default="z134",
        help="Zone set to select from a multi-resolution transmission table (default: z134)",
    )
    filters = parser.add_mutually_exclusive_group()
    filters.add_argument(
        "--include_groups",
        "--include-groups",
        nargs="+",
        action="extend",
        help="Only cluster BAs from these regional groups",
    )
    filters.add_argument(
        "--exclude_groups",
        "--exclude-groups",
        nargs="+",
        action="extend",
        help="Exclude groups or column/value pairs such as st/FL or nercr,TRE",
    )
    parser.add_argument(
        "--no_cluster",
        "--no-cluster",
        nargs="+",
        action="extend",
        help="Keep each BA in the specified groups unclustered",
    )
    parser.add_argument(
        "--output", default="region_aggregations.yml", help="Output YAML path"
    )
    parser.add_argument("--shapefile", help="Optional shapefile for generating a PNG map")
    parser.add_argument(
        "--validate", action="store_true", help="Compare with hierarchical clustering"
    )
    parser.add_argument("--verbose", action="store_true", help="Show debug information")

    try:
        cluster_regions(**vars(parser.parse_args()))
    except ValueError as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
