# scripts/cluster_regions.py - ReEDS Region Clustering Tool

Cluster ReEDS regions based on transmission capacity using spectral and hierarchical clustering while respecting regional group constraints.

## Overview

This script uses graph-based clustering to group ReEDS balancing authorities (BAs) based on transmission network capacity, creating balanced clusters that maintain regional groupings from a hierarchy file.

## Installation

### Requirements

- Python 3.8+
- numpy
- pandas
- networkx
- scipy
- scikit-learn
- pyyaml
- geopandas (optional, for map generation)
- matplotlib (optional, for map generation)

### Setup

Install required dependencies using uv:

```bash
uv pip install networkx scipy scikit-learn pandas pyyaml numpy
```

For map generation support (optional), also install:

```bash
uv pip install geopandas matplotlib
```

Or using pip directly:

```bash
pip install networkx scipy scikit-learn pandas pyyaml numpy geopandas matplotlib
```

## Usage

### Basic Syntax

```bash
./scripts/cluster_regions.py <hierarchy_file> <transmission_file> <target_regions> <grouping_column> [options]
```

### Required Arguments

- **hierarchy_file**: Path to a hierarchy CSV (typically `data/reeds_zone_geography.csv`, which holds both zone sets and is filtered by `--zone-set`)
- **transmission_file**: Path to transmission capacity file (typically `data/transmission_capacity_reeds.csv`). When this file contains multiple zone sets, the script selects `z90` by default. To cluster z134, pass `--zone-set z134`. A transmission file without a `zone_set` column is treated as z134, so pass `--zone-set z134` with it. Map generation needs a shapefile for the same zone set, and only z134 (`US_PCA`) has one.
- **target_regions**: Target number of clusters (integer)
- **grouping_column**: Hierarchy column for regional grouping (see Available Columns below)

### Optional Arguments

- `--zone-set ZONE_SET`: Select a resolution from a multi-resolution transmission table (default: `z90`).
- `--include_groups GROUP1 GROUP2 ...`: Whitelist filter—only include BAs from these regional groups. If not specified, all groups are included. Cannot be used with `--exclude_groups`.
- `--exclude_groups SPEC1 SPEC2 ...`: Blacklist filter—exclude BAs from specified groups. Supports two formats:
  - Simple group names (uses grouping_column): `SPP`, `WECC`
  - Column/value pairs with slash or comma: `st/FL`, `nercr,TRE`
  - Cannot be used with `--include_groups`.
- `--no_cluster GROUP1 GROUP2 ...`: Keep each BA in the specified groups as an individual model region. Only applies to groups within `--include_groups` if specified.
- `--output FILE`: Output file path (default: `region_aggregations.yml`)
- `--shapefile PATH`: Path to shapefile for generating map visualization. If provided, a PNG map will be created with the same base filename as output. Requires geopandas and matplotlib.
- `--validate`: Run hierarchical clustering for validation/comparison
- `--verbose`: Show detailed progress information

## Available Grouping Columns

`data/reeds_zone_geography.csv` includes the following columns that can be used for `grouping_column`:

| Column | Description | Typical Use |
| -------- | ------------- | ------------ |
| **nercr** | NERC Region | 15 NERC regions (e.g. WECC_NW, SERC_C, ERCOT) |
| **transreg** | Transmission Region | Larger transmission operator groups |
| **transgrp** | Transmission Group | Mid-level transmission groupings |
| **cendiv** | Census Division | US Census divisions (9 divisions) |
| **st** | State | US state abbreviations |
| **interconnect** | Interconnection | eastern, western, ercot |
| **country** | Country | USA |
| **usda_region** | USDA Region | Agricultural/climate regions |
| **h2ptcreg** | Hydrogen PTC Region | Hydrogen production tax credit regions |
| **gasreg** | Gas Region | Natural gas supply regions |
| **hurdlereg** | Hurdle Region | Hurdle rate groupings |

## Examples

### Cluster all regions to 10 clusters by NERC Region

```bash
./scripts/cluster_regions.py data/reeds_zone_geography.csv data/transmission_capacity_reeds.csv 10 nercr
```

### Cluster only WECC regions to 4 clusters

```bash
./scripts/cluster_regions.py data/reeds_zone_geography.csv data/transmission_capacity_reeds.csv 4 nercr \
  --include_groups WECC_NW WECC_CA WECC_SW
```

### Cluster all regions except SPP

```bash
./scripts/cluster_regions.py data/reeds_zone_geography.csv data/transmission_capacity_reeds.csv 20 nercr \
  --exclude_groups SPP
```

### Exclude specific states from clustering

```bash
./scripts/cluster_regions.py data/reeds_zone_geography.csv data/transmission_capacity_reeds.csv 15 nercr \
  --exclude_groups st/FL st/TX --output regions_no_fl_tx.yml
```

### Cluster by transmission group with validation and map

```bash
./scripts/cluster_regions.py data/reeds_zone_geography.csv data/transmission_capacity_reeds.csv 20 transgrp \
  --zone-set z134 --validate --output my_clusters.yml --shapefile cache_data/shapefiles/US_PCA.shp
```

### Cluster by state but keep certain NERC regions unclustered

```bash
./scripts/cluster_regions.py data/reeds_zone_geography.csv data/transmission_capacity_reeds.csv 13 st \
  --no_cluster WECC_NW ERCOT --verbose
```

### Cluster Eastern regions only, preventing certain groups from merging

```bash
./scripts/cluster_regions.py data/reeds_zone_geography.csv data/transmission_capacity_reeds.csv 8 transreg \
  --include_groups PJM NYISO ISONE SERTP \
  --no_cluster NYISO ISONE
```

## Output Format

The script outputs a YAML file with clustering results:

```yaml
model_regions:
  - WECC_NW
  - WECC_CA+WECC_SW
  - PJM
  # ... additional regions (both clustered and unclustered)

region_aggregations:
  WECC_NW:
    - p1
    - p2
    - p3
  WECC_CA+WECC_SW:
    - p8
    - p9
    - p27
  PJM:
    - p15
    - p16
    # ... additional clusters
```

**Output structure:**

- `model_regions`: List of all final region names (clustered regions + unclustered BAs)
- `region_aggregations`: Dictionary mapping region names to lists of constituent BAs

Cluster names are generated from regional groups:

- If a cluster contains BAs from a single group: `GROUP_NAME`
- If a cluster contains BAs from multiple groups: `GROUP1+GROUP2+...` (alphabetically sorted)
- If multiple clusters share the same group composition: `GROUP_1`, `GROUP_2`, etc.
- Unclustered BAs appear individually in `model_regions`, not in `region_aggregations`.

If a shapefile is provided, a PNG map (`region_aggregations.png` by default) is also generated showing:

- **Aggregated regions**: Each cluster with a distinct color
- **Unclustered BAs**: Light gray with diagonal hatching pattern
- **BA boundaries**: Subtle gray outlines for reference

## How It Works

### --exclude_groups (Blacklist Filter)

The `--exclude_groups` argument acts as a **blacklist**. BAs from the specified groups are excluded from clustering.

**Supports two formats:** group names such as `SPP`, or column/value pairs such as `st/FL` and `nercr,TRE`.

```bash
./scripts/cluster_regions.py ... 15 nercr --exclude_groups SPP st/FL
```

### --include_groups (Whitelist Filter)

Only BAs in the specified groups are clustered.

**Example:**

```bash
# Cluster only WECC regions
./scripts/cluster_regions.py ... nercr --include_groups WECC_NW WECC_CA WECC_SW
```

### --no_cluster (Prevent Merging)

The `--no_cluster` argument keeps each BA in the specified groups as its own model region.

**Example:**

```bash
# Cluster all regions by state, but keep NYISO and ISONE as single clusters
./scripts/cluster_regions.py ... st --no_cluster NYISO ISONE
```

### Interaction of --include_groups and --exclude_groups

These filters are **mutually exclusive**:

- `--include_groups`: Whitelist (only these groups included)
- `--exclude_groups`: Blacklist (these groups excluded)
- **Cannot use both together**

Choose based on your use case:

- Use `--include_groups` if clustering a specific region or subset
- Use `--exclude_groups` if excluding a few problematic regions

### Interaction with --no_cluster

When combined with `--no_cluster`:

1. **Filtering happens first** (`--include_groups` or `--exclude_groups`): Narrows the BAs being clustered
2. **No-cluster prevents merging** (`--no_cluster`): Within the filtered BAs, prevents specified groups from combining

**Example:**

```bash
./scripts/cluster_regions.py ... nercr \
  --include_groups WECC_NW WECC_CA WECC_SW PJM MISO \
  --no_cluster WECC_CA
```

Result: SPP is excluded entirely; remaining regions are clustered, but WECC_CA stays separate

### Merging Groups When target < num_groups

If `target_regions` is less than the number of regional groups, the script automatically merges groups with the **weakest inter-group transmission connections** first. This preserves strong transmission ties within clusters.

**Example:**

```bash
# 15 unique NERC regions, but target only 8 clusters
./scripts/cluster_regions.py ... 8 nercr
# The 7 weakest inter-group connections will be severed
```

## Output Interpretation

The clustering summary shows:

```
Clustering Summary:
----------------------------------------------------------------------
  Cluster_Name                  : NNN BAs  Internal: XXXXXXXXX MW  Cut: XXXXXXXXX MW
  ...
----------------------------------------------------------------------
Average cluster size: XX.X ± XX.X BAs
Total internal capacity: XXXXXXXXX MW
Total cut capacity: XXXXXXXXX MW
```

- **Cluster Name**: Generated from regional groups (e.g., `WECC_NW`, `PJM+MISO`)
- **BAs**: Number of balancing authorities in the cluster
- **Internal**: Total transmission capacity within the cluster (preserved)
- **Cut**: Transmission capacity between clusters (ties severed)
- **Average size ± std dev**: Cluster balance metric
- **Total internal capacity**: Sum across all clusters
- **Total cut capacity**: Cross-cluster transmission requirements

Lower cut capacity is better (fewer ties severed).

## Map Generation

If a shapefile is provided with `--shapefile`, a PNG map is automatically generated showing:

### Map Features

- **Aggregated Regions**: Each clustered region displayed in a distinct color
- **Unclustered BAs**: Shown in light gray with diagonal hatching (if any)
- **BA Boundaries**: Thin gray lines showing original BA borders (reference only)
- **Legend**: Shows all region names and unclustered BA indicator

### Map File Location

The map is saved with the same base filename as the YAML output:

```bash
./scripts/cluster_regions.py ... --zone-set z134 --output my_clusters.yml --shapefile cache_data/shapefiles/US_PCA.shp
# Generates: my_clusters.yml and my_clusters.png
```

### Map Requirements

Map generation requires:

- `geopandas` library
- `matplotlib` library
- Valid shapefile with BA identifier column (looks for 'ba', 'id', 'name', or 'rb' columns)

If these are not installed, the script will skip map generation with a warning and still output the YAML.

## Programmatic Usage

The script can be imported and called directly from Python:

```python
from scripts.cluster_regions import cluster_regions

result = cluster_regions(
    hierarchy_file="data/reeds_zone_geography.csv",
    transmission_file="data/transmission_capacity_reeds.csv",
    target_regions=20,
    grouping_column="nercr",
    include_groups=["WECC_NW", "WECC_CA"],
    no_cluster=["WECC_CA"],
    output="my_clusters.yml",
    shapefile="cache_data/shapefiles/US_PCA.shp",  # z134 boundaries
    validate=False,
    verbose=True,
    zone_set="z134",  # match the shapefile
)

# result is a dict with keys:
# - 'model_regions': list of region names
# - 'region_aggregations': dict mapping region names to BA lists
print(result['model_regions'])
print(result['region_aggregations'])
```

**Function signature:**

```python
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
    zone_set: str = "z90",
) -> Dict[str, any]:
```

**Note:** When called programmatically, the function raises `ValueError` for validation errors instead of exiting, making it suitable for integration into larger workflows.

### Spectral Clustering (Primary)

- Uses normalized Laplacian matrix from transmission network
- Applies KMeans to cluster graph Laplacian eigenvectors
- Effective for balancing cluster sizes and minimizing cuts
- Output: Primary `region_aggregations` in YAML

### Hierarchical Clustering (Validation)

- Uses Ward's linkage method on transmission distance matrix
- Distance metric: inverse of transmission capacity
- Useful for validation and comparison
- Output: a comparison message; the YAML still contains the spectral result.

Use `--validate` to run both algorithms and compare results.

## Common Issues

### Column Not Found Error

Ensure `grouping_column` matches exactly with a column in hierarchy.csv. Check available columns with `--verbose` mode.

**Example error:**

```
Error: Column 'nercr_region' not found in hierarchy. Available columns: ba, nercr, transreg, ...
```

**Fix:** Use `nercr` instead of `nercr_region`

### Missing BAs in Hierarchy

Some BAs in transmission file may not exist in hierarchy. This is typically a warning and can usually be ignored.

### Cluster Size Imbalance

For highly interconnected networks, consider:

- Using different `grouping_column` values
- Adjusting `target_regions` to better match network structure
- Using `--validate` to compare spectral and hierarchical results

### Isolated BAs

The script automatically removes BAs with no transmission connections. These BAs can be manually connected or excluded from analysis.

## Integration with PowerGenome

To use the output in PowerGenome:

1. Generate clusters:

```bash
./scripts/cluster_regions.py data/reeds_zone_geography.csv data/transmission_capacity_reeds.csv 15 transgrp \
  --output my_regions.yml
```

1. Reference in PowerGenome settings YAML:

```yaml
# In your EI_PJM/settings/model_definition.yml or similar

region_aggregations: !include my_regions.yml

# Or copy the aggregations directly
region_aggregations:
  WECC_NW:
    - p1
    - p2
    # ...
```

## Performance Notes

- Processing time depends on number of BAs and interconnections
- Typical execution: < 5 seconds for ReEDS dataset (134 BAs, ~300 edges)
- Use `--validate` for confidence in results (adds ~1-2 seconds)
- Memory usage: ~100 MB for full ReEDS dataset

## Troubleshooting

### Graph is not fully connected

Some BAs may be isolated (no transmission connections). The script automatically removes them. Check if these should be manually connected.

### Clustering takes too long

- Reduce `target_regions` or use simpler `grouping_column` like `nercr` instead of `ba`
- The script should complete in <10 seconds even for full dataset

### Results differ from expected

Use `--validate --verbose` to:

1. Compare spectral and hierarchical clustering
2. See detailed merging decisions
3. Understand group composition

### Output file format issues

Ensure PyYAML is installed correctly:

```bash
uv pip install pyyaml --force-reinstall
```

## Advanced Usage

### Generate multiple clustering schemes

```bash
# By NERC region
./scripts/cluster_regions.py ... nercr --output nerc_clusters.yml

# By transmission region
./scripts/cluster_regions.py ... transreg --output transreg_clusters.yml

# By state
./scripts/cluster_regions.py ... st --output state_clusters.yml
```

### Selective clustering with exclusions

```bash
# Cluster Western regions only, keeping state-level separation
./scripts/cluster_regions.py ... st \
  --include_groups WA OR CA NV ID MT WY UT AZ NM CO \
  --output western_state_clusters.yml

# Cluster Eastern PJM with specific rules
./scripts/cluster_regions.py ... transgrp \
  --include_groups PJM_East \
  --no_cluster NYISO \
  --output pjm_east_clusters.yml
```

## References

- **Spectral Clustering**: Uses normalized Laplacian; see Shi & Malik (2000), Von Luxburg (2007)
- **Ward's Linkage**: Hierarchical clustering minimizing within-cluster variance
- **Normalized Cut**: Minimizes cut capacity while balancing cluster sizes
