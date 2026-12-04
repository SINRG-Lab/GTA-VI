#!/usr/bin/env bash
# Viewpoint-aware R-D collection for EVERY object: one frame each,
# subsampled rep grid, viewpoints generated automatically.
#
#   bash scripts/collect_data_all.sh
#  VS4D_DATASETS="mitch thomas" VS4D_NUM_VIEWS=48 bash scripts/collect_data_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/orbit_datasets.sh

for ds in ${DATASETS}; do
    bash scripts/collect_data.sh "${ds}"
done

echo
echo "All datasets finished."
echo "Merge into training tables with vstream.features.prepare_data (per dataset),"
echo "then vstream.features.combine_csv across datasets."
