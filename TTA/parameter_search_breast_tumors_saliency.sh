set -e


DATASET=${1:?usage: bash TTA/parameter_search_breast_tumors_saliency.sh data/breast_tumors}

SEED=12


BASE="TTA/runs/breast/sal" 

# try multiple combinations of parameters
search_list=(
  "run_vanilla:identity"
  "run_flip:identity flip_h"
  "run_rot5:identity rot_+5 rot_-5"
  "run_rot10:identity rot_+10 rot_-10"
  "run_scale_95_105:identity scale_0.95 scale_1.05" 
  "run_scale_90_110:identity scale_0.9 scale_1.1" 
  "run_all:identity flip_h rot_+5 rot_-5 scale_0.95 scale_1.05" 
)


for item in "${search_list[@]}"; do
  run_name="${item%%:*}"
  params="${item#*:}"
  echo "Running: $run_name with parameters: $params"

  #clean all images directories
  RUN_DIR="${BASE}/${run_name}"
  rm -rf "$RUN_DIR"; mkdir -p "$RUN_DIR"


  bash TTA/zeroshot_breast_tumors_TTA_saliency.sh $DATASET "$params" "$SEED" "$RUN_DIR" 2>&1 | tee "$RUN_DIR/run.log"
  
done


summary="${BASE}/summary.txt"
{
  printf "%-20s %-12s %-12s %s\n" "run" "DSC" "NSD" "transforms"
  for item in "${search_list[@]}"; do
    run_name="${item%%:*}"
    params="${item#*:}"
    log="${BASE}/${run_name}/run.log"

    dsc=$(grep -m1 "Average DSC" "$log" 2>/dev/null | awk '{print $NF}' || true)
    nsd=$(grep -m1 "Average NSD" "$log" 2>/dev/null | awk '{print $NF}' || true)

    printf "%-20s %-12s %-12s %s\n" "$run_name" "${dsc:-FAILED}" "${nsd:-FAILED}" "$params"
  
  done | sort -k2,2gr
} > "$summary"

cat "$summary"