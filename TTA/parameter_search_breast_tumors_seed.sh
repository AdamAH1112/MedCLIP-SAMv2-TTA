set -e


DATASET=${1:?usage: bash TTA/parameter_search_breast_tumors_seed.sh data/breast_tumors}

#make directory to save the parameter search
mkdir -p TTA/logs/breast/seed/

# try multiple combinations of parameters
seed_list=(
  12
  0
  42
  65
  89
)


for seed in "${seed_list[@]}"; do
  params="identity"
  echo "Running seed : $seed"

  #clean all images directories
  rm -rf "${DATASET}/TTA/test_images"
  rm -rf "saliency_map_outputs/${DATASET}/TTA/test_masks"
  rm -rf "coarse_outputs/${DATASET}/TTA/test_masks"
  rm -rf "coarse_outputs/${DATASET}/TTA/avg_test_masks"
  rm -rf "sam_outputs/${DATASET}/TTA/test_masks"


  bash TTA/zeroshot_breast_tumors_TTA_saliency.sh $DATASET "${params}" $seed 2>&1 | tee "TTA/logs/breast/seed/${seed}.log"
done


summary="TTA/logs/breast/seed/summary.txt"
{
  printf "%-20s %-12s %-12s %s\n" "run" "DSC" "NSD" "transforms"
  for item in "${search_list[@]}"; do
    run_name="${item%%:*}"
    params="${item#*:}"
    log="TTA/logs/breast/seed/${run_name}.log"

    dsc=$(grep -m1 "Average DSC" "$log" 2>/dev/null | awk '{print $NF}' || true)
    nsd=$(grep -m1 "Average NSD" "$log" 2>/dev/null | awk '{print $NF}' || true)

    printf "%-20s %-12s %-12s %s\n" "$run_name" "${dsc:-FAILED}" "${nsd:-FAILED}" "$params"
  
  done | sort -k2,2gr
} > "$summary"

cat "$summary"