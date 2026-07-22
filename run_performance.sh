export LD_PRELOAD=${CONDA_PREFIX}/lib/libiomp5.so:${CONDA_PREFIX}/lib/libtcmalloc.so
export ONEDNN_CACHE_CONTEXT_UNSAFE=1

CPU_NAME=$(lscpu | grep "Model name" | head -n 1 | awk -F: '{print $2}' | xargs)
echo "Running on CPU: ${CPU_NAME}"

rm -rf /tmp/torchinductor_`whoami`/* # clear Inductor cache
physical_cpus=$(lscpu -p=CPU,CORE,SOCKET | awk -F, '!/^#/ { key=$2 "-" $3; if (!(key in seen)) { seen[key]=1; cpus = cpus (cpus ? "," : "") $1 } } END { print cpus }')
numa_aware_aoti="${NUMA_AWARE_AOTI:-0}"
socket_aware_aoti="${SOCKET_AWARE_AOTI:-1}"
model_list="bert-large-uncased distilbert-base-uncased xlm-roberta-base"
extra_args="--aoti --profile --warmup 100 --active 200"
if [[ "${numa_aware_aoti}" == "1" ]]; then
    extra_args="${extra_args} --numa-aware-aoti"
fi
if [[ "${socket_aware_aoti}" == "1" ]]; then
    extra_args="${extra_args} --socket-aware-aoti"
fi
cases=(
    "--quant-mode none"
    "--quant-mode none --autocast"
    "--quant-mode smooth-dynamic --autocast"
    "--quant-mode smooth-static --autocast"
    # "--quant-mode smooth-dynamic" # uncomment these lines to run without autocast
    # "--quant-mode smooth-static"
)
for model in ${model_list}; do
    for case in "${cases[@]}"; do
        echo "Running ${model} with case: ${case}"
        taskset -c "${physical_cpus}" python benchmark_performance.py --cpu-name "${CPU_NAME}" --model ${model} ${case} ${extra_args}
    done
done

