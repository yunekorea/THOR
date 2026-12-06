#!/bin/zsh
#
# run_local_open.sh -- run_local.sh preset 1 (1 stream / 1 worker, 8 threads,
# worker on NUMA node 0) with THOR_Local_BS.py replaced by the OPEN-SOURCE
# bootstrap service (desilo-fhe-open: build/thor_open_bs). THOR_Local_Main.py
# runs unmodified through bs_capture/run_main_open.py, which also records the
# final logits and every bootstrap's error.
#
#   ./bs_capture/run_local_open.sh [run dir]       (default bs_capture/e2e_open_<stamp>)
#
# Everything lands in the run dir: bs.log, bs.csv, main.log, calls.jsonl,
# msg/, logits_s0.npy, local_parallel_result.json, summary.txt and DONE (exit codes).
# drop_caches runs only if passwordless sudo works; it does not affect
# bootstrap time or accuracy, only the first-touch read of keys and weights.

THOR_DIR="/mnt/nvmf/THOR_test/THOR"
VENV_PYTHON="/home/yunekorea/.venv/314THOR/bin/python"
HF_CACHE="/home/yunekorea/.cache/huggingface"
OPEN_BS="/home/yunekorea/desilo-fhe-open/build/thor_open_bs"
KEYS="keys_desilo/default"
SOCK="/tmp/thor_open_bs.sock"
BS_THREADS=8
BS_NODE=0
IB_DEV="rocep59s0"

cd "${THOR_DIR}" || exit 1
RUN=${1:-bs_capture/e2e_open_$(date +%Y%m%d_%H%M%S)}
mkdir -p "${RUN}"
exec > >(tee -a "${RUN}/run.log") 2>&1
echo "run dir: ${THOR_DIR}/${RUN}"
echo "started: $(date)"

if sudo -n true 2>/dev/null; then
    sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches' && echo "page cache dropped"
else
    echo "no passwordless sudo: page cache NOT dropped"
fi

CTR="/sys/class/infiniband/${IB_DEV}/ports/1/counters"
read_ctr() { cat "${CTR}/$1" 2>/dev/null || echo 0; }
RX_0=$(read_ctr port_rcv_data); TX_0=$(read_ctr port_xmit_data)
zmodload zsh/datetime
T0=${EPOCHREALTIME}

numactl --cpunodebind=${BS_NODE} --membind=${BS_NODE} \
    "${OPEN_BS}" --keys-dir "${KEYS}" --sock "${SOCK}" --threads ${BS_THREADS} \
    --exit-on-disconnect --bootstrap-log "${RUN}/bs.csv" > "${RUN}/bs.log" 2>&1 &
BS_PID=$!
until grep -q "Bootstrap service ready" "${RUN}/bs.log" 2>/dev/null; do
    if ! kill -0 ${BS_PID} 2>/dev/null; then
        echo "thor_open_bs exited during init:"; cat "${RUN}/bs.log"
        echo "bs_init_failed" > "${RUN}/DONE"; exit 1
    fi
    sleep 1
done
T1=${EPOCHREALTIME}
echo "open bootstrap service ready after $(printf '%.1f' $((T1 - T0)))s"

HF_HOME="${HF_CACHE}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
    "${VENV_PYTHON}" bs_capture/run_main_open.py --streams 1 --sock "${SOCK}" \
    --output-dir "${RUN}" --dataset-path ./datasets/mrpc > "${RUN}/main.log" 2>&1
MAIN_STATUS=$?
T2=${EPOCHREALTIME}
echo "Main exited ${MAIN_STATUS} after $(printf '%.1f' $((T2 - T1)))s"

for i in {1..60}; do kill -0 ${BS_PID} 2>/dev/null || break; sleep 1; done
kill ${BS_PID} 2>/dev/null
wait ${BS_PID} 2>/dev/null
BS_STATUS=$?
grep -A3 "^Received" "${RUN}/bs.log"

RX_2=$(read_ctr port_rcv_data); TX_2=$(read_ctr port_xmit_data)
echo "NVMe-oF NIC traffic: RX $(( (RX_2 - RX_0) * 4 / 1048576 )) MiB, TX $(( (TX_2 - TX_0) * 4 / 1048576 )) MiB"
echo "total $(printf '%.1f' $((T2 - T0)))s"

"${VENV_PYTHON}" bs_capture/e2e_summary.py "${RUN}" > "${RUN}/summary.txt" 2>&1
cat "${RUN}/summary.txt"
echo "main=${MAIN_STATUS} bs=${BS_STATUS} finished=$(date)" > "${RUN}/DONE"
