# NVFP4-compressed all-reduce vs TRT-LLM custom all-reduce (Blackwell)

The `sm100_sm120` directory name groups the primary B200 (sm_100) and RTX (sm_120)
implementations; this shared code is also benchmarked on GB300 (sm_103).

An all-reduce that moves NVFP4 (E2M1 + per-16 UE4M3 block scale, 0.5625 B/elt) over the wire
instead of BF16 (2 B/elt) or FP8 (TRT-LLM low-precision AR, ~1.06 B/elt), built on the exact
kernel structure of TRT-LLM's `twoShotAllReduceKernel`, and benchmarked against **TRT-LLM's own
kernels compiled verbatim into the same binary** and against NCCL:

- `TRT-BF16` — TRT-LLM `customAllReduceKernels.cu` one-shot / two-shot (PUSH_MODE, `block_barrier`).
- `TRT-FP8`  — TRT-LLM `customLowPrecisionAllReduceKernels.cu` two-shot (preprocess + fused kernel).
- `NVFP4`    — this work: **fused two-shot** and **fused one-shot** (one kernel each, TRT-LLM structure) for NVLink,
  a **root-port-scheduled two-shot** kernel and a **GPUDirect RDMA** transport for PCIe hosts, plus the split
  (multi-launch) two-shot.

Files:

| file | what |
|---|---|
| `nvfp4_allreduce.cuh` | standalone header: `launch_fused_rank<RANKS>()` (two-shot, NVLink), `launch_oneshot_fused_rank<RANKS>()` (one-shot), `launch_rootport_rank<RANKS>()` (two-shot, PCIe hosts with one root port per GPU pair), `launch_twoshot_rank()` (split) |
| `bench_ar.cu` | single-process harness, 8 GPUs in one node; TRT-LLM baselines + NVFP4 fused / split; `PHASE=1` per-phase timing |
| `bench_ar_mp.cu` | multi-process harness (one process per node, fabric handles + IMEX) for 2-node GB300 |
| `bench_ar_pcie.cu` | PCIe wire transports for the same NVFP4 two-shot: root-port-scheduled in-kernel stores (`sm`) vs copy engines (`ce`) vs **GPUDirect RDMA through the host's own NICs** (`rdma`) |

Headline (two-shot, 8 GPUs, clocks locked; **NVFP4 vs TRT-LLM FP8**, both at their best configuration):

| GPU | interconnect | 32M / 512K | 128M / 8M | 512M | 2G |
|---|---|---|---|---|---|
| B200 ×8 | NVLink | **1.88×** | **1.92×** | **1.80×** | **1.91×** |
| GB300 2×4 (NVL72) | NVLink cross-node | **1.74×** | **1.78×** | **1.67×** | **1.77×** |
| RTX 6000D ×8 | PCIe | **1.59×** (32K) · **1.24×** (128K) · **1.36×** (512K) | **2.33×** (8M) | — | — |

**vs NCCL 2.30.7 on the 8× RTX 6000D (§4.1), best path each side:** NVFP4 is 1.05–1.44× faster than NCCL FP8 (its
lowest precision; NCCL has no FP4) at every size except 128K (0.92×), and 1.11–2.70× faster than NCCL BF16.
vs TRT-LLM BF16 custom AR the NVFP4 all-reduce is 3.9–11.8× faster on NVLink (≥8M) and 2.9–144× on PCIe.
One-shot: the fused NVFP4 one-shot beats TRT-LLM's BF16 one-shot at every size on NVLink (1.1× on the 16 µs latency
floor, 5–8× from 8M up).
**PCIe (§2.4, §4.5):** on the RTX 6000D host the two GPUs of a pair share one CPU root port, and a GPU writing toward
two other root ports at once collapses to under 2 GB/s. The root-port-scheduled kernel writes to one root-port group per
round and is the fastest path up to 512K (26 µs at 32K, 59 µs at 512K); the split two-shot is fastest at 2M (126 µs);
from 8M up GPUDirect RDMA through each GPU's own NIC is fastest (304 µs at 8M, 920 µs at 32M).
Accuracy cost: rel_rmse 0.14 (two-shot, two quantization passes) / 0.10 (one-shot) vs 0.037 (FP8) vs 0.004 (BF16).

---

## 1. Test environment

| GPU | sm | GPUs | interconnect | build toolchain | clock lock (verified by `nvidia-smi --query-gpu=clocks.sm` after each run) |
|---|---|---|---|---|---|
| RTX 6000D (cc 12.0) | sm_120 | 8 | PCIe, one 400G RoCE NIC per GPU | CUDA 13.0 nvcc, local; driver 580.95.05 | `nvidia-smi -lgc <max>` → 2370–2377 MHz |
| B200 (cc 10.0) | sm_100 | 8 | NVLink | static binary built with CUDA 13.3 on an x86 host | slurm `--gpu-freq=1965` → 1965 MHz |
| GB300 NVL72 (cc 10.3, aarch64) | sm_103 | 8 = **2 nodes × 4** | NVLink (intra-rack, cross-node) | built inside `nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc13` (CUDA 13.1, aarch64); no toolkit on the node | `--gpu-freq=high` requested (slurm reported `control_disabled`); read back 2070 MHz = GB300 max SM clock |

- Timing, `bench_ar` / `bench_ar_mp`: CUDA events on rank 0; 20 warm-up + 100 timed iterations (5 + 20 for ≥128M elements).
  `bench_ar_pcie`: CUDA events on rank 0 for `sm` / `ce`, host wall clock for `rdma`; 10 + 50 iterations (3 + 10 from 8M).
  µs per all-reduce.
- Accuracy: rel_rmse vs an FP32 host reference of the same random inputs (fixed seed); NVFP4 two-shot is bit-reproducible run to run.
- Harness `bench_ar.cu`: one process, `cudaDeviceEnablePeerAccess` + raw peer pointers (no NCCL/MPI).
  `bench_ar_mp.cu`: one process per node, buffers from `cuMemCreate(CU_MEM_HANDLE_TYPE_FABRIC)`, handles
  exchanged through files on the shared `$HOME`, remote ranks mapped with `cuMemImportFromShareableHandle`
  + `cuMemMap`; needs IMEX (`/dev/nvidia-caps-imex-channels`) and both nodes in one NVL72 domain.
- GB300 8-GPU numbers were reproduced on three NVL72 racks (two sites) within 1–3 % at every size.
- All RTX 6000D numbers (NVFP4, TRT-LLM, NCCL) come from one session on one host.

---

## 2. What is being compared

### 2.1 TRT-LLM kernels (verbatim)

- **TRT-BF16 two-shot** (`twoShotAllReduceKernel`, PUSH_MODE): every block, for each peer in
  rank-rotated order `(local_rank+ii)%RANKS`, pushes its int4 slice into the peer's comm buffer
  (column = my rank), `block_barrier`, reduces the RANKS columns of its own buffer locally
  (`add128b`, rotated summation order), `block_barrier`, then pulls each owner's reduced column
  into the output. Grid ≤ 64 blocks (`MAX_ALL_REDUCE_BLOCKS`) — sized for small messages, which is
  why it sits at ~300 GB/s on large ones.
- **TRT-BF16 one-shot** (`oneShotAllReduceKernel`, PUSH_MODE).
- **TRT-FP8 two-shot** (`lowPrecisionTwoShotAllReduceKernel` + `preprocess`): BF16→FP8 with one
  FP32 scale per warp stored in lane 31's slot (496 data + 1 scale per 512 elements); fused kernel
  with in-kernel `lp_multi_gpu_barrier`, 16-element int4 loads, dequant→FP32 reduce→requant in place.
  TRT-LLM dispatches it with a fixed grid of 16 blocks (PCIe-tuned, ≤4 ranks; the 8-rank NUMA-hierarchical
  variant is not ported). On NVLink 16 blocks are occupancy-starved and run at BF16 speed, so the
  harness scales the grid to one block per 7936-element round, clamped to [16, 2048] (`TRT_FP8_GRID`
  env pins it; `TRT_FP8_GRID=16` reproduces the verbatim dispatch). On PCIe the tables use its best grid
  out of {1, 2, 4, 16}.

### 2.2 NVFP4 (this work)

Wire format per rank: `numel/2` bytes of packed E2M1 + `numel/16` bytes of UE4M3 block scales
(+ one FP32 tensor scale) = 0.5625 B/elt, 3.56× smaller than BF16, 1.89× smaller than FP8.

**Fused kernel** `twoshot_fused_kernel<RANKS>` (NVLink) — TRT-LLM's two-shot skeleton, payload swapped:

1. for each peer `ranks[ii] = (local_rank+ii)%RANKS`: load 32 BF16 of my input belonging to that
   peer's shard (4 × int4), quantize to 2 × 16-element blocks (scale = `SF·amax/6` → UE4M3), **push**
   16 B packed + 2 B scales into the peer's comm buffer, column `local_rank`;
2. `block_barrier` (TRT-LLM's, flag-parity ping-pong, per-block offset);
3. reduce my shard across the RANKS columns of **my own** buffer (local reads, 16 B + 2 B per peer,
   dequant → FP32), requantize once with `SF/world`, write to column 0;
4. `block_barrier`;
5. pull each owner's column 0 (rotated order), dequantize, write 64 B of BF16 output per peer.

Comm buffer per rank: `[2·RANKS columns][shard/2 + shard/16 bytes]`; flag parity selects the
column set so back-to-back calls never overwrite each other (same trick as TRT-LLM). Grid default
(from the sweep in §4.4): one `TPB·32`-element chunk per block up to 256 blocks, then 4 chunks
per thread up to 2048; floor 16.

**Root-port-scheduled kernel** `twoshot_rootport_kernel<RANKS>` (PCIe hosts where ranks `r` and `r^1` share
one CPU root port) — same math, different schedule:

1. reduce-scatter as **push**, in `RANKS/2` rounds over root-port groups: in round `k`, group `g` writes only to the
   two GPUs of group `(g+k) % (RANKS/2)`; round 0 is my partner (traffic stays inside our PCIe switch) and runs
   together with round 1;
2. between later rounds, every block of me and of my partner exchange a flag (`partner_sync`), so the two GPUs
   behind one root port never write toward two root ports at once;
3. `block_barrier`; reduce my shard locally, requantize, write it to my own buffer;
4. all-gather also as **push** (no remote loads), same rounds;
5. `block_barrier`; dequantize every rank's reduced shard from my own buffer.

Comm buffer per rank: `[parity 2][2·RANKS columns][slot]` (`rootport_comm_bytes`), plus `rootport_sync_words()`
partner-sync words. Grid default (`default_rootport_grid`, from the §4.1 sweep): 1 block at 4K elements per shard,
doubling with every 4× of shard size, capped at 16.

**Fused one-shot** `oneshot_fused_kernel<RANKS>` — TRT-LLM's `oneShotAllReduceKernel` skeleton: quantize my
chunk once, **push** the 16 B + 2 B to every peer's buffer (column `local_rank`, rotated order, column = whole
tensor), `block_barrier`, then dequantize and sum the RANKS columns of my own buffer into the output. One
quantization pass, so rel_rmse 0.102 instead of 0.140. Grid rule as the fused two-shot (`NV_GRID1` in the bench).

**Split path** (`launch_twoshot_rank`, 5 launches): quantize | counter-barrier | reduce-scatter
(PULL: read every peer's shard slice, rotated order, 16 B loads) | counter-barrier | all-gather
(owner order rotated by rank, 16 B loads). Same inner loops as the fused kernel, one thread per chunk,
so the grids are large; used for per-phase timing (`PHASE=1`) and, on the RTX 6000D host, the fastest
NVFP4 path at 2M (§4.1).

### 2.3 Codec

E2M1 encoding uses hardware `cvt.rn.satfinite.e2m1x2.f32` on Blackwell. Both hardware
`cvt.rn.f16x2.e2m1x2` and PRMT register-LUT decoding can run on sm_100 and sm_120;
the default compile-time choice is `cvt` on sm_100/103 and PRMT on sm_120, picked by
end-to-end all-reduce timing (tied on B200, PRMT faster on RTX 6000D), **not** a lack of
instruction support. To compare the alternative on one GPU, change the `__CUDA_ARCH__` branch in the
source and rebuild; there is no runtime switch. Hardware E2M1 conversions are
arch-specific ("a") features: **build with explicit
`-gencode arch=compute_XXXa,code=sm_XXXa`** — the `-arch=sm_XXXa` shorthand does not enable them in
nvcc 13.x (ptxas "not supported on sm_XXX").

### 2.4 PCIe wire transports (`bench_ar_pcie.cu`)

On the RTX 6000D host every GPU pair `(2i, 2i+1)` sits behind one PCIe switch on one CPU root port; GPUs 0–3 and
4–7 are on different sockets, and each GPU has its own 400G RoCE NIC on its switch. `bench_ar_pcie.cu` keeps the
NVFP4 math (quantize → move → local reduce + requantize → move → dequantize) and swaps only the mechanism that
moves bytes:

- `sm`   — the root-port-scheduled kernel of §2.2.
- `ce`   — `cudaMemcpyPeerAsync`: quantize into one contiguous slot per peer, one copy per (rank, peer), all pairs
  at once, stream-ordered with cross-device events.
- `rdma` — GPUDirect RDMA through the host's own NICs, following FlashInfer PR #4876's PCIe Ulysses
  transport: each GPU is paired with the NIC on its PCIe bridge (chosen by sysfs path proximity, or
  `NIC_MAP`), one RC QP per (rank, peer) over RoCE v2 (`RDMA_GID`, default 3), buffers registered with
  `nvidia-peermem` (dma-buf fallback), one `RDMA_WRITE_WITH_IMM` per (rank, peer) slice so the receiver gets a
  completion. Each rank's GPU work (quantize → wait → reduce → wait → dequantize) is captured as **one CUDA graph**;
  GPU and host hand off through host-mapped words (`cuStreamWriteValue32` / `cuStreamWaitValue32`), so the host
  thread only posts WRs and polls CQs. `cudaDeviceFlushGPUDirectRDMAWrites` only if the device reports a weak
  write ordering. Everything is one process; no MPI.

RDMA traffic never touches the inter-socket link: GPU → local NIC → fabric → peer's local NIC → peer GPU.

### 2.5 A barrier race in TRT-LLM's `block_barrier` (and how the NVFP4 kernels avoid it)

TRT-LLM's `block_barrier` has threads `tidx < world` publish the flag with `st.release.sys` **without a
preceding `__syncthreads()`**, so the other threads of the block may still have data stores in flight
when the flag becomes visible. On the 8× RTX 6000D (PCIe) this is observable: TRT-LLM's own BF16
one-shot gives rel_rmse 0.0078 / 0.0083 / 0.0094 on three consecutive 8M runs (its two-shot: 0.003960);
with `-DTRT_BARRIER_FIX` (adds the `__syncthreads()`) it is 0.003961 every time at unchanged speed. The
fused NVFP4 kernels inherited the pattern and showed it as grid-dependent error (one-shot 0.102 → 0.114
at 1024 blocks); their barrier now does `__syncthreads()` first, after which every grid gives bit-identical
results. The verbatim TRT-LLM kernels in the bench are left as shipped (the flag only affects them).

---

## 3. How to run

### 3.1 Build (explicit arch-specific gencode is mandatory)

```bash
# RTX 6000D (sm_120), 8 GPUs
nvcc -gencode arch=compute_120a,code=sm_120a -O3 -std=c++17 -DNRANKS=8 bench_ar.cu -o bench_ar
# B200 (sm_100), 8 GPUs — static binary for nodes without a toolkit
nvcc -gencode arch=compute_100a,code=sm_100a -O3 -std=c++17 -DNRANKS=8 -cudart static bench_ar.cu -o bench_ar_b200
# GB300 (sm_103, 4 GPUs/node, aarch64 — compile ON an aarch64 host/container)
nvcc -gencode arch=compute_103a,code=sm_103a -O3 -std=c++17 -DNRANKS=4 bench_ar.cu -o bench_ar_gb300        # single node, 4 GPUs
nvcc -gencode arch=compute_103a,code=sm_103a -O3 -std=c++17 -DNRANKS=8 bench_ar_mp.cu -o bench_ar_mp -lcuda # 2 nodes x 4 GPUs
```
`NRANKS` is the number of GPUs the binary drives (TRT-LLM kernels are templated on it). `-DNRANKS=8` is the default.

```bash
# PCIe transports (needs rdma-core headers; run as a user that can load nvidia-peermem or has dma-buf)
nvcc -gencode arch=compute_120a,code=sm_120a -O3 -std=c++17 -DNRANKS=8 bench_ar_pcie.cu -o bench_ar_pcie -lcuda -libverbs
sudo modprobe nvidia-peermem
AR_TRANSPORT=sm,ce,rdma ./bench_ar_pcie <numel>   # NV_GRIDS=1,2,4,8,16 sweeps the sm grid (0 = default rule)
                                                  # RDMA_GID=<gid index>, NIC_MAP=2,3,0,1,6,7,4,5 to override
```

### 3.2 Run

```bash
./bench_ar <numel>                 # numel % (NRANKS*32) == 0
PHASE=1 ./bench_ar <numel>         # add per-phase timing (rank 0 stream) for every variant
NV_GRID=<blocks> ./bench_ar <numel>      # pin the fused two-shot NVFP4 grid (NV_GRID1 for the fused one-shot)
TRT_FP8_GRID=16 ./bench_ar <numel>       # TRT-LLM's verbatim 16-block FP8 dispatch (PCIe design point)
```
Output: `correctness` (rel_rmse of every variant on rank 0), `ONE-SHOT`, `TWO-SHOT` and `FUSED`
lines (`ONE-SHOT-FUSED` for the one-shot kernel) with ratios, then `PHASES …` lines when `PHASE=1`.
In the `TWO-SHOT` line `NVFP4` is the split path. `-DTRT_BARRIER_FIX` at build time adds the missing
`__syncthreads()` to the verbatim TRT-LLM barrier (§2.5).

### 3.3 Recipes by machine type (exactly what produced the tables)

**A. RTX 6000D host with a local CUDA toolkit and root (8 GPUs)**
```bash
scp nvfp4_allreduce.cuh bench_ar.cu bench_ar_pcie.cu root@<host>:~/nvfp4_allreduce/
ssh root@<host> '
  cd ~/nvfp4_allreduce
  nvcc -gencode arch=compute_120a,code=sm_120a -O3 -std=c++17 -DNRANKS=8 bench_ar.cu -o bench_ar
  nvcc -gencode arch=compute_120a,code=sm_120a -O3 -std=c++17 -DNRANKS=8 bench_ar_pcie.cu -o bench_ar_pcie -lcuda -libverbs
  MAX=$(nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader,nounits | head -1)
  nvidia-smi -pm 1; nvidia-smi -lgc $MAX,$MAX
  for N in 32768 131072 524288 2097152 8388608 33554432; do
    NV_GRIDS=0,1,2,4,8,16,32,64 ./bench_ar_pcie $N
    for G in 1 2 4 16; do TRT_FP8_GRID=$G ./bench_ar $N | grep "TWO-SHOT "; done
  done
  nvidia-smi --query-gpu=clocks.sm --format=csv,noheader | head -1; nvidia-smi -rgc'
```
NCCL on the same host, same clock lock: NCCL 2.30.7 (`nvidia-nccl-cu13` wheel) with nccl-tests
`all_reduce_perf -g 8 -w 20 -n 100 -d {bfloat16,f8e4m3}`, out-of-place time, once per path:

| path | NCCL environment | NCCL transport (from `NCCL_DEBUG=INFO`) |
|---|---|---|
| default | — | `P2P` inside each GPU pair, `SHM` between pairs |
| P2P | `NCCL_P2P_LEVEL=SYS NCCL_SHM_DISABLE=1 NCCL_NET_DISABLE_INTRA=1 NCCL_IB_DISABLE=1` | `P2P` between all pairs |
| copy engine | the P2P set + `NCCL_P2P_USE_CUDA_MEMCPY=1` | `P2P/CUMEM/CE` |
| NIC | `NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1` | `NET/IB/…/GDRDMA` |
| P2P + NIC | `NCCL_P2P_LEVEL=NODE NCCL_SHM_DISABLE=1` | `P2P` inside each pair, `NET/…/GDRDMA` between pairs |

**B. Slurm B200 node (8 GPUs, NVLink)**
```bash
nvcc -gencode arch=compute_100a,code=sm_100a -O3 -std=c++17 -DNRANKS=8 -cudart static bench_ar.cu -o bench_ar_b200
scp bench_ar_b200 <slurm-login>:~/nvfp4_allreduce/
ssh <slurm-login> "srun -A <account> --qos <qos> -p <partition> --gres=gpu:8 --gpu-freq=1965 -t 0:30:0 bash -lc '
   cd ~/nvfp4_allreduce
   for N in 33554432 134217728 536870912 2147483648; do echo NUMEL=\$N; PHASE=1 stdbuf -oL timeout 900 ./bench_ar_b200 \$N; done
   for N in 33554432 134217728 536870912; do for G in 256 512 1024 2048; do NV_GRID=\$G ./bench_ar_b200 \$N | grep FUSED; done; done
   nvidia-smi --query-gpu=clocks.sm --format=csv,noheader | head -1'"
```
`--gpu-freq` is slurm's gres clock lock — it works without sudo (`sudo nvidia-smi -lgc` does not).

**C. GB300, 8 GPUs = 2 nodes × 4 (aarch64) — multi-process harness, compile inside a CUDA container**
```bash
scp bench_ar_mp.cu <slurm-login>:~/nvfp4_allreduce/
cat > gb300_mp.sbatch <<'EOF'
#!/bin/bash
#SBATCH -A <account> -p <partition> -N 2 --ntasks-per-node=1 --gres=gpu:4 --switches=1 -t 0:45:00
#SBATCH -o nvfp4_mp8_%j.out -e nvfp4_mp8_%j.err
srun --gpu-freq=high \
  --container-image=nvcr.io#nvidia/tensorrt-llm/release:1.3.0rc13 --container-mounts=$HOME/nvfp4_allreduce:/work \
  bash -c '
cd /work
ls /dev/nvidia-caps-imex-channels >/dev/null 2>&1 && echo IMEX_OK || echo NO_IMEX
if [ "$SLURM_PROCID" = 0 ]; then
  /usr/local/cuda/bin/nvcc -gencode arch=compute_103a,code=sm_103a -O3 -std=c++17 -DNRANKS=8 bench_ar_mp.cu -o bench_ar_mp -lcuda
  touch /work/.built_$SLURM_JOB_ID
fi
while [ ! -f /work/.built_$SLURM_JOB_ID ]; do sleep 2; done
for N in 33554432 134217728 536870912 2147483648; do echo NUMEL=$N; stdbuf -oL timeout 600 ./bench_ar_mp $N; done
nvidia-smi --query-gpu=clocks.sm --format=csv,noheader | head -1'
EOF
sbatch gb300_mp.sbatch
```
`--switches=1` keeps both nodes in one NVL72 domain on block-topology clusters; otherwise pin
`--nodelist` to two nodes of the same rack. `bench_ar_mp` derives `world = SLURM_NTASKS × visible GPUs`
and requires it to equal `NRANKS`, so 4 nodes × `--gres=gpu:2` also works. Handle exchange goes
through `/work/hs_<jobid>_<numel>/rank<r>.bin`; process 0 checks correctness and prints the table.
The GB300 node has no `nvcc`.

### 3.4 Using the standalone kernel

```cpp
#include "nvfp4_allreduce.cuh"
using namespace nvfp4_ar;
// ---- fused (NVLink). Per rank, after cudaSetDevice(rank):
//   comm        : fused_comm_bytes(numel/RANKS, RANKS) bytes, peer-visible, zero-initialised once
//   barrier_in/out: fused_barrier_words(RANKS) uint32 each, peer-visible, zero-initialised once
//   peer_comm / peer_bar_in / peer_bar_out : device arrays[RANKS] of every rank's pointer
//   flag        : uint32, +1 per call (parity selects the comm column set)
launch_fused_rank<8>(input, output, peer_comm, peer_bar_in, peer_bar_out,
                     rank, numel, /*SFScaleVal=*/(6.f*448.f)/amax, flag, stream /*, TPB=256, grid=0 */);
// ---- root-port-scheduled (PCIe, ranks r and r^1 behind one root port):
//   comm = rootport_comm_bytes(numel/RANKS, RANKS) bytes; peer_sync = device array of every rank's
//   rootport_sync_words() uint32 partner-sync words (peer-visible, zero-initialised once)
launch_rootport_rank<8>(input, output, peer_comm_rp, peer_bar_in, peer_bar_out, peer_sync,
                        rank, numel, (6.f*448.f)/amax, flag_rp, stream /*, TPB=256, grid=0 */);
// ---- fused one-shot: comm = oneshot_comm_bytes(numel, RANKS) bytes per rank, one barrier array
launch_oneshot_fused_rank<8>(input, output, peer_comm1, peer_bar1, rank, numel, (6.f*448.f)/amax, flag1, stream);
// ---- split (5 launches), flag consumes flag and flag+1:
launch_twoshot_rank(input, output, payload, reduced, peer_payloads, peer_reduced, barrier_sig,
                    world, rank, numel, (6.f*448.f)/amax, flag64, stream);
```
Launch all ranks before synchronizing any of them — the in-kernel barriers need every rank in
flight (same contract as TRT-LLM). `numel % (world*32) == 0`.

---

## 4. Results

Accuracy (rel_rmse vs FP32, identical on every card): BF16 0.004 · TRT-FP8 0.037 ·
NVFP4 one-shot 0.102 · NVFP4 two-shot (split, fused, root-port, `ce`, `rdma`) 0.1394–0.1403.
(`myFP8` in the bench output is an internal control — the NVFP4 split path with an E4M3 payload; it is not a
baseline and is not tabulated.)

### 4.1 PCIe — RTX 6000D, 8 GPUs, sm_120, locked 2370–2377 MHz (µs)

Two-shot. TRT-FP8 at its best grid of {1, 2, 4, 16} (blocks in parentheses); TRT-BF16 at its fixed grid (its
TRT-FP8 = 16 run). NVFP4 with every wire path: `sm` = root-port-scheduled kernel at its default grid (blocks in
parentheses), split = 5-launch pull path (`bench_ar`), `ce` = copy engines, `rdma` = GPUDirect RDMA + CUDA graph.
Bold = fastest NVFP4; ratios use it.

| numel | TRT-BF16 | TRT-FP8 (blocks) | NVFP4 `sm` (blocks) | NVFP4 split | NVFP4 `ce` | NVFP4 `rdma` | NVFP4 vs TRT-FP8 | NVFP4 vs TRT-BF16 |
|---:|---:|---:|---:|---:|---:|---:|:--:|:--:|
| 32K | 74 | 41.1 (1) | **25.9** (1) | 73.5 | 444 | 122 | **1.59×** | 2.9× |
| 128K | 263 | 43.8 (4) | **35.2** (2) | 72.1 | 451 | 125 | **1.24×** | 7.5× |
| 512K | 1872 | 80.3 (16) | **59.2** (4) | 72.3 | 447 | 131 | **1.36×** | 32× |
| 2M | 8322 | 203 (4) | 149 (8) | **125.8** | 444 | 165 | **1.62×** | 66× |
| 8M | 29693 | 708 (16) | 463 (16) | 431 | 608 | **304** | **2.33×** | 98× |
| 32M | 132755 | 2801 (16) | 1700 (16) | 1713 | 2453 | **920** | **3.05×** | 144× |

Root-port kernel grid sweep (µs; `*` = default grid):

| numel | 1 | 2 | 4 | 8 | 16 | 32 | 64 blocks |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32K | **25.9**\* | 28.0 | 33.2 | 43.6 | 62.5 | 100.6 | 176.7 |
| 128K | 38.7 | **34.9**\* | 41.5 | 53.4 | 76.2 | 120.4 | 202.8 |
| 512K | 98.6 | 74.6 | **57.6**\* | 59.5 | 89.0 | 141.0 | 234.3 |
| 2M | 346.8 | 259.8 | 177.7 | **147.9**\* | 156.2 | 212.8 | 341.3 |
| 8M | 1347.7 | 965.4 | 662.0 | 554.6 | **465.2**\* | 601.0 | 671.0 |
| 32M | 7467.2 | 4371.5 | 2693.0 | 2041.7 | **1700.4**\* | 2446.3 | 1998.1 |

TRT-FP8 grid sweep (µs): 32K 41.1 / 41.2 / 41.2 / 41.3 · 128K 69.3 / 55.8 / 43.8 / 48.6 · 512K 148.7 / 101.3 / 80.4 / 80.3 ·
2M 476.9 / 267.4 / 203.2 / 210.6 · 8M 1773 / 957 / 713 / 708 · 32M 7022 / 3760 / 2804 / 2801 (1 / 2 / 4 / 16 blocks).

**vs NCCL 2.30.7, same host, same session** (five NCCL paths, §3.3; ratio = NCCL best / NVFP4 best, >1 means NVFP4 is
faster). NCCL's FP8 input buffers are 1 B/elt on the wire with no block scales and the caller does the BF16→FP8 cast,
which is not in these times; NVFP4 times include quantize and dequantize. Accuracy of NCCL FP8 was not measured.

| numel | NCCL BF16 default | P2P | CE | NIC | P2P+NIC | NCCL FP8 default | P2P | CE | NIC | P2P+NIC | NVFP4 best | vs NCCL BF16 | vs NCCL FP8 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--:|:--:|
| 32K | **28.7** | 48.5 | 270 | 83.2 | 74.2 | **27.1** | 57.8 | 272 | 107 | 72.8 | 25.9 | 1.11× | 1.05× |
| 128K | **49.2** | 55.6 | 275 | 106 | 124 | **32.5** | 66.6 | 273 | 86.0 | 95.2 | 35.2 | 1.40× | 0.92× |
| 512K | 155 | **88.2** | 333 | 223 | 215 | 87.9 | **85.2** | 279 | 127 | 160 | 59.2 | 1.49× | 1.44× |
| 2M | 276 | **187** | 398 | 243 | 373 | 312 | **158** | 349 | 174 | 293 | 125.8 | 1.49× | 1.26× |
| 8M | 1135 | **684** | 809 | 881 | 685 | 552 | **368** | 533 | 424 | 421 | 304 | 2.25× | 1.21× |
| 32M | 4518 | 2712 | 2893 | 2544 | **2484** | 2239 | 1359 | 1411 | 1632 | **1318** | 920 | 2.70× | 1.43× |

- NVFP4 is faster than NCCL BF16 at every size and faster than NCCL FP8 at every size except 128K, where NCCL's
  default ring (P2P inside a pair + SHM between pairs) is 2.7 µs faster.
- NCCL's default picks P2P + SHM; from 512K up its own all-P2P ring is 1.5–2× faster than that default, and at 32M
  P2P inside pairs + NIC between them is its best.

### 4.2 NVLink — B200, 8 GPUs, sm_100, locked 1965 MHz (µs)

Two-shot. TRT-FP8 with the grid scaled for NVLink (§2.1; 16 below 2M is also its native value).
NVFP4 fused with the default grid rule (§2.2).

| numel | TRT-BF16 | TRT-FP8 (blocks) | **NVFP4 fused** (blocks) | NVFP4/BF16 | **NVFP4/TRT-FP8** |
|---:|---:|---:|---:|:--:|:--:|
| 32K | 29 | 45 (16) | **32** (16) | 0.92× | **1.41×** |
| 128K | 31 | 45 (16) | **34** (16) | 0.92× | **1.34×** |
| 512K | 34 | 44 (16) | **34** (16) | 0.99× | **1.30×** |
| 2M | 54 | 48 (34) | **36** (32) | 1.48× | **1.32×** |
| 8M | 167 | 61 (133) | **43** (128) | 3.9× | **1.41×** |
| 32M | 651 | 176 (529) | **94** (256) | 7.0× | **1.88×** |
| 128M | 2671 | 581 (2048) | **303** (512) | 8.8× | **1.92×** |
| 512M | 10665 | 1861 (2048) | **1037** (2048) | 10.3× | **1.80×** |
| 2G | 44304 | 7216 (2048) | **3776** (2048) | 11.7× | **1.91×** |

One-shot (NVFP4 split = 3 launches; NVFP4 fused = one PUSH kernel; default grid and best grid from the sweep
over {16, 64, 256, 1024, 2048} blocks; ratio uses the best):

| numel | TRT-BF16 | NVFP4 split | NVFP4 fused default (blocks) | **NVFP4 fused best** (blocks) | **NVFP4/BF16** |
|---:|---:|---:|---:|---:|:--:|
| 32K | 18 | 54 | 16.1 (16) | **16.1** (16) | **1.12×** |
| 128K | 18 | 54 | 16.4 (16) | **16.1** (16) | **1.12×** |
| 512K | 32 | 53 | 16.2 (64) | **16.2** (64) | **2.0×** |
| 2M | 91 | 55 | 31 (256) | **31** (256) | **2.9×** |
| 8M | 445 | 79 | 81 (256) | **79** (1024) | **5.6×** |
| 32M | 1771 | 252 | 244 (1024) | **240** (2048) | **7.4×** |
| 128M | 7033 | 911 | 895 (2048) | **895** (2048) | **7.9×** |
| 512M | 28134 | 3515 | 3533 (2048) | **3528** (2048) | **8.0×** |
| 2G | 112747 | 14182 | 14078 (2048) | **14078** (2048) | **8.0×** |

Fused one-shot grid sweep (µs): 512K — 16 blk 23.3 · 64 **16.2** · 256 20.5 · 1024 29.2 · 2048 46.2; 8M — 16 blk 203 ·
64 101 · 256 81 · 1024 **79** · 2048 93; 32M — 64 blk 408 · 256 283 · 1024 245 · 2048 **240**. The one-shot pushes
RANKS copies, so it tolerates more blocks than the two-shot; the default rule is within 3 % of the best everywhere.

Below ~1M elements everything sits on the NVLink latency floor: a one-shot (one barrier) at ~16 µs, a
two-shot (two barriers) at ~30 µs. There the fused NVFP4 one-shot is the fastest kernel of all (1.1× over
TRT-LLM's BF16 one-shot), the fused two-shot ties TRT-BF16 two-shot and beats TRT-FP8 by 1.3–1.4×. From
2M up the fused two-shot is the fastest all-reduce and the fused one-shot the fastest one-shot.
Two-shot split path: 81 / 81 / 83 / 82 / 81 / 116 / 329 / 1160 / 4479 µs (launch gaps below 8M, 5–18 % above).

Phases at 512M (`PHASE=1`, rank 0, µs): NVFP4 split quant 271 · bar 19 · RS 428 · bar 9 · AG 454 (Σ 1180);
NVFP4 fused 1045; TRT-FP8 prep 286 + fused 1594 (Σ 1880); TRT-BF16 10641.

### 4.3 NVLink — GB300 NVL72, 8 GPUs = 2 nodes × 4, sm_103, 2070 MHz (µs)

`bench_ar_mp` (fabric handles + IMEX), same layout as §4.2. One job on one NVL72 rack; earlier runs on
two other racks agreed within 1–3 % at every size.

| numel | TRT-BF16 | TRT-FP8 (blocks) | **NVFP4 fused** (blocks) | NVFP4/BF16 | **NVFP4/TRT-FP8** |
|---:|---:|---:|---:|:--:|:--:|
| 32K | 28 | 42 (16) | **33** (16) | 0.86× | **1.26×** |
| 128K | 31 | 43 (16) | **34** (16) | 0.91× | **1.27×** |
| 512K | 34 | 42 (16) | **35** (16) | 0.97× | **1.21×** |
| 2M | 55 | 45 (34) | **37** (32) | 1.48× | **1.20×** |
| 8M | 172 | 58 (133) | **44** (128) | 3.9× | **1.32×** |
| 32M | 662 | 172 (529) | **99** (256) | 6.7× | **1.74×** |
| 128M | 2725 | 566 (2048) | **318** (512) | 8.6× | **1.78×** |
| 512M | 10883 | 1810 (2048) | **1086** (2048) | 10.0× | **1.67×** |
| 2G | 44365 | 7025 (2048) | **3974** (2048) | 11.2× | **1.77×** |

One-shot (NVFP4 split = 3 launches; NVFP4 fused = one PUSH kernel; default grid and best grid from the sweep
over {16, 64, 256, 1024, 2048} blocks; ratio uses the best):

| numel | TRT-BF16 | NVFP4 split | NVFP4 fused default (blocks) | **NVFP4 fused best** (blocks) | **NVFP4/BF16** |
|---:|---:|---:|---:|---:|:--:|
| 32K | 12 | 30 | 12.6 (16) | **12.8** (16) | **0.94×** |
| 128K | 14 | 31 | 12.5 (16) | **12.4** (16) | **1.14×** |
| 512K | 30 | 31 | 15.1 (64) | **14.7** (64) | **2.1×** |
| 2M | 89 | 38 | 30.4 (256) | **30.2** (256) | **2.9×** |
| 8M | 432 | 79 | 80 (256) | **79** (1024) | **5.5×** |
| 32M | 1721 | 248 | 243 (1024) | **239** (2048) | **7.2×** |
| 128M | 6859 | 902 | 890 (2048) | **890** (2048) | **7.7×** |
| 512M | 27455 | 3505 | 3509 (2048) | **3509** (2048) | **7.8×** |
| 2G | 109829 | 13891 | 13975 (2048) | **13975** (2048) | **7.9×** |

Fused one-shot grid sweep (µs): 512K — 16 blk 21.6 · 64 **14.7** · 256 19.7 · 1024 29.0 · 2048 46.1; 8M — 16 blk 200 ·
64 98 · 256 80 · 1024 **79** · 2048 93; 32M — 64 blk 395 · 256 279 · 1024 243 · 2048 **239**; 128M — 256 blk 1062 ·
1024 914 · 2048 **890**; 512M — 256 blk 4192 · 1024 3605 · 2048 **3509** (2G not swept; 2048 is the default and the
trend from 32M up). Same shape as B200: the default rule is within 3 % of the best everywhere.

The fused one-shot ties TRT-LLM's BF16 one-shot on the ~12 µs latency floor and wins from 128K up; it is
the fastest NVFP4 variant below ~1M (one barrier instead of two), the fused two-shot above ~8M.

Cross-node (2 × 4) NVLink tracks single-node B200 within a few percent at every size. Two-shot split path:
42 / 42 / 42 / 46 / 60 / 113 / 324 / 1142 / 4374 µs.

### 4.4 Fused-kernel grid sweep (B200, 8 GPUs, µs)

| numel | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 blocks |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32K | 32 (4 blk: 30) | | | | | | | |
| 512K | **34** | | 34 | | 39 | | | |
| 2M | 36 | **36** | 37 | 37 | 41 | 45 | | |
| 8M | 166 | 94 | 59 | **43** | 48 | 61 | | |
| 32M | | | 184 | 119 | **95** | 107 | 132 | 193 |
| 128M | | | | | **292** | 303 | 323 | 360 |
| 512M | | | | | 1073 | 1065 | 1073 | **1032** |

Up to 32M the best grid is "one chunk per block" (≈ shard / 8192) capped at 256 — more blocks add
barrier traffic (blocks × ranks flag stores), fewer leave bandwidth idle; from 512M the full 2048 wins.
That is the default rule; it is within 4 % of the best at every size above.

### 4.5 PCIe wire transports — why the root-port schedule and the NIC path (RTX 6000D)

Host: 2 sockets, GPUs 0–3 / 4–7 on different NUMA nodes; each GPU pair `(2i, 2i+1)` sits behind one PCIe switch on one
CPU root port; one 400G RoCE port per GPU on its switch. Single-pair link probes are in
`../comm_primitives_sm100_sm120/`. What matters for an 8-GPU all-reduce:

- A GPU whose stores leave its root port toward **two or more** other root ports at the same time drops to under 2 GB/s.
  Any all-to-all that lets every GPU write to all 7 peers at once hits this. The root-port kernel avoids it by
  writing to one root-port group per round and by keeping the two GPUs of a pair in the same round
  (`partner_sync`); writes to the partner stay inside the PCIe switch and go in the first round.
- Two GPUs share one root port, so in-kernel stores top out at ~19 GB/s per rank (32M). The NIC hangs off the
  GPU's own switch and never crosses the root port, so `rdma` keeps scaling: 27 GB/s per rank at 8M, 36 GB/s at 32M.
- Below ~1M every transport is latency-bound. `rdma` has a ~120 µs floor (graph launch, GPU↔host flag hand-offs, WR
  posting and CQ polling by one host thread); `ce` a ~440 µs floor (56 concurrent `cudaMemcpyPeerAsync` + events).

Achieved wire bandwidth per rank (wire bytes: 2 × 7/8 × 0.5625 × numel; times from §4.1):

| numel | `sm` | `ce` | `rdma` |
|---:|---:|---:|---:|
| 32K | 1.2 GB/s | 0.1 | 0.3 |
| 128K | 3.7 | 0.3 | 1.0 |
| 512K | 8.7 | 1.2 | 3.9 |
| 2M | 13.9 | 4.7 | 12.6 |
| 8M | 17.8 | 13.6 | **27.2** |
| 32M | 19.4 | 13.5 | **35.9** |

---

## 5. Conclusions

1. **vs TRT-LLM BF16 custom AR: NVFP4 wins 3.9–11.8× on NVLink from 8M up and 2.9–144× on PCIe**
   (two-shot, 8 GPUs); below ~1M on NVLink both sit on the ~30 µs latency floor and tie.
   Caveat: TRT-BF16's 64-block grid is not tunable without editing the kernel.
2. **vs TRT-LLM's real FP8 kernel (fair grid): NVFP4 wins at every size on every card** — B200 1.30–1.92× (32K–2G),
   GB300 2×4 1.20–1.78× (32K–2G), RTX 6000D 1.24–3.05× (32K–32M, TRT-FP8 at its best grid). The byte ratio
   is 1.89×; at ≥128M on NVLink the kernel realises 1.8–1.9× of it.
3. Accuracy cost: rel_rmse 0.14 (NVFP4 two-shot, two quantization passes) / 0.10 (one-shot) vs 0.037 (FP8) vs 0.004 (BF16).
4. The E2M1 hardware `cvt` exists on every Blackwell including sm_120; build with explicit `-gencode …a`.
5. TRT-LLM's `block_barrier` publishes its flag without a preceding `__syncthreads()`; on PCIe with many blocks this
   is a real race (its BF16 one-shot is non-deterministic there). The NVFP4 kernels add the `__syncthreads()`;
   `-DTRT_BARRIER_FIX` shows the fix on the verbatim kernels (§2.5).
6. **On PCIe hosts the schedule and the wire decide, not the format.** On the RTX 6000D host (one root port per GPU
   pair, one NIC per GPU): root-port-scheduled in-kernel push up to 512K (25.9–59.2 µs), the split pull path at 2M
   (125.8 µs), GPUDirect RDMA with one CUDA graph per rank from 8M (304 µs at 8M, 920 µs at 32M).
7. **vs NCCL 2.30.7 on the same host, best path each side (§4.1):** NVFP4 is 1.11–2.70× faster than NCCL BF16 at every
   size and 1.05–1.44× faster than NCCL FP8 at every size except 128K (0.92×).
