# MoE offload to disk: expert pack file (experimental)

With `OFFLOAD_RATIO > 0` the routed experts of a MoE layer are streamed from the model weights file (`.bin`) into a bounded set of
device slots. A cache miss then costs three reads (gate, up, down weights), and the per-expert scales are kept resident.

The pack file re-lays out the routed experts so that **one expert is one contiguous, 4096-aligned block**:

```
block(expert) = [ gate_w | gate_scale | up_w | up_scale | down_w | down_scale | padding ]
```

* the scales are stored already transposed to the layout the kernels read (byfx, `[groups, N]`), so no reorder and no
  transpose are needed at run time;
* a miss is one read of `block_size` bytes (about 2 MB for Qwen3.8-Flash-Next) instead of several, then six copies into the slot buffers;
* the scales are not kept resident any more: their constants are partially uploaded and are the slot buffers themselves
  (about 4 GB less host/GTT memory with 48 layers x 512 experts, which can be spent on more slots, i.e. a lower `OFFLOAD_RATIO`);
* the blocks are read with `O_DIRECT`, which keeps the 2 MB reads out of the page cache (see "Why O_DIRECT").

Linux only. Off by default.

## Usage

Create the pack file once, from the model's `.bin` (it is written while the first inference loads the experts: about 3 s per layer,
and about as much disk space as the routed experts of the model, 49 GB for Qwen3.8-Flash-Next):

```bash
MOE_OTD_PACK=/path/model.pack MOE_OTD_PACK_WRITE=1 python benchmark_vlm.py -m <model dir> ... --offload_ratio 65
```

Then run with the pack file only:

```bash
MOE_OTD_PACK=/path/model.pack python benchmark_vlm.py -m <model dir> ... --offload_ratio 54
```

| Variable | Meaning |
|---|---|
| `MOE_OTD_PACK=<path>` | Use (and with `MOE_OTD_PACK_WRITE=1` create) the pack file `<path>` and its index `<path>.idx`. Implies `MOE_OTD_STREAM_SCALES=1`. |
| `MOE_OTD_PACK_WRITE=1` | Pack a layer that is not in the index from the weights file the first time it loads an expert. Without it such a layer reads the weights file as usual. |
| `MOE_OTD_PACK_DIRECT=0` | Read the blocks through the page cache instead of `O_DIRECT`. |
| `MOE_OTD_PACK_INTO_SLOT=1` | Allocate the slot buffers in `usm_host` and fill them without the device copies (see "Reading into the slots"). |
| `MOE_OTD_STREAM_SCALES=1` | Stream the scales from the weights file (without a pack file); see below. |

The index has one line per layer: `<weights file size> <key> <num_expert> <block_size> <data_offset> {<piece offset> <piece size>}x6`.
The key is the file offset of the gate weights of the layer, and the weights file size must match: a pack file of another or a modified
model is ignored (the layers fall back to the weights file). A layer whose pieces do not have the expected sizes also falls back.
Delete both files to re-create them.

## Streamed scales (`MOE_OTD_STREAM_SCALES=1`)

A per-expert scale that is an unmodified view of the weights file is not kept resident: its constant is created in the byfx layout
(which is what the graph optimizer would otherwise reorder to, constant-folding the whole tensor) with only the slots allocated,
and a miss reads the `[N, groups]` slice from the file and transposes it to `[groups, N]` on the host. Layers with a scale that is
shared by all the experts or is not a file view keep the resident scales.

## Measured (Qwen3.8-Flash-Next, 1K prompt, 100 output tokens, Panther Lake iGPU, 64 GB machine with a 31 GB locked ballast = 32 GB)

| | TPOT | min. available memory |
|---|---|---|
| weights file, scales resident, ratio 65 | 153 to 201 ms (noisy) | ~3 GB |
| pack file + `O_DIRECT`, ratio 65 | 130 to 158 ms | 6.3 to 8.0 GB |
| pack file + `O_DIRECT`, ratio 57 | 119 to 135 ms | 3.7 to 4.3 GB |
| pack file + `O_DIRECT`, ratio 54 | 120 to 125 ms | 2.3 to 3.0 GB |

TTFT is not improved (the prefill path is unchanged). Numbers are from a handful of runs.

## Reading into the slots (`MOE_OTD_PACK_INTO_SLOT=1`)

With the six slot buffers in `usm_host`, a miss needs no device copies: the pieces of an expert are laid out back to back in the block, so
one O_DIRECT `preadv` with six iovecs (the block offset and every piece are multiples of 512) could land them in the six slot arrays,
and the kernels need no change (they take one base pointer per tensor and index it by slot).

On the Panther Lake iGPU that DMA is refused: the driver-mapped `usm_host` pages cannot be pinned (`preadv` fails with `EFAULT`), and
the device has no shared system USM. The first failure therefore switches every later read to an aligned bounce buffer: the block is read
with O_DIRECT, then the reading thread copies the six pieces into the slots. The copies run in parallel on the reading threads instead of
as six blocking device copies per expert on the calling thread (about 12 ms per decoded token at ratio 54).

The host overwrites the slots without ordering against the device queue. This is safe because every expert acquisition drains the queue
first (the routing is read back after a `finish()` or a blocking copy), so the kernels that read the evicted experts are done. Do not use it
if that synchronization is removed; wait for the events of the kernels that read the slots instead.

Measured (Qwen3.8-Flash-Next, 100 tokens, ballast = 32 GB machine; pack file + `O_DIRECT`, 3 runs each):

| ratio | 64 GB TPOT without / with | 32 GB TPOT without / with |
|---|---|---|
| 65 | 114.9 / 102.2 ms | 117.2 / 106.8 ms |
| 57 | 102.9 / 100.7 ms | 104.5 / 101.6 ms |
| 54 | 98.9 / 92.0 ms | 101.8 / 105.7 ms (min. available memory 2.0 GB) |

The GEMV kernels are slower on `usm_host` slots (decode, ratio 54: gate/up 7.8 -> 8.4 ms, down 4.7 -> 5.5 ms per token) but the device
copies disappear (7.8 ms per token), so the device time per token goes from about 51.5 to 42.2 ms. Use it at ratio 57 or higher: at ratio
54 in 32 GB the host memory of the slots is the last margin.

## Why `O_DIRECT`

Under memory pressure the buffered 2 MB reads thrash the page cache (several times the page-cache refaults and direct reclaim
of the weights-file path, and a long tail of slow tokens). `O_DIRECT` removes both. The block offsets and sizes are multiples of 4096 and
the read buffers are page aligned, so the reads go straight into the buffers. A failing direct read falls back to a buffered one.

## Limitations

* The pack is built at run time from the first inference; there is no standalone converter yet.
* Without `MOE_OTD_PACK_INTO_SLOT` an expert is copied from the read buffer to the six slot buffers (six device copies). A zero-copy DMA into the slots would need pinnable memory (for example host pages imported with `CL_MEM_USE_HOST_PTR`), which `get_onednn_memory` of a cl_mem buffer does not support with an offset.
* Zero points are not packed: a layer with per-expert zero points falls back to the weights file.
* Memory pressure also swaps the process's own host memory out (observed 2 GB), which causes TTFT jitter; this is independent of the pack file.
