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

## Why `O_DIRECT`

Under memory pressure the buffered 2 MB reads thrash the page cache (several times the page-cache refaults and direct reclaim
of the weights-file path, and a long tail of slow tokens). `O_DIRECT` removes both. The block offsets and sizes are multiples of 4096 and
the read buffers are page aligned, so the reads go straight into the buffers. A failing direct read falls back to a buffered one.

## Limitations

* The pack is built at run time from the first inference; there is no standalone converter yet.
* Experts are copied from the read buffer to the six slot buffers (six copies). Merging the slot buffers would allow reading straight into usm_host slots.
* Zero points are not packed: a layer with per-expert zero points falls back to the weights file.
* Memory pressure also swaps the process's own host memory out (observed 2 GB), which causes TTFT jitter; this is independent of the pack file.
