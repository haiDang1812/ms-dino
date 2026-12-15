# Triton / TensorRT deployment — experiment log

Numbers for Chapter 5. Unless stated otherwise:
- GPU: NVIDIA RTX 3060 12 GB, driver 595.104 (CUDA 13.2), PyTorch 2.5.1+cu121, TensorRT 10.5.0
- Triton server 2.51.0 (NGC image 24.10), Python backend
- Images: MVTec AD 2 `vial/test_public` (1900 × 1400 px)
- "PyTorch" = the evaluation pipeline of Chapter 4 (DINOv3 ViT-L/16 under `torch.autocast` FP16)

---

## E1. Baseline: whole pipeline as one Python-backend model (`ms_dino_sam`)

Triton instance, `vial/test_public/bad/000_regular.png`, SAM on:

| | Time |
|---|---|
| Inside the model | 6.43 s |
| Client round trip (HTTP, image up + map/mask down) | 6.50 s |
| → Triton + transport overhead | ≈ 0.07 s (1 %) |

Result: NG, max score 53.755, τ 40.219, defect area 1.620 %.

## E2. Where the time goes (PyTorch pipeline, one image)

Local machine, `vial/test_public/bad/000_regular.png`, after warm-up:

| Stage | Time | Share |
|---|---|---|
| DINOv3 encoder, 34 windows (25 × 768², 9 × 576²) | 4.28 s | 71 % |
| 1-NN search against the memory banks | 0.98 s | 16 % |
| Threshold + closing + SAM + hole filling | 0.76 s | 13 % |
| Fusion + upsampling + guided filter | 0.03 s | < 1 % |
| **Total** | **6.03 s** | |

→ the encoder is the only stage worth accelerating with TensorRT.

## E3. ONNX export

- One ONNX file per window size (768² and 576²), dynamic batch, opset 17.
- The graph returns the mean of layers 4, 6, …, 18 without CLS + 4 register tokens.
- Size 0.85 GB each instead of ~1.2 GB: layers 19–24 are not needed for the output and are removed from the graph, so the engine also skips their compute.

## E4. Error: pure FP16 TensorRT engine returns NaN

- Symptom: engine built with the FP16 flag runs without error but every feature is NaN → 0 / 30 images with the same verdict as PyTorch, metrics cannot be computed.
- Measurement (PyTorch, FP32, vial window): max |activation| of the residual stream

| Layer | 1 | 4 | 8 | 12 | 16 | 18 | 20 | 24 (after final LayerNorm) |
|---|---|---|---|---|---|---|---|---|
| max \|x\| | 155,158 | 155,125 | 155,124 | 155,093 | 155,077 | 155,121 | 155,285 | 15.7 |

  FP16 max = 65,504 → the outlier activations (≈ 2.4× the FP16 range) overflow to inf, and LayerNorm turns inf into NaN (inf − inf).
- Why PyTorch is fine: `torch.autocast` runs matmuls in FP16 but keeps LayerNorm and the residual additions in FP32.
- Fix: mixed precision. 144 MatMul + 1 Conv layers allowed in FP16; every other layer (LayerNorm, residual Add, LayerScale Mul, Softmax, GELU) pinned to FP32 with `OBEY_PRECISION_CONSTRAINTS`.

## E5. TensorRT engines

| Engine | Batch range | Size | Build time | Activation memory |
|---|---|---|---|---|
| 768², batch ≤ 8 | 1–8 | 443 MB | 81–152 s | – |
| 576², batch ≤ 8 | 1–8 | 443 MB | 72–105 s | – |
| 768², batch ≤ 25 (ensemble) | 1–25 | 443 MB | 116 s | 2.75 GB |
| 576², batch ≤ 9 (ensemble) | 1–9 | 443 MB | 84 s | 0.56 GB |

## E6. Feature parity, TensorRT (mixed precision) vs PyTorch

8 real windows of `vial/bad/000_regular`:

| Window | Cosine similarity mean | min | Relative L2 error |
|---|---|---|---|
| 576² (first build) | 0.99865 | 0.915 | 5.2 % |
| 768² | 0.99923 | 0.902 | 4.1 % |
| 576² | 0.99963 | 0.935 | 2.8 % |

Encoder speed, 8 windows of 576²: PyTorch 0.524 s → TensorRT 0.206 s (**2.5×**).

## E7. Whole pipeline, TensorRT encoder vs PyTorch encoder

30 images of vial (20 `bad` + 10 `good`), everything else identical:

| | PyTorch | TensorRT |
|---|---|---|
| AUPRO0.05 (256 px, this subset) | 60.72 | 61.80 |
| SegF1 pooled (this subset) | 43.91 | 43.87 |
| Same OK/NG verdict | – | 30 / 30 |
| Mask IoU vs PyTorch | – | mean 0.969, worst 0.523 |
| Anomaly map max relative difference | – | median 3.2 %, worst 4.6 % |
| Time per image | 5.92 s | 3.63 s (**1.63×**) |

Differences are well inside the 4-point seed noise of Chapter 4. Part of the speed-up comes from skipping layers 19–24 (E3), which PyTorch could also do.

## E8. Ensemble `preprocess → dinov3_768 ‖ dinov3_576 → postprocess`, run locally

6 vial images (4 `bad` + 2 `good`), steps run one after another (no Triton overlap):

| Step | Runs on | Time |
|---|---|---|
| preprocess (crop + resize + normalise, PIL) | CPU | 0.69 s |
| dinov3_768 + dinov3_576 (TensorRT) | GPU | 1.56 s |
| postprocess (1-NN + fusion + threshold + SAM) | GPU | 1.81 s |
| **Total** | | **4.06 s** (PyTorch: 5.9 s) |

Parity vs PyTorch: verdict 6 / 6, mask IoU mean 0.999, map relative difference median 3.3 %.
Bottleneck = postprocess → first candidate for a second instance.
Estimated VRAM: engines ≈ 0.9 GB weights + 3.3 GB activations, postprocess ≈ 1–1.5 GB (SAM + 2 cached banks).

## E9. Host-to-device copy of the tensors passed between steps

One copy, local machine:

| Tensor | Size | Pageable memory | Pinned memory |
|---|---|---|---|
| WIN_FINE 25 × 3 × 768 × 768 FP32 | 169 MB | 48.5 ms | 15.3 ms |
| WIN_CTX 9 × 3 × 576 × 576 FP32 | 34 MB | 4.9 ms | 3.0 ms |
| Raw image 1900 × 1400 × 3 uint8 | 8 MB | 1.0 ms | 0.7 ms |

Encoder features (TensorRT → postprocess, 25 × 2304 × 1024 + 9 × 1296 × 1024 FP32 ≈ 276 MB) stay on the GPU: postprocess sets `FORCE_CPU_ONLY_INPUT_TENSORS = no` and reads them through DLPack, so they are never copied to the host and back.

## Problems met while deploying (for the "difficulties" part)

| Problem | Cause | Fix |
|---|---|---|
| `unpack_from requires a buffer of at least 67372040 bytes` and the model process dies | numpy 2.x installed; the Triton 24.10 Python backend is built against numpy 1 and mis-decodes string (BYTES) inputs | pin `numpy<2` |
| `Socket '0.0.0.0:8001' already in use` | the instance template had already started its own `tritonserver --model-repository=/workspace/models` | setup script stops any running tritonserver first |
| HF `400 Bad Request` downloading the public memory banks | malformed token in the Authorization header | clean the token, download the public dataset anonymously |
| Pure FP16 engine → NaN | E4 | mixed precision |
| `CUDA error: invalid argument` in the ensemble; log: `Failed to allocate CUDA memory with byte size 176947200 ... CNMEM_STATUS_OUT_OF_MEMORY, falling back to pinned system memory` then `failed to load GPU buffers in the Python backend stub` | GPU tensors passed between ensemble steps are staged in Triton's CUDA memory pool, 64 MB by default; WIN_FINE alone is 177 MB (25 × 3 × 768 × 768 × 4 B) | start tritonserver with `--cuda-memory-pool-byte-size=0:2147483648` (~0.5 GB per request in flight) |

## E10. Preprocess on GPU with DLPack instead of CPU/PIL

`preprocess` parameter `device`: `cpu` = PIL crop/resize on the host, windows (203 MB FP32) copied to the GPU by Triton; `gpu` = only the raw image (8 MB) is uploaded, crop + antialiased bilinear resize + normalisation run in PyTorch on the GPU, and the windows are handed to TensorRT through DLPack (no host copy).

Preprocess time per image, including getting the windows onto the GPU (6 vial images, mean):

| | Time |
|---|---|
| CPU / PIL, pageable copy | 0.737 s |
| CPU / PIL, pinned on the fly | 0.814 s (pinning each time costs more than it saves) |
| GPU / DLPack | 0.018 s (**41×**) |

Parity of the windows: max |difference| 0.0175 in normalised units = one grey level out of 255 (PIL and PyTorch round the resize differently). Feature cosine ≥ 0.994.

End to end, 30 vial images (20 bad + 10 good), steps run sequentially:

| Variant | AUPRO0.05 (256 px) | SegF1 | s / image | Speed-up | Same verdict as A | Mask IoU vs A |
|---|---|---|---|---|---|---|
| A. PyTorch pipeline (Chapter 4 code) | 60.72 | 43.91 | 6.33 | 1.00× | – | – |
| B. Ensemble, CPU preprocess + TensorRT | 61.80 | 43.87 | 3.91 | 1.62× | 30 / 30 | 0.969 |
| C. Ensemble, GPU preprocess (DLPack) + TensorRT | 58.50 | 43.76 | 3.35 | 1.89× | 30 / 30 | 0.925 |

AUPRO differences (+1.1, −2.2) are below the 4.2-point seed noise of Chapter 4; SegF1 moves by at most 0.15.

Decision: the deployed ensemble uses the GPU preprocess (variant C). Every step except the HTTP input now runs on the GPU and tensors move between steps through DLPack.

## E11. Final ensemble configuration (all steps on GPU), run locally

6 vial images (4 bad + 2 good), steps sequential:

| Step | Time |
|---|---|
| preprocess (GPU, DLPack) | 0.01 s |
| dinov3_768 + dinov3_576 (TensorRT) | 1.54 s |
| postprocess (GPU) | 1.71 s |
| **Total** | **3.26 s** (PyTorch 6.33 s → 1.94×) |

Parity vs PyTorch: verdict 6 / 6, mask IoU mean 0.956, map relative difference median 5.1 %.

## E12. perf_analyzer on the Triton instance, ensemble, 1 instance per step

Triton 2.51.0, RTX 3060 12 GB, HTTP, input `vial/test_public/bad/000_regular.png` (1900 × 1400), SAM on,
`--cuda-memory-pool-byte-size=0:2147483648`, measurement window 30 s.

Concurrency 1 (35 requests):

| | Value |
|---|---|
| Throughput | 0.324 infer/s |
| Latency avg / p50 / p90 / p99 | 3.022 / 3.001 / 3.013 / 3.720 s |
| HTTP send + receive | 11.7 ms |
| Server queue | 0.2 ms |

Per step (server side, average):

| Step | Request latency | Of which compute infer | Input / output copy |
|---|---|---|---|
| preprocess (GPU) | 21.8 ms | 7.1 ms | 0.8 / 13.9 ms |
| dinov3_768 (TensorRT) | 1356 ms | 1353 ms | 1.2 / 2.0 ms |
| dinov3_576 (TensorRT) | 1348 ms | 1341 ms | 0.8 / 6.0 ms |
| postprocess (GPU) | 1624 ms | 1616 ms | 4.7 / 2.6 ms |

- The two encoders run in parallel and share the GPU, so each takes ~1.35 s (the 576 engine alone takes ~0.25 s); the encoder stage costs 1.35 s against 1.54 s sequentially in E11.
- 3.00 s ≈ 0.02 + 1.36 + 1.62: Triton overhead (queue + copies between steps) is < 1 %.
- postprocess is the slowest step.

## E13. perf_analyzer over gRPC, concurrency 1–4, 1 instance per step

Same setup as E12, `-i grpc -u localhost:8001`.

| Concurrency | Throughput (infer/s) | Avg latency | p99 latency | Queue before postprocess |
|---|---|---|---|---|
| 1 | 0.324 | 3.02 s | 3.32 s | 0.05 s |
| 2 | 0.324 | 5.98 s | 6.72 s | 0.34 s |
| 3 | 0.333 | 8.86 s | 9.24 s | 3.01 s |
| 4 | 0.333 | 11.87 s | 12.34 s | 6.05 s |

Compute time per step (compute infer, average):

| Concurrency | dinov3_768 | dinov3_576 | postprocess | preprocess |
|---|---|---|---|---|
| 1 | 1.37 s | 1.36 s | 1.61 s | 5 ms |
| 2 | 2.59 s | 2.59 s | 2.99 s | 6 ms |
| 3 | 2.59 s | 2.59 s | 3.02 s | 6 ms |
| 4 | 2.59 s | 2.59 s | 3.03 s | 5 ms |

gRPC vs HTTP at concurrency 1: 3.018 s vs 3.022 s; client-side cost 0.7 ms (gRPC marshal) vs 11.7 ms (HTTP send/recv). Client and server are on the same machine, so transport is negligible either way.

Reading:
- Throughput stays at ~0.33 image/s: the single GPU is saturated. Running the steps of different requests at the same time (pipelining) only adds 3 % (0.324 → 0.333).
- From concurrency 2 the GPU steps of two requests overlap, so each step's compute time roughly doubles (encoders 1.37 → 2.59 s, postprocess 1.61 → 3.0 s): the work is shared, not sped up.
- Requests queue in front of postprocess (0.05 → 6.05 s), the slowest step; latency grows linearly with concurrency (≈ 3 s × concurrency).

## E14. ViT-B/16 engines (Triton instance, RTX 3060, TensorRT 10.5)

- Layers averaged: 2–9 of 12 (same 12-layer-scale indices as ViT-L's 4–18 of 24); layers 10–12 pruned from the ONNX graph.
- ONNX 0.24 GB per window size (ViT-L: 0.85 GB). 73 MatMul/Conv layers in FP16, the rest pinned to FP32 (ViT-L: 145).
- dinov3b_768 engine: 128 MB (ViT-L: 443 MB), batch 1–25, built in 72 s.

## E15. perf_analyzer, ViT-B/16 ensemble (`ms_dino_sam_vitb_ensemble`), gRPC, 1 instance per step

Same setup as E13 (vial 000_regular, SAM on, 30 s windows). ViT-B/16 banks fitted on the Triton instance for vial.

| Concurrency | Throughput (infer/s) | Avg latency | vs ViT-L (E13) |
|---|---|---|---|
| 1 | 0.500 | 1.98 s | 0.324 / 3.02 s |
| 2 | 0.491 | 3.99 s | 0.324 / 5.98 s |
| 3 | 0.500 | 5.93 s | 0.333 / 8.86 s |
| 4 | 0.500 | 7.94 s | 0.333 / 11.87 s |

- ViT-B/16: 1.54× the throughput of ViT-L/16 (0.50 vs 0.33 image/s), latency 1.98 s vs 3.02 s at concurrency 1.
- Same pattern as ViT-L: throughput flat from concurrency 1, the GPU is saturated by one request.
- Per-step breakdown not recorded for this run.
