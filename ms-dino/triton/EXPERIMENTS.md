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
