# ============================================================
# Appendix E - inference time and peak GPU memory of the five models (Table E1)
#
# Reports, for U-Net, UNet3+, SSU3+-V1, SSU3+-V2, SSU3+-V3:
#   - number of parameters,
#   - latency of one 256x256 patch (the size used in training and validation),
#   - time for one 1024x1024 slice processed as 16 tiles of 256x256 (batch of 4 tiles; works on any GPU),
#     and, when memory allows, a direct full-slice forward pass,
#   - throughput (slices/s) and the time for a volume of N slices.
# Timing uses random input (speed does not depend on the pixel values), eval mode, no_grad,
# fp32, warm-up runs first, and torch.cuda.synchronize() around every timed call on GPU.
#
# Run order: Cell 1 (setup) and the model-definition cell first (UNet, UNet3Plus, create_sslite_v1..v3).
# Needs no data, no checkpoints and none of the split/training cells.
# ============================================================
import os, time, json
import numpy as np
import pandas as pd
import torch

INF_DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_on_gpu      = INF_DEVICE.type == "cuda"
INF_FULL_HW  = globals().get("INF_FULL_HW", 1024)      # full slice size
INF_PATCH_HW = globals().get("INF_PATCH_HW", 256)      # training patch size
INF_VOLUME_N = globals().get("INF_VOLUME_N", 1800)     # slices in one volume (benchmark volume size)
INF_TILE_BATCH = globals().get("INF_TILE_BATCH", 4)    # tiles per forward pass for the tiled measurement
INF_REPS     = globals().get("INF_REPS", 30 if _on_gpu else 5)
INF_WARMUP   = globals().get("INF_WARMUP", 1 if _on_gpu else 2)
_base_ch     = int(globals().get("BASE_CH", 32))

assert all(n in globals() for n in ["UNet", "UNet3Plus", "create_sslite_v1", "create_sslite_v2", "create_sslite_v3"]), \
    "Run the model-definition cell first."

INF_MODELS = globals().get("INF_MODELS") or {
    "U-Net":     lambda: UNet(in_channels=1, num_classes=3, base_ch=_base_ch),
    "UNet3+":    lambda: UNet3Plus(in_channels=1, num_classes=3, base_ch=_base_ch,
                                   deep_supervision=bool(globals().get("UNET3PLUS_DEEP_SUPERVISION", True))),
    "SSU3+-V1":  lambda: create_sslite_v1(num_classes=3),
    "SSU3+-V2":  lambda: create_sslite_v2(num_classes=3),
    "SSU3+-V3":  lambda: create_sslite_v3(num_classes=3),
}

def _sync():
    if _on_gpu: torch.cuda.synchronize()

@torch.no_grad()
def _time_forward(model, x, reps, warmup):
    """Return per-call times in milliseconds."""
    for _ in range(warmup):
        out = model(x); _sync()
    ts = []
    for _ in range(reps):
        _sync(); t0 = time.perf_counter()
        out = model(x); _sync()
        ts.append((time.perf_counter() - t0) * 1e3)
    return np.array(ts)

def _n_params(m): return sum(p.numel() for p in m.parameters())

print(f"Device: {INF_DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if _on_gpu else " (CPU: timings are NOT comparable with GPU timings)"))
print(f"torch {torch.__version__} | reps={INF_REPS}, warm-up={INF_WARMUP}, volume={INF_VOLUME_N} slices of {INF_FULL_HW}x{INF_FULL_HW}\n")

rows = []
_tiles_per_slice = (INF_FULL_HW // INF_PATCH_HW) ** 2
for name, build in INF_MODELS.items():
    model = build().to(INF_DEVICE).eval()
    if _on_gpu: torch.cuda.reset_peak_memory_stats()
    xp  = torch.rand(1, 1, INF_PATCH_HW, INF_PATCH_HW, device=INF_DEVICE)
    xt  = torch.rand(INF_TILE_BATCH, 1, INF_PATCH_HW, INF_PATCH_HW, device=INF_DEVICE)
    t_patch = _time_forward(model, xp, INF_REPS, INF_WARMUP)                          # one 256x256 patch
    t_tiles = _time_forward(model, xt, max(5, INF_REPS // 2), max(2, INF_WARMUP // 2))  # a batch of tiles
    slice_tiled_ms = t_tiles.mean() * _tiles_per_slice / INF_TILE_BATCH                # full slice as 256x256 tiles
    # direct full-slice forward pass (skipped automatically if the GPU memory is not enough)
    try:
        x1 = torch.rand(1, 1, INF_FULL_HW, INF_FULL_HW, device=INF_DEVICE)
        t_full = _time_forward(model, x1, max(5, INF_REPS // 2), max(2, INF_WARMUP // 2)); full_ms, full_sd = t_full.mean(), (t_full.std(ddof=1) if len(t_full) > 1 else 0.0)
        del x1
    except torch.OutOfMemoryError:
        full_ms, full_sd = float("nan"), float("nan")
        if _on_gpu: torch.cuda.empty_cache()
    rows.append(dict(
        model=name, params_M=_n_params(model) / 1e6,
        patch_256_ms=t_patch.mean(), patch_256_ms_std=t_patch.std(ddof=1) if len(t_patch) > 1 else 0.0,
        slice_1024_tiled_ms=slice_tiled_ms, slice_1024_direct_ms=full_ms, slice_1024_direct_ms_std=full_sd,
        throughput_slices_per_s=1e3 / slice_tiled_ms, volume_s=slice_tiled_ms * INF_VOLUME_N / 1e3,
        peak_mem_GB=(torch.cuda.max_memory_allocated() / 1e9) if _on_gpu else float("nan"),
    ))
    r = rows[-1]
    print(f"{name:10s} {r['params_M']:6.3f} M | 256^2 patch {r['patch_256_ms']:7.2f} ms | {INF_FULL_HW}^2 slice (tiles) {r['slice_1024_tiled_ms']:8.1f} ms"
          f" | direct {r['slice_1024_direct_ms']:8.1f} ms | {INF_VOLUME_N}-slice volume {r['volume_s']:7.1f} s")
    del model, xp, xt
    if _on_gpu: torch.cuda.empty_cache()
INF_RESULTS = pd.DataFrame(rows)
print("\n", INF_RESULTS.round(3).to_string(index=False))
_out = os.path.join(str(globals().get("RESULTS_ROOT", ".")), "appendix_E")
os.makedirs(_out, exist_ok=True)
INF_RESULTS.to_csv(os.path.join(_out, "inference_time.csv"), index=False)
json.dump(dict(device=str(INF_DEVICE), gpu=(torch.cuda.get_device_name(0) if _on_gpu else None), torch=torch.__version__,
               reps=INF_REPS, warmup=INF_WARMUP, volume_slices=INF_VOLUME_N, full_hw=INF_FULL_HW, patch_hw=INF_PATCH_HW, tile_batch=INF_TILE_BATCH),
          open(os.path.join(_out, "inference_time_settings.json"), "w"), indent=1)
print("\nSaved to:", _out)
