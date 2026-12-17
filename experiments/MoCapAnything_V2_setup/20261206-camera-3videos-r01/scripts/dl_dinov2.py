from huggingface_hub import snapshot_download
p = snapshot_download(
    "facebook/dinov2-large",
    cache_dir="/home/felix/miniconda3/envs/mocapanything_v2/.mocap-hf",
)
print("DONE", p)
