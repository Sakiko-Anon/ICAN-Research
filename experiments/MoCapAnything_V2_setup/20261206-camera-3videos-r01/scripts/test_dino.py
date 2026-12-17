import os
os.environ["HF_HOME"] = "/home/felix/miniconda3/envs/mocapanything_v2/.mocap-hf"
os.environ.setdefault("TRANSFORMERS_CACHE", os.environ["HF_HOME"])
from transformers import AutoModel
try:
    m = AutoModel.from_pretrained("facebook/dinov2-large", local_files_only=True)
    print("DINO_LOCAL_OK", type(m).__name__)
except Exception as e:
    print("DINO_LOCAL_FAIL", type(e).__name__, str(e)[:400])
