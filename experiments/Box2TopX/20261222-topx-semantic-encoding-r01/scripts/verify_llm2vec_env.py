import torch, transformers, peft, accelerate, bitsandbytes, llm2vec
from llm2vec import LLM2Vec
from llm2vec.llm2vec import batch_to_device
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), "cap:", torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None)
print("transformers:", transformers.__version__)
print("peft:", peft.__version__)
print("accelerate:", accelerate.__version__)
print("bitsandbytes:", bitsandbytes.__version__)
import importlib.metadata
print("llm2vec:", importlib.metadata.version("llm2vec"))
# Smoke test 4-bit NF4 linear quantization on RTX 5060 sm_120
if torch.cuda.is_available():
    bnb_lin = bitsandbytes.nn.Linear4bit(256, 256, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4").cuda()
    x = torch.randn(2, 256, device="cuda", dtype=torch.bfloat16)
    y = bnb_lin(x)
    print("Linear4bit NF4 CUDA smoke OK:", tuple(y.shape), y.dtype, "max:", float(y.abs().max()))
