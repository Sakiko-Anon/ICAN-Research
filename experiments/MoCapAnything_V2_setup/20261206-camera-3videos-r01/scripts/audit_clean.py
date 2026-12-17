from pathlib import Path
import re
text = Path("/mnt/d/Projects/SSH/ican/MoCapAnything_V2/inference/video2pose2rot.py").read_text(encoding="utf-8")
out = Path("/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01/logs/environment")
out.mkdir(parents=True, exist_ok=True)
# Extract relevant sections
chunks = []
idx = text.find("def check_and_clean_output_dir")
chunks.append(text[idx:idx+1200])
idx2 = text.find("MAX_SEQ_LEN")
chunks.append(text[max(0,idx2-200):idx2+900])
idx3 = text.find("expected_seq_len")
chunks.append(text[max(0,idx3-300):idx3+500])
(out / "clean_audit_excerpt.txt").write_text("\n\n====\n\n".join(chunks), encoding="utf-8")
print("wrote", out / "clean_audit_excerpt.txt")
print("MAX_SEQ_LEN hardcoded = 301:", "MAX_SEQ_LEN = 301" in text)
print("eval_seq_len optional truncation present:", "eval_seq_len" in text)
