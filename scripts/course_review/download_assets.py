"""Download pinned public model and tokenizer files for the class experiments."""
import argparse
import hashlib
from pathlib import Path

from huggingface_hub import snapshot_download


MODELS = [
    ("elf", "embedded-language-flows/ELF-B-owt-torch",
     "146f84133c1389bfd4ef47f14ec7a955da22faa7", ["checkpoint_95085", "config.yml"]),
    ("tok", "google-t5/t5-small", "df1b051c49625cf57a3d0d8d3863ed4d13564fe4",
     ["config.json", "tokenizer.json", "tokenizer_config.json"]),
    ("judge", "openai-community/gpt2-large", "32b71b12589c2f8d625668d2335a01cac3249519",
     ["model.safetensors", "config.json", "merges.txt", "tokenizer.json", "vocab.json"]),
    ("qwen", "Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323",
     ["model.safetensors", "config.json", "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json"]),
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    assets = parser.parse_args().assets
    for name, repo, revision, files in MODELS:
        snapshot_download(repo, revision=revision, allow_patterns=files, local_dir=assets/name)
    with (assets/"elf"/"checkpoint_95085").open("rb") as checkpoint:
        digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    if digest != "52c21bfb7f920e785e0e780645c411c94e4541af4cee8f85b6f555f826d4c283":
        raise ValueError("ELF checkpoint checksum mismatch")
