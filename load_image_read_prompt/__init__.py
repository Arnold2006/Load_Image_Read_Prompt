"""
Custom ComfyUI Node: Load Image & Read JSON Prompt
===================================================
Loads a PNG via the file picker, extracts embedded JSON / prompt
metadata, and intelligently searches for the Ideogram prompt.

Folder:  ComfyUI/custom_nodes/load_image_read_prompt/__init__.py
"""

import os
import json
import struct
import zlib
import folder_paths
import numpy as np
import torch
from PIL import Image, ImageOps

# PNG chunk type constants
_CHUNK_tEXt = b"tEXt"
_CHUNK_zTXt = b"zTXt"
_CHUNK_iTXt = b"iTXt"


class LoadImageReadPrompt:
    """
    Loads a PNG, reads its embedded JSON / prompt metadata
    by parsing raw PNG binary chunks, and passes the extracted text
    downstream as a STRING.
    """

    @classmethod
    def INPUT_TYPES(cls):
        input_dir = folder_paths.get_input_directory()
        files = []
        if os.path.isdir(input_dir):
            files = sorted(
                f for f in os.listdir(input_dir)
                if os.path.isfile(os.path.join(input_dir, f))
                and f.lower().endswith((
                    ".png", ".jpg", ".jpeg",
                    ".bmp", ".tiff", ".tif", ".webp",
                ))
            )
        return {
            "required": {
                "image": (files, {
                    "image_upload": True,
                    "tooltip": "Select or upload a PNG with embedded JSON prompt metadata.",
                }),
            },
            "optional": {
                "metadata_key": ("STRING", {
                    "default": "auto",
                    "multiline": False,
                    "tooltip": (
                        "Exact key to read (e.g. 'prompt', 'parameters', 'workflow'). "
                        "Use 'auto' to auto-detect."
                    ),
                }),
            },
        }

    RETURN_TYPES = ("STRING", "IMAGE", "MASK")
    RETURN_NAMES = ("prompt_text", "image", "mask")
    OUTPUT_NODE = False 
    FUNCTION = "load_image_and_read_prompt"
    CATEGORY = "image"
    DESCRIPTION = (
        "Load a PNG, extract embedded JSON / prompt metadata from raw PNG chunks, "
        "output text + image tensor + mask tensor."
    )

    # ── main ───────────────────────────────────────────────────────────
    def load_image_and_read_prompt(self, image: str, metadata_key: str = "auto"):
        empty_img = torch.zeros(1, 64, 64, 3, dtype=torch.float32)
        empty_msk = torch.zeros(1, 64, 64, dtype=torch.float32)

        if not image:
            msg = json.dumps({"info": "No image selected"}, indent=2)
            print(f"\n[LoadImageReadPrompt] {msg}\n")
            return (msg, empty_img, empty_msk)

        image_path = folder_paths.get_annotated_filepath(image)

        if not os.path.isfile(image_path):
            msg = json.dumps({"error": f"File not found: {image_path}"}, indent=2)
            print(f"\n[LoadImageReadPrompt] {msg}\n")
            return (msg, empty_img,
