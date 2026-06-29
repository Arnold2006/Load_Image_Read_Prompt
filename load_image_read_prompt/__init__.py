"""
Custom ComfyUI Node: Load Image & Read JSON Prompt
===================================================
Loads a PNG, dumps ALL metadata to memory, searches for the Ideogram 
prompt string, extracts it, and discards the rest.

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

_CHUNK_tEXt = b"tEXt"
_CHUNK_zTXt = b"zTXt"
_CHUNK_iTXt = b"iTXt"


class LoadImageReadPrompt:

    @classmethod
    def INPUT_TYPES(cls):
        input_dir = folder_paths.get_input_directory()
        files = []
        if os.path.isdir(input_dir):
            files = sorted(
                f for f in os.listdir(input_dir)
                if os.path.isfile(os.path.join(input_dir, f))
                and f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"))
            )
        return {
            "required": {
                "image": (files, {"image_upload": True}),
            },
        }

    RETURN_TYPES = ("STRING", "IMAGE", "MASK")
    RETURN_NAMES = ("prompt_text", "image", "mask")
    OUTPUT_NODE = False 
    FUNCTION = "load_image_and_read_prompt"
    CATEGORY = "image"

    def load_image_and_read_prompt(self, image: str):
        empty_img = torch.zeros(1, 64, 64, 3, dtype=torch.float32)
        empty_msk = torch.zeros(1, 64, 64, dtype=torch.float32)

        if not image:
            return (json.dumps({"info": "No image selected"}, indent=2), empty_img, empty_msk)

        image_path = folder_paths.get_annotated_filepath(image)
        if not os.path.isfile(image_path):
            return (json.dumps({"error": "File not found"}, indent=2), empty_img, empty_msk)

        # 1. Get the prompt text
        prompt_text = self._extract_prompt(image_path)

        # 2. Load Image Tensors
        try:
            img = Image.open(image_path)
            img = ImageOps.exif_transpose(img)
        except Exception:
            img = Image.open(image_path)

        has_alpha = img.mode == "RGBA"
        img = img.convert("RGBA") if has_alpha else img.convert("RGB")
        np_img = np.array(img.convert("RGB")).astype(np.float32) / 255.0
        
        if has_alpha:
            np_msk = np.array(img.split()[-1]).astype(np.float32) / 255.0
        else:
            np_msk = np.ones((np_img.shape[0], np_img.shape[1]), dtype=np.float32)

        return (prompt_text, torch.from_numpy(np_img)[None,], torch.from_numpy(np_msk)[None,])

    def _extract_prompt(self, filepath: str) -> str:
        # Step 1: Load FULL metadata to memory as one giant string
        raw_memory = self._get_all_raw_text(filepath)
        
        if not raw_memory:
            return json.dumps({"error": "No text metadata found in this PNG."}, indent=2)

        # Step 2: Search for the string.
        # We search for the STRINGIFIED version first (with backslashes) because 
        # ComfyUI saves workflows as JSON, meaning your JSON prompt becomes a string 
        # inside a string: '{"high_level_description":' becomes '"{\\"high_level_description\\":'
        target_stringified = '"{\\"high_level_description\\":'
        target_literal = '{"high_level_description":'
        
        idx_stringified = raw_memory.find(target_stringified)
        idx_literal = raw_memory.find(target_literal)

        try:
            if idx_stringified != -1:
                # Found it stringified inside the workflow text
                # Grab everything from the quote before { to the end of the file
                substring = raw_memory[idx_stringified + 1:] # +1 to skip the first "
                
                # We have a string like: {\"high_level_description\": ... }
                # We need to unescape it back to real JSON: {"high_level_description": ... }
                unescaped = substring.replace('\\"', '"').replace('\\\\', '\\')
                
                # Parse exactly one valid JSON object from this mess
                decoder = json.JSONDecoder()
                parsed_json, _ = decoder.raw_decode(unescaped)
                
                print(f"[LoadImageReadPrompt] Found and extracted stringified Ideogram prompt.")
                return json.dumps(parsed_json, indent=2, ensure_ascii=False)

            elif idx_literal != -1:
                # Found it as plain literal JSON
                substring = raw_memory[idx_literal:]
                decoder = json.JSONDecoder()
                parsed_json, _ = decoder.raw_decode(substring)
                
                print(f"[LoadImageReadPrompt] Found and extracted literal Ideogram prompt.")
                return json.dumps(parsed_json, indent=2, ensure_ascii=False)
                
        except Exception as e:
            print(f"[LoadImageReadPrompt] Found target string, but failed to parse JSON: {e}")

        # Step 3: Fallback for non-Ideogram images (Standard A1111 format)
        if "Negative prompt:" in raw_memory:
            parts = raw_memory.split("Negative prompt:", 1)
            positive = parts[0].strip()
            negative = parts[1].split("\nSteps:", 1)[0].strip() if len(parts) > 1 else ""
            return json.dumps({"positive_prompt": positive, "negative_prompt": negative}, indent=2, ensure_ascii=False)

        return json.dumps({"error": "Metadata found, but no Ideogram prompt starting with '{\"high_level_description\":' was located."}, indent=2)

    def _get_all_raw_text(self, filepath: str) -> str:
        """Reads PNG chunks directly. Falls back to Pillow. Returns one big string."""
        text_parts = []
        
        # Try raw PNG chunk reading first (most reliable for ComfyUI)
        try:
            with open(filepath, "rb") as f:
                sig = f.read(8)
                if sig == b"\x89PNG\r\n\x1a\n":
                    while True:
                        header = f.read(8)
                        if len(header) < 8: break
                        length = struct.unpack(">I", header[:4])[0]
                        chunk_type = header[4:8]
                        data = f.read(length) if length > 0 else b""
                        f.read(4) # skip CRC
                        
                        if chunk_type == _CHUNK_tEXt:
                            null_idx = data.find(b"\x00")
                            if null_idx != -1: 
                                text_parts.append(data[null_idx + 1 :].decode("utf-8", errors="replace"))
                                
                        elif chunk_type == _CHUNK_zTXt:
                            null_idx = data.find(b"\x00")
                            if null_idx != -1: 
                                text_parts.append(zlib.decompress(data[null_idx + 2 :]).decode("utf-8", errors="replace"))
                                
                        elif chunk_type == _CHUNK_iTXt:
                            try:
                                null_idx = data.index(b"\x00")
                                rest = data[null_idx + 1:]
                                comp_flag = rest[0]
                                rest = rest[2:]
                                null2 = rest.index(b"\x00")
                                rest = rest[null2 + 1:]
                                null3 = rest.index(b"\x00")
                                rest = rest[null3 + 1:]
                                if comp_flag:
                                    text_parts.append(zlib.decompress(rest).decode("utf-8", errors="replace"))
                                else:
                                    text_parts.append(rest.decode("utf-8", errors="replace"))
                            except Exception:
                                pass
                                
                        if chunk_type == b"IEND": break
        except Exception:
            pass

        # Fallback to Pillow if raw reading yielded nothing
        if not text_parts:
            try:
                img = Image.open(filepath)
                metadata = {}
                if hasattr(img, "text") and img.text:
                    metadata.update(img.text)
                if img.info:
                    metadata.update(img.info)
                for k in ("transparency", "icc_profile", "exex", "dpi", "aspect", "interlace", "gamma"):
                    metadata.pop(k, None)
                text_parts = [str(v) for v in metadata.values() if v]
            except Exception:
                pass

        # Join everything into one giant block of text in memory
        return " ".join(text_parts)


# ── registration ───────────────────────────────────────────────────────
NODE_CLASS_MAPPINGS = {
    "LoadImageReadPrompt": LoadImageReadPrompt,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadImageReadPrompt": "Load Image & Read JSON Prompt",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
