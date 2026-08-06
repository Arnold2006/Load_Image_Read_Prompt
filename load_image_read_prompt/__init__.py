"""
Custom ComfyUI Node: Load Image & Read JSON Prompt
===================================================
Loads a PNG, dumps ALL metadata to memory, strips escape characters, 
searches for the exact Ideogram or Krea2 prompt string, grabs it, dumps the rest.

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
            return ('{"info": "No image selected"}', empty_img, empty_msk)

        image_path = folder_paths.get_annotated_filepath(image)
        if not os.path.isfile(image_path):
            return ('{"error": "File not found"}', empty_img, empty_msk)

        prompt_text = self._extract_prompt(image_path)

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
        # 0. Check for Krea2 metadata first (iTXt chunk keyed "krea-2-turbo-mlx")
        krea2_result = self._extract_krea2_prompt(filepath)
        if krea2_result is not None:
            return krea2_result

        # 1. Load EVERYTHING to memory as one giant string
        raw_memory = self._get_all_raw_text(filepath)
        
        if not raw_memory:
            return '{"error": "No text metadata found in this PNG."}'

        # 2. CLEAN THE MEMORY 
        # Strip the escape backslashes so our search can actually see the text
        clean_memory = raw_memory.replace('\\"', '"').replace('\\n', '\n')

        # 3. Look for the exact string you specified
        target = '{\n  "high_level_description":'
        target_fallback = '{"high_level_description":'
        
        idx = clean_memory.find(target)
        if idx == -1:
            idx = clean_memory.find(target_fallback)

        # 4. If found, grab it and dump the rest
        if idx != -1:
            try:
                parsed_json, _ = json.JSONDecoder().raw_decode(clean_memory[idx:])
                return json.dumps(parsed_json, indent=2, ensure_ascii=False)
            except json.JSONDecodeError:
                return clean_memory[idx:]

        return '{"error": "Metadata found, but no recognised prompt format (Ideogram or Krea2) was found."}'

    def _extract_krea2_prompt(self, filepath: str):
        """
        Reads the Krea2 (krea-2-turbo-mlx) iTXt chunk from a PNG.
        Returns a JSON string with the prompt on success, or None if not found.
        The primary key is "krea-2-turbo-mlx" (full JSON payload).
        Falls back to the plain-text "parameters" chunk used by the same tool.
        """
        _KREA2_KEY = b"krea-2-turbo-mlx"
        _PARAMS_KEY = b"parameters"

        krea2_raw = None
        params_raw = None

        try:
            with open(filepath, "rb") as f:
                sig = f.read(8)
                if sig != b"\x89PNG\r\n\x1a\n":
                    return None
                while True:
                    header = f.read(8)
                    if len(header) < 8:
                        break
                    length = struct.unpack(">I", header[:4])[0]
                    chunk_type = header[4:8]
                    data = f.read(length) if length > 0 else b""
                    f.read(4)  # skip CRC

                    if chunk_type == _CHUNK_iTXt:
                        try:
                            null_idx = data.index(b"\x00")
                            keyword = data[:null_idx]
                            rest = data[null_idx + 1:]
                            comp_flag = rest[0]
                            rest = rest[2:]  # skip comp_flag + comp_method
                            null2 = rest.index(b"\x00")
                            rest = rest[null2 + 1:]  # skip language tag
                            null3 = rest.index(b"\x00")
                            rest = rest[null3 + 1:]  # skip translated keyword
                            text = zlib.decompress(rest).decode("utf-8", errors="replace") if comp_flag else rest.decode("utf-8", errors="replace")
                            if keyword == _KREA2_KEY:
                                krea2_raw = text
                            elif keyword == _PARAMS_KEY and krea2_raw is None:
                                params_raw = text
                        except Exception:
                            pass

                    if chunk_type == b"IEND":
                        break
        except Exception:
            return None

        # Primary: parse the full JSON payload
        if krea2_raw is not None:
            try:
                payload = json.loads(krea2_raw)
                # Return just the prompt field as a clean string,
                # plus the key generation parameters as context.
                result = {"prompt": payload.get("prompt", ""), "source": "krea2"}
                for field in ("seed", "width", "height", "steps", "guidance_scale", "generator", "generator_version"):
                    if field in payload:
                        result[field] = payload[field]
                return json.dumps(result, indent=2, ensure_ascii=False)
            except json.JSONDecodeError:
                return json.dumps({"raw": krea2_raw, "source": "krea2"}, indent=2, ensure_ascii=False)

        # Fallback: plain-text "parameters" chunk (prompt is on the first line)
        if params_raw is not None:
            lines = params_raw.strip().splitlines()
            prompt_line = lines[0].strip() if lines else params_raw.strip()
            return json.dumps({"prompt": prompt_line, "source": "krea2-parameters-chunk"}, indent=2, ensure_ascii=False)

        return None

    def _get_all_raw_text(self, filepath: str) -> str:
        """Reads PNG chunks directly AND uses Pillow. Returns one giant combined string."""
        text_parts = []
        
        # Method 1: Raw PNG chunk reading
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

        # Method 2: Pillow fallback (smash it into the same pile)
        try:
            img = Image.open(filepath)
            if hasattr(img, "text") and img.text:
                text_parts.extend([str(v) for v in img.text.values() if v])
            if img.info:
                for k, v in img.info.items():
                    if k not in ("transparency", "icc_profile", "exif", "dpi", "aspect", "interlace", "gamma") and v:
                        text_parts.append(str(v))
        except Exception:
            pass

        # Smash everything together into one giant block of memory
        return " ".join(text_parts)


NODE_CLASS_MAPPINGS = {
    "LoadImageReadPrompt": LoadImageReadPrompt,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadImageReadPrompt": "Load Image & Read JSON Prompt",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
