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

_KREA2_PRIMARY_KEY = "krea-2-turbo-mlx"
_KREA2_PARAMS_MARKER = "Generator: krea-2-turbo-mlx"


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

        # 2.5 Fallback: scan combined metadata for embedded Krea2 payloads
        krea2_embedded = self._extract_krea2_from_text_blob(clean_memory)
        if krea2_embedded is not None:
            return krea2_embedded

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
        Reads the Krea2 (krea-2-turbo-mlx) iTXt chunk from a PNG using Pillow.
        Returns a JSON string with the prompt on success, or None if not found.

        Primary:  img.info["krea-2-turbo-mlx"]  – full JSON payload.
        Fallback: img.info["parameters"]         – plain-text chunk, only when
                  it contains the "Generator: krea-2-turbo-mlx" marker so that
                  ordinary Stable Diffusion "parameters" chunks are never mistaken
                  for Krea2 output.
        """
        try:
            img = Image.open(filepath)
            info = img.info or {}
        except Exception:
            return None

        # Primary: parse the full JSON payload written by krea-2-turbo-mlx
        krea2_raw = info.get(_KREA2_PRIMARY_KEY)
        if krea2_raw is not None:
            payload = self._decode_json_like(krea2_raw)
            if isinstance(payload, dict):
                return self._format_krea2_payload(payload, source="krea2")
            else:
                return json.dumps({"raw": krea2_raw, "source": "krea2"}, indent=2, ensure_ascii=False)

        # Fallback: plain-text "parameters" chunk – only accept it when the
        # Krea2 generator marker is present to avoid false positives from SD images.
        params_raw = info.get("parameters")
        if params_raw is not None and _KREA2_PARAMS_MARKER.lower() in str(params_raw).lower():
            lines = params_raw.strip().splitlines()
            prompt_line = lines[0].strip() if lines else params_raw.strip()
            return json.dumps({"prompt": prompt_line, "source": "krea2-parameters-chunk"}, indent=2, ensure_ascii=False)

        # Fallback: scan all metadata values for Krea2 JSON payloads written under
        # alternate keys (e.g. wrapped/saved by other tools).
        for k, v in info.items():
            if v is None or k in (_KREA2_PRIMARY_KEY, "parameters"):
                continue
            parsed = self._decode_json_like(v)
            if isinstance(parsed, dict):
                parsed_blob = json.dumps(parsed, ensure_ascii=False).lower()
                if "krea-2" in parsed_blob or "krea2" in parsed_blob:
                    return self._format_krea2_payload(parsed, source=f"krea2-{k}")

        return None

    def _decode_json_like(self, value):
        if isinstance(value, dict):
            return value
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="replace")
        if isinstance(value, str):
            value = value.strip()
            if value.startswith("{") and value.endswith("}"):
                try:
                    return json.loads(value)
                except json.JSONDecodeError:
                    return None
        return None

    def _format_krea2_payload(self, payload: dict, source: str) -> str:
        _PROMPT_KEYS = (
            "prompt", "text", "input_prompt", "positive_prompt",
            "prompt_text", "caption", "description", "user_prompt",
            "positive", "prompt_positive",
        )

        prompt_value = None
        nested = payload.get("generation") if isinstance(payload.get("generation"), dict) else {}

        for key in _PROMPT_KEYS:
            if key in payload and payload[key]:
                prompt_value = payload[key]
                break
        if not prompt_value:
            for key in _PROMPT_KEYS:
                if key in nested and nested[key]:
                    prompt_value = nested[key]
                    break

        # If still no prompt found, search every string value recursively
        if not prompt_value:
            prompt_value = self._find_first_string_value(payload, _PROMPT_KEYS)

        result = {"prompt": prompt_value if prompt_value is not None else "", "source": source}
        for field in ("seed", "width", "height", "steps", "guidance_scale", "generator", "generator_version", "model"):
            if field in payload:
                result[field] = payload[field]
            elif field in nested:
                result[field] = nested[field]

        # When no prompt was extracted, attach the full raw payload so nothing is hidden
        if not result["prompt"]:
            result["raw_payload"] = payload

        return json.dumps(result, indent=2, ensure_ascii=False)

    def _find_first_string_value(self, obj, keys: tuple, _depth: int = 0):
        """Recursively search a dict/list for a non-empty string under any of the given keys."""
        if _depth > 5:
            return None
        if isinstance(obj, dict):
            for k in keys:
                v = obj.get(k)
                if isinstance(v, str) and v.strip():
                    return v.strip()
            for v in obj.values():
                result = self._find_first_string_value(v, keys, _depth + 1)
                if result:
                    return result
        elif isinstance(obj, list):
            for item in obj:
                result = self._find_first_string_value(item, keys, _depth + 1)
                if result:
                    return result
        return None

    def _extract_krea2_from_text_blob(self, text_blob: str):
        lower_blob = text_blob.lower()
        if "krea-2" not in lower_blob and "krea2" not in lower_blob:
            return None

        decoder = json.JSONDecoder()
        for idx, char in enumerate(text_blob):
            if char != "{":
                continue
            try:
                parsed_json, _ = decoder.raw_decode(text_blob[idx:])
            except json.JSONDecodeError:
                continue
            if not isinstance(parsed_json, dict):
                continue
            parsed_blob = json.dumps(parsed_json, ensure_ascii=False).lower()
            if "krea-2" in parsed_blob or "krea2" in parsed_blob:
                return self._format_krea2_payload(parsed_json, source="krea2-embedded-json")

        if _KREA2_PARAMS_MARKER.lower() in lower_blob:
            lines = text_blob.strip().splitlines()
            prompt_line = lines[0].strip() if lines else text_blob.strip()
            return json.dumps({"prompt": prompt_line, "source": "krea2-parameters-text"}, indent=2, ensure_ascii=False)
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
