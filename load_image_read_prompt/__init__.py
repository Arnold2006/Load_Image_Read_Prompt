"""
Custom ComfyUI Node: Load Image & Read JSON Prompt
===================================================
Loads a PNG via the file picker, extracts embedded JSON / prompt
metadata by parsing raw PNG chunks directly. If the metadata is a 
ComfyUI Workflow, it specifically searches for the Ideogram prompt.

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
            return (msg, empty_img, empty_msk)

        # 1) extract prompt text via RAW chunk parsing
        prompt_text = self._extract_prompt(image_path, metadata_key)

        # guarantee non-empty
        if not prompt_text or not prompt_text.strip():
            prompt_text = json.dumps({
                "warning": "Metadata was found but the value was empty.",
                "hint": "Try a different image, or set metadata_key to a specific key.",
            }, indent=2)

        # 2) always log to console
        print(f"\n{'='*60}")
        print(f"[LoadImageReadPrompt] File : {image}")
        print(f"[LoadImageReadPrompt] Key  : {metadata_key}")
        print(f"[LoadImageReadPrompt] Chars: {len(prompt_text)}")
        print(f"{'─'*60}")
        print(prompt_text if len(prompt_text) <= 3000
              else prompt_text[:3000] + "\n... (truncated)")
        print(f"{'='*60}\n")

        # 3) load image tensors via Pillow (only for pixel data)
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

        return (
            prompt_text,
            torch.from_numpy(np_img)[None,],
            torch.from_numpy(np_msk)[None,],
        )

    # ── metadata extraction (RAW PNG chunk parser) ─────────────────────
    def _extract_prompt(self, filepath: str, metadata_key: str) -> str:
        try:
            chunks = self._read_png_chunks(filepath)
            chunk_types = [ct for ct, _ in chunks]
            print(f"[DEBUG] All PNG chunks in file: {chunk_types}")

            metadata = {}
            for chunk_type, chunk_data in chunks:
                if chunk_type == _CHUNK_tEXt:
                    parsed = self._parse_tEXt(chunk_data)
                    if parsed: metadata.update(parsed)
                elif chunk_type == _CHUNK_zTXt:
                    parsed = self._parse_zTXt(chunk_data)
                    if parsed: metadata.update(parsed)
                elif chunk_type == _CHUNK_iTXt:
                    parsed = self._parse_iTXt(chunk_data)
                    if parsed: metadata.update(parsed)

            print(f"[DEBUG] Parsed text metadata keys: {list(metadata.keys())}")

            if not metadata:
                metadata = self._pillow_fallback(filepath)
                if metadata:
                    print(f"[DEBUG] Pillow fallback found keys: {list(metadata.keys())}")

            if not metadata:
                return json.dumps({
                    "error": "No text metadata found in this image.",
                    "chunks_found": chunk_types,
                }, indent=2)

            # ── specific key requested ──
            if metadata_key and metadata_key.lower() != "auto":
                match = self._find_key(metadata, metadata_key)
                if match is not None:
                    return self._try_parse_json(metadata[match])
                return json.dumps({
                    "error": f"Key '{metadata_key}' not found.",
                    "available_keys": list(metadata.keys()),
                }, indent=2, ensure_ascii=False)

            # ── auto-detect known keys ──
            for key in (
                "prompt", "Prompt", "PROMPT",
                "parameters", "Parameters",
                "workflow", "Workflow",
                "Description", "description",
                "comment", "Comment",
                "json", "JSON",
            ):
                match = self._find_key(metadata, key)
                if match is not None:
                    parsed = self._try_parse_json(metadata[match])
                    if parsed:
                        # ── SMART WORKFLOW INTERCEPT ──
                        if self._is_comfyui_workflow(parsed):
                            print(f"[DEBUG] Detected ComfyUI Workflow in key '{match}'. Searching for Ideogram prompt...")
                            return self._extract_ideogram_prompt(parsed)
                        return parsed

            # ── scan every key for valid JSON ──
            for key, value in metadata.items():
                parsed = self._try_parse_json(value)
                if parsed and '"error"' not in parsed[:30]:
                    # ── SMART WORKFLOW INTERCEPT ──
                    if self._is_comfyui_workflow(parsed):
                        print(f"[DEBUG] Detected ComfyUI Workflow in key '{key}'. Searching for Ideogram prompt...")
                        return self._extract_ideogram_prompt(parsed)
                    return parsed

            # ── dump everything ──
            return json.dumps(metadata, indent=2, default=str, ensure_ascii=False)

        except Exception as exc:
            import traceback
            traceback.print_exc()
            return json.dumps({"error": str(exc)}, indent=2)

    # ── IDEOGRAM PROMPT EXTRACTOR ──────────────────────────────────────
    @staticmethod
    def _is_comfyui_workflow(text: str) -> bool:
        """Check if JSON string looks like a ComfyUI workflow."""
        try:
            data = json.loads(text)
            if not isinstance(data, dict) or not data:
                return False
            first_node = next(iter(data.values()))
            return isinstance(first_node, dict) and "class_type" in first_node and "inputs" in first_node
        except Exception:
            return False

    @staticmethod
    def _extract_ideogram_prompt(workflow_json_str: str) -> str:
        """
        Scans a ComfyUI workflow JSON specifically for a string value
        that starts with '{"high_level_description":'
        """
        try:
            workflow = json.loads(workflow_json_str)
        except json.JSONDecodeError:
            return workflow_json_str

        target_prefix = '{"high_level_description":'

        for node_id, node_data in workflow.items():
            if not isinstance(node_data, dict) or "inputs" not in node_data:
                continue
            
            # Check all input values in this node
            for input_key, value in node_data["inputs"].items():
                if isinstance(value, str) and value.strip().startswith(target_prefix):
                    print(f"[DEBUG] Found Ideogram prompt in Node '{node_id}' (Input: '{input_key}')")
                    try:
                        # Parse the inner stringified JSON to pretty-print it properly
                        parsed = json.loads(value)
                        return json.dumps(parsed, indent=2, ensure_ascii=False)
                    except json.JSONDecodeError:
                        # If it fails to parse for some reason, just return the raw string
                        return value

        # If we get here, it was a workflow but didn't contain the specific Ideogram prompt
        return json.dumps({
            "info": "ComfyUI Workflow detected, but no string starting with '{\"high_level_description\":' was found inside it."
        }, indent=2)

    # ── raw PNG binary chunk reader ────────────────────────────────────
    @staticmethod
    def _read_png_chunks(filepath: str):
        chunks = []
        with open(filepath, "rb") as f:
            sig = f.read(8)
            if sig != b"\x89PNG\r\n\x1a\n":
                print("[DEBUG] File is not a valid PNG!")
                return chunks

            while True:
                header = f.read(8)
                if len(header) < 8:
                    break

                length = struct.unpack(">I", header[:4])[0]
                chunk_type = header[4:8]
                data = f.read(length) if length > 0 else b""
                _crc = f.read(4) 

                chunks.append((chunk_type.decode("ascii", errors="replace"), data))

                if chunk_type == b"IEND":
                    break
        return chunks

    # ── individual chunk parsers ───────────────────────────────────────
    @staticmethod
    def _parse_tEXt(data: bytes):
        try:
            null_idx = data.find(b"\x00")
            if null_idx == -1:
                text = data.decode("utf-8", errors="replace")
                return {"raw_text": text}
            keyword = data[:null_idx].decode("utf-8", errors="replace")
            text = data[null_idx + 1 :].decode("utf-8", errors="replace")
            return {keyword: text}
        except Exception as exc:
            print(f"[DEBUG] Failed to parse tEXt chunk: {exc}")
            return None

    @staticmethod
    def _parse_zTXt(data: bytes):
        try:
            null_idx = data.index(b"\x00")
            keyword = data[:null_idx].decode("utf-8", errors="replace")
            compressed = data[null_idx + 2 :]
            text = zlib.decompress(compressed).decode("utf-8", errors="replace")
            return {keyword: text}
        except Exception as exc:
            print(f"[DEBUG] Failed to parse zTXt chunk: {exc}")
            return None

    @staticmethod
    def _parse_iTXt(data: bytes):
        try:
            null_idx = data.index(b"\x00")
            keyword = data[:null_idx].decode("utf-8", errors="replace")
            rest = data[null_idx + 1 :]
            comp_flag = rest[0]
            rest = rest[2:]
            null2 = rest.index(b"\x00")
            rest = rest[null2 + 1 :]
            null3 = rest.index(b"\x00")
            rest = rest[null3 + 1 :]
            if comp_flag:
                text = zlib.decompress(rest).decode("utf-8", errors="replace")
            else:
                text = rest.decode("utf-8", errors="replace")
            return {keyword: text}
        except Exception as exc:
            print(f"[DEBUG] Failed to parse iTXt chunk: {exc}")
            return None

    # ── Pillow fallback ────────────────────────────────────────────────
    @staticmethod
    def _pillow_fallback(filepath: str):
        try:
            img = Image.open(filepath)
            metadata = {}
            if hasattr(img, "text") and img.text:
                metadata.update(img.text)
            if img.info:
                metadata.update(img.info)
            for k in ("transparency", "icc_profile", "exif", "dpi", "aspect", "interlace", "gamma"):
                metadata.pop(k, None)
            return metadata if metadata else None
        except Exception:
            return None

    # ── helpers ────────────────────────────────────────────────────────
    @staticmethod
    def _find_key(metadata: dict, target: str):
        low = target.lower()
        for k in metadata:
            if k.lower() == low:
                return k
        return None

    @staticmethod
    def _try_parse_json(text) -> str:
        if not isinstance(text, str):
            text = str(text)
        if not text.strip():
            return json.dumps({"info": "This metadata value is empty."}, indent=2)

        try:
            parsed = json.loads(text)
            return json.dumps(parsed, indent=2, ensure_ascii=False)
        except (json.JSONDecodeError, ValueError):
            pass

        if "Negative prompt:" in text or "Steps:" in text:
            positive = ""
            negative = ""
            settings_raw = ""
            parts = text.split("Negative prompt:", 1)
            positive = parts[0].strip()
            if len(parts) > 1:
                rest = parts[1]
                sp = rest.split("\nSteps:", 1)
                negative = sp[0].strip()
                if len(sp) > 1:
                    settings_raw = "Steps:" + sp[1].strip()
            result = {"positive_prompt": positive}
            if negative: result["negative_prompt"] = negative
            if settings_raw: result["settings"] = settings_raw
            return json.dumps(result, indent=2, ensure_ascii=False)

        return text


# ── registration ───────────────────────────────────────────────────────
NODE_CLASS_MAPPINGS = {
    "LoadImageReadPrompt": LoadImageReadPrompt,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadImageReadPrompt": "Load Image & Read JSON Prompt",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]