
# Load Image & Read JSON Prompt

A custom ComfyUI node that loads a PNG image and extracts the prompt embedded in its metadata. Supports **Ideogram** and **Krea2** (`krea-2-turbo-mlx`) generated images.

For Ideogram images it uses a brute-force approach: dumps **all** text metadata into memory, strips escape characters, finds the string starting with `{"high_level_description":`, and discards the rest.

For Krea2 images it reads the dedicated `krea-2-turbo-mlx` iTXt chunk (or the plain-text `parameters` chunk as a fallback) and returns the prompt together with key generation parameters (seed, size, steps, etc.).

## ✨ Features

* **Ideogram support:** Works flawlessly on both old and new ComfyUI PNG formats by ignoring chunk names and scanning raw memory.
* **Krea2 support:** Reads the `krea-2-turbo-mlx` iTXt JSON chunk written by the [krea-2-turbo-mlx](https://github.com/mapleroyal/krea-2-turbo-mlx) inference tool, with a fallback to the human-readable `parameters` chunk.
* **Auto-detection:** Krea2 is detected first; if no Krea2 metadata is found the node falls back to the Ideogram scanner automatically.
* **Handles Stringified JSON:** Automatically strips ComfyUI's escape characters (`\"`) so it can find Ideogram prompts even when buried deep inside a stringified workflow.
* **All-in-One:** Outputs the clean prompt alongside standard ComfyUI `IMAGE` and `MASK` tensors.

## 📦 Installation

1. Navigate to your ComfyUI custom nodes folder:
   ```bash
   ComfyUI/custom_nodes/
   ```
2. Create a new folder named `load_image_read_prompt`.
3. Inside that folder, create a file named `__init__.py` and paste the node's Python code into it.
4. Inside the same folder, create a file named `README.md` and paste this text into it.
5. Restart ComfyUI.

Your folder structure should look exactly like this:
```text
ComfyUI/custom_nodes/
  └── load_image_read_prompt/
      ├── __init__.py
      └── README.md
```

## 🛠️ Usage

1. Right-click the canvas → **Add Node** → **image** → **Load Image & Read JSON Prompt**.
2. Use the dropdown (or the upload button) to select your generated PNG.
3. Connect the `prompt_text` (STRING) output to your text display node (e.g., "Display Any (rgthree)" or "Show Text").
4. Connect the `image` and `mask` outputs just like you would with a standard Load Image node.

## 📤 Outputs

| Name | Type | Description |
| :--- | :--- | :--- |
| `prompt_text` | `STRING` | The extracted prompt as a JSON string. For Ideogram images this is the full `{"high_level_description": …}` object. For Krea2 images this is a JSON object with `"prompt"` and key generation parameters (`seed`, `width`, `height`, `steps`, etc.) plus a `"source"` field indicating `"krea2"`. If no recognised prompt is found, a JSON error message is returned. |
| `image` | `IMAGE` | The image loaded as a standard ComfyUI BHWC float32 tensor. |
| `mask` | `MASK` | The image mask as a standard ComfyUI BW float32 tensor. |

## ❓ Troubleshooting

* **"No text metadata found"**: The PNG literally has no text chunks. This usually means the image wasn't generated in ComfyUI/A1111/Krea2, or the "Save Image" node had its metadata setting turned to "None".
* **"No recognised prompt format (Ideogram or Krea2) was found"**: The image has metadata, but it doesn't contain an Ideogram `{"high_level_description":` block or a Krea2 `krea-2-turbo-mlx` / `parameters` iTXt chunk.

### Krea2 notes

* Krea2 iTXt metadata is written by the community [krea-2-turbo-mlx](https://github.com/mapleroyal/krea-2-turbo-mlx) local inference tool. The **official** `krea-ai/krea-2` inference script saves images with **no metadata**, so images downloaded from the Krea web app or produced by the official script will not have an extractable prompt.
* The `parameters` fallback chunk uses the same key (`parameters`) as Automatic1111 / ComfyUI SD images. If a non-Krea2 image happens to contain a `parameters` chunk the node will still skip it because the Krea2 path is only triggered when the primary `krea-2-turbo-mlx` chunk is also present — the `parameters` fallback is only used when that primary chunk is absent but a `parameters` chunk exists. In practice, mixing both formats in the same image is extremely unlikely.
