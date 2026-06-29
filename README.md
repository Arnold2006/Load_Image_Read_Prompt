
# Load Image & Read JSON Prompt

A custom ComfyUI node that loads a PNG image and extracts the exact Ideogram JSON prompt embedded inside it, ignoring all the other workflow bloat.

Instead of trying to cleverly parse ComfyUI's complex nested JSON structures (which often fail depending on how the image was saved), this node uses a brute-force approach: it dumps **all** text metadata into memory, strips away the escape characters, finds the exact string starting with `{"high_level_description":`, grabs it, and discards the rest.

## ✨ Features

* **Brute-Force Reliability:** Works flawlessly on both old and new ComfyUI PNG formats by ignoring chunk names and just scanning the raw memory.
* **Handles Stringified JSON:** Automatically strips ComfyUI's escape characters (`\"`) so it can find your prompt even when it's buried deep inside a stringified workflow.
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
| `prompt_text` | `STRING` | The extracted, cleanly formatted Ideogram JSON prompt. If the exact string isn't found, it returns a JSON error message explaining why. |
| `image` | `IMAGE` | The image loaded as a standard ComfyUI BHWC float32 tensor. |
| `mask` | `MASK` | The image mask as a standard ComfyUI BW float32 tensor. |

## ❓ Troubleshooting

* **"No text metadata found"**: The PNG literally has no text chunks. This usually means the image wasn't generated in ComfyUI/A1111, or the "Save Image" node had its metadata setting turned to "None".
* **"Exact Ideogram prompt string was not located"**: The image has metadata, but it doesn't contain a prompt starting with `{"high_level_description":`. 
