You are completely right, I apologize! Because the text was rendered by the chat window, if you highlighted and copied it, you lost the actual markdown formatting symbols (like the `#` and `|` characters). 

Here is the raw markdown source code inside a code block so you can copy and paste the actual formatting into your `README.md` file:

```markdown
# Load Image & Read JSON Prompt

A custom ComfyUI node that loads a PNG image and extracts embedded text metadata (JSON/Prompts) by parsing raw PNG binary chunks. 

It is specifically designed to intelligently bypass standard workflow bloat: if it detects that the PNG contains a ComfyUI workflow, it will automatically scan the workflow nodes, locate the specific Ideogram JSON prompt (starting with `{"high_level_description":`), extract it, and pass *only* that clean prompt downstream.

## ✨ Features

* **Raw Chunk Parsing:** Bypasses Pillow's unreliable metadata handling by directly reading PNG `tEXt`, `zTXt`, and `iTXt` binary chunks.
* **Smart Workflow Interceptor:** Automatically detects ComfyUI workflow JSON and extracts the exact Ideogram prompt without the surrounding node data.
* **A1111 Support:** Gracefully handles standard Automatic1111 `prompt\nNegative prompt:...` parameter blocks by converting them to structured JSON.
* **All-in-One:** Outputs the extracted text alongside standard ComfyUI `IMAGE` and `MASK` tensors, eliminating the need for a separate Load Image node.

## 📦 Installation

1. Navigate to your ComfyUI custom nodes folder:
   ```bash
   ComfyUI/custom_nodes/
   ```
2. Create a new folder named `load_image_read_prompt`.
3. Inside that folder, create a file named `__init__.py` and paste the node's Python code into it.
4. Inside the same folder, create a file named `README.md` and paste this exact text into it.
5. Restart ComfyUI.

Your folder structure should look exactly like this:
```text
ComfyUI/
  └── custom_nodes/
      └── load_image_read_prompt/
          ├── __init__.py
          └── README.md
```

## 🛠️ Usage

1. Right-click the canvas → **Add Node** → **image** → **Load Image & Read JSON Prompt**.
2. Use the dropdown (or the upload button) to select your generated PNG.
3. Connect the `prompt_text` (STRING) output to your text display node (e.g., "Display Any (rgthree)", "Show Text", or any custom text processing node).
4. Connect the `image` and `mask` outputs just like you would with a standard Load Image node.

## 📤 Outputs

| Name | Type | Description |
| :--- | :--- | :--- |
| `prompt_text` | `STRING` | The extracted, cleanly formatted JSON prompt (or an error/warning message if no metadata is found). |
| `image` | `IMAGE` | The image loaded as a standard ComfyUI BHWC float32 tensor. |
| `mask` | `MASK` | The image mask as a standard ComfyUI BW float32 tensor. |

## ⚙️ Settings

* **`image`**: The PNG file to load.
* **`metadata_key`** *(optional)*: 
  * **`auto`** (Default): Automatically searches for the best text chunk. If a ComfyUI workflow is found, it triggers the Smart Interceptor to find your Ideogram prompt.
  * **Custom Key**: If you want to extract a different specific chunk (e.g., type `parameters` to force it to only look for an A1111 parameters block).

## 🐛 Debugging / Console Logs

This node prints highly detailed debug information directly to your ComfyUI terminal/console whenever it runs. If you aren't seeing text in your UI, check your terminal! You will see:

* `[DEBUG] All PNG chunks in file:` (Verifies the PNG actually has text chunks).
* `[DEBUG] Parsed text metadata keys:` (Shows what keys were successfully read).
* `[DEBUG] Detected ComfyUI Workflow... Searching for Ideogram prompt:` (Confirms the smart extractor has taken over).
* `[DEBUG] Found Ideogram prompt in Node '214'...` (Confirms the exact prompt was found and extracted).

This makes it incredibly easy to figure out if an image simply has no metadata, or if the metadata is stored in an unexpected format.
