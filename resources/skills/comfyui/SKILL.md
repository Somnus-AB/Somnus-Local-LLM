---
name: comfyui
description: Start ComfyUI and run image/video workflows through its HTTP API (queue a workflow JSON, wait, fetch the output)
triggers: [comfyui, comfy, stable diffusion, workflow json, generate an image, image generation, txt2img, img2img, checkpoint, lora image, flux, sdxl]
apps: [comfyui]
version: 1
starter: true
verified:
---
## Facts for this machine
- ComfyUI (desktop app): `{{apps.comfyui}}`. The desktop app serves the API on http://127.0.0.1:8000 (a source install uses http://127.0.0.1:8188). Check which answers: `http_request GET http://127.0.0.1:8000/system_stats` then `:8188`.
- Models (checkpoints, loras, vae) live in the app's `models\` folders; outputs in `output\`; the app shows both folders under Settings → Server config. Ask the user for the folder if you need to place a model.
- One generation uses the GPU fully — do not start two at once. Ollama models and ComfyUI compete for VRAM: a large Ollama model loaded at the same time can push ComfyUI into "out of memory".

## Start it (only if the API does not answer)
```
start_process (wait_for "To see the GUI go to" or "Starting server"): "{{apps.comfyui}}"
```
Then poll `GET /system_stats` until it answers (JSON with `system.os`, `devices[0].vram_total`).

## Run a workflow through the API
1. Get a workflow in **API format**: in the ComfyUI window, Settings → enable "Dev mode", then "Save (API format)". The user may already have one; ask for the file. (The normal saved workflow format is NOT accepted by the API.)
2. Edit the prompt/seed in the JSON: find the node whose `class_type` is `CLIPTextEncode` (`inputs.text` = positive prompt), `KSampler` (`inputs.seed`, `steps`), `SaveImage` (`inputs.filename_prefix`).
3. Queue it:
```
http_request POST http://127.0.0.1:8000/prompt   body: {"prompt": <the API-format JSON>, "client_id": "somnus"}
```
Response: `{"prompt_id": "…"}`.
4. Wait and poll `GET /history/<prompt_id>` every 5 s until it returns a non-empty object; `outputs.<nodeId>.images[0].filename` is the result.
5. Fetch it: `GET /view?filename=<filename>&type=output` (binary PNG) or read it from the output folder; show it with view_image.
Check: the history entry has `status.status_str == "success"` and the file exists.

## Errors
- `GET /history` stays empty for minutes → look at `GET /queue` (`queue_running`); a `{"error": …}` in the POST response names the invalid node/input (e.g. a checkpoint file name that does not exist: `GET /object_info/CheckpointLoaderSimple` lists valid names).
- `CUDA out of memory` → lower the resolution or stop other GPU users (`ollama ps` shows loaded Ollama models; `ollama stop <model>` frees VRAM).

## Verify
Done when the image file exists, you viewed it (view_image) and described what it shows, and your answer gives the file path and the seed used.
