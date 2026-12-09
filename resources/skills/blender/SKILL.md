---
name: blender
description: Run Blender in the background — execute bpy scripts, import/export assets, render frames, read the log
triggers: [blender, bpy, .blend, blender script, render in blender, export fbx, export glb, export obj, 3d model, mesh, blender addon]
apps: [blender]
version: 1
starter: true
verified:
---
## Facts for this machine
- Blender (newest installed): `{{apps.blender}}` (other versions are next to it under `C:\Program Files\Blender Foundation\`).
- Background mode (`-b`) runs without a window and exits when the script ends — this is what run_command needs. Opening Blender with a window is only for the user (use start_process then).
- Add-ons and user config are under `%APPDATA%\Blender Foundation\Blender\<version>\`.

## Run a Python script (the basic building block)
Write the script to a file, then:
```
run_command (timeout 600000): "{{apps.blender}}" -b [scene.blend] --python "<script.py>" -- [script args]
```
Everything after `--` reaches your script in `sys.argv` (read `sys.argv[sys.argv.index("--")+1:]`). Without a .blend, Blender starts from its default scene (a cube, a light, a camera) — use `bpy.ops.wm.read_factory_settings(use_empty=True)` for an empty scene.
Check: exit code 0; your own `print()` lines are in the output (prefix them, e.g. `print("RESULT", …)`, to find them between Blender's chatter).

## Common script patterns
```python
import bpy, sys
# import / export
bpy.ops.import_scene.fbx(filepath=r"C:/in/model.fbx")        # also import_scene.obj / wm.obj_import, import_scene.gltf
bpy.ops.export_scene.gltf(filepath=r"C:/out/model.glb", export_format='GLB')
# inspect
for o in bpy.data.objects: print("RESULT", o.name, o.type, len(o.data.vertices) if o.type == 'MESH' else '')
# save
bpy.ops.wm.save_as_mainfile(filepath=r"C:/out/scene.blend")
```
Use forward slashes or raw strings in Windows paths.

## Render
```
run_command (timeout 1800000): "{{apps.blender}}" -b "scene.blend" -o "C:/out/frame_####" -F PNG -f 1
```
`-f 1` renders frame 1 (`-a` for the whole animation, `-s 1 -e 24` for a range). Set the engine first if needed: `--python-expr "import bpy; bpy.context.scene.render.engine='BLENDER_EEVEE_NEXT'"` (Cycles: `'CYCLES'`, much slower; use `bpy.context.scene.cycles.samples = 16` for a quick check).
Check: `C:/out/frame_0001.png` exists and the output ends with `Saved: …` and `Blender quit`.

## Errors
Python errors appear as a traceback in the output and the exit code is 1. `bpy.ops.*` raising `RuntimeError: Operator bpy.ops... poll() failed` means the context is wrong in background mode — prefer data-level APIs (`bpy.data`, `obj.data.vertices`) over operators, or set `bpy.context.view_layer.objects.active`.

## Verify
Done when the command exited 0, the produced file exists (list_directory), and your answer quotes the `RESULT`/`Saved:` lines.
