---
name: houdini
description: Drive SideFX Houdini without the GUI — hython scripts, open a .hip, cook nodes, render a ROP, read errors
triggers: [houdini, hython, .hip, hiplc, hipnc, sidefx, hou module, hbatch, mantra, karma, rop, houdini engine, sop, vex, vop]
apps: [houdini_hython]
version: 1
starter: true
verified:
---
## Facts for this machine
- hython (Houdini's Python with the `hou` module): `{{apps.houdini_hython}}`
- Houdini GUI: `{{apps.houdini_app}}`
- SideFX Launcher (installs Houdini versions): `{{apps.houdini_launcher}}`
- User settings live in `%USERPROFILE%\houdini<major>.<minor>\` (e.g. `houdini22.0\houdini.env`, `packages\`).
- Houdini Engine for Unreal is a plug-in under `C:\Program Files\Side Effects Software\Houdini Engine\Unreal` — it is NOT Houdini. If hython is "not found" above, Houdini itself is not installed: tell the user to install it from the SideFX Launcher, then ask them to run app detection again (Settings → Skills).

## Run a Python script with the hou module (the basic building block)
Write the script to a file (never try to pass long Python on the command line), then:
```
run_command (timeout 600000): "{{apps.houdini_hython}}" "<script.py>" [args…]
```
A script that opens a scene and prints what is in it:
```python
import hou, sys
hou.hipFile.load(sys.argv[1], suppress_save_prompt=True, ignore_load_warnings=True)
for n in hou.node("/obj").children():
    print(n.path(), n.type().name())
```
Check: the command exits 0 and prints node paths. A missing-plugin or version warning prints to stderr but is not fatal (`ignore_load_warnings=True`).

## Cook a node and read its geometry
```python
node = hou.node("/obj/geo1/OUT")      # any SOP
node.cook(force=True)
geo = node.geometry()
print(geo.intrinsicValue("pointcount"), [a.name() for a in geo.pointAttribs()])
```
Errors of a node: `node.errors()` (list of strings) and `node.warnings()`. A cook that fails raises `hou.OperationFailed` — catch it and print `node.errors()`.

## Render a ROP headless (Karma / Mantra / any ROP node)
```python
rop = hou.node("/out/karma1")           # or /stage/karma1 for a LOP render, /out/mantra1 …
rop.parm("trange").set(0)               # 0 = current frame only
rop.parm("picture").set(r"C:\path\frame.$F4.png")   # Karma/Mantra output parm; name differs per ROP: check rop.parms()
hou.setFrame(1)
rop.render(verbose=True, output_progress=True)
```
Check: the image file exists afterwards (list_directory the output folder). For a frame range: `rop.render(frame_range=(1, 24))`.

## Save / export
`hou.hipFile.save(r"C:\path\scene.hip")`. Geometry out of a SOP: `node.geometry().saveToFile(r"C:\path\out.bgeo.sc")` (also `.obj`, `.abc` via the ROP Alembic node).

## Houdini Engine inside Unreal
That is a different workflow (an Unreal plug-in that cooks HDAs). See the `unreal` skill; the Unreal Editor must be running with the plug-in enabled and `hserver` reachable (`{{apps.houdini_launcher}}` keeps the license server at http://localhost:1715).

## Common errors
- `hou.hipFile.load` warns about "Unable to find a plugin / HDA" → the scene uses an asset not installed; the node turns into a placeholder. Report which asset is missing.
- `License error / no license found` → the SideFX license server is not running; tell the user to open the SideFX Launcher and sign in.
- Unicode paths: pass raw strings with forward slashes (`C:/...`) to hou.

## Verify
Done when: the hython command exited 0, you quoted the printed node list / point count / rendered file path in your answer, and no `node.errors()` were left unexplained.
