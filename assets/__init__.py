"""ASSETS = the object-model folder (meshes, collision pieces, model.json, grasps, objects.yaml, specs.yaml).
Every consumer reads it through this one constant: moving the folder = changing this line (and the folder)."""
import pathlib

ASSETS = pathlib.Path(__file__).resolve().parent
