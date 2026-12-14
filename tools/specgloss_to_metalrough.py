"""Rewrites a GLB's KHR_materials_pbrSpecularGlossiness materials as metal-rough, which Bevy reads.

Usage: specgloss_to_metalrough.py <in.glb> <out.glb>

Diffuse becomes base colour and glossiness becomes roughness (1 - glossiness). The materials are
taken as dielectric. A specular-glossiness texture's per-texel glossiness is dropped: the factor
alone sets the roughness.
"""
import json
import struct
import sys


def main(src, dst):
    data = open(src, "rb").read()
    magic, version, _ = struct.unpack_from("<III", data, 0)
    json_len, _ = struct.unpack_from("<II", data, 12)
    gltf = json.loads(data[20 : 20 + json_len])
    rest = data[20 + json_len :]
    ext = "KHR_materials_pbrSpecularGlossiness"
    for material in gltf.get("materials", []):
        sg = material.get("extensions", {}).pop(ext, None)
        if sg is None:
            continue
        pbr = {
            "baseColorFactor": sg.get("diffuseFactor", [1, 1, 1, 1]),
            "metallicFactor": 0.0,
            "roughnessFactor": 1.0 - sg.get("glossinessFactor", 1.0),
        }
        if "diffuseTexture" in sg:
            pbr["baseColorTexture"] = sg["diffuseTexture"]
        material["pbrMetallicRoughness"] = pbr
        if not material["extensions"]:
            del material["extensions"]
    for key in ("extensionsUsed", "extensionsRequired"):
        if key in gltf:
            gltf[key] = [e for e in gltf[key] if e != ext]
            if not gltf[key]:
                del gltf[key]
    text = json.dumps(gltf, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    out = struct.pack("<III", magic, version, 12 + 8 + len(text) + len(rest))
    out += struct.pack("<II", len(text), 0x4E4F534A) + text + rest
    open(dst, "wb").write(out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
