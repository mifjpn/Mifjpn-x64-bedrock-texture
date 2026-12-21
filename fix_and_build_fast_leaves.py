import json
import uuid
import time
import shutil
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

BASE_DIR = Path.cwd()
BASE_BUILD_DIR = BASE_DIR / "_build_texture_64x"
BASE_BLOCKS_DIR = BASE_BUILD_DIR / "textures" / "blocks"
BASE_MCPACK = BASE_DIR / "Mifjpn-x64-Texture.mcpack"

FAST_OUT_DIR = BASE_DIR / "_build_fast_leaves_64x"
FAST_BLOCKS_DIR = FAST_OUT_DIR / "textures" / "blocks"
FAST_MCPACK = BASE_DIR / "Mifjpn-x64-FastLeaves.mcpack"

# 統合版の全樹種ターゲット: key -> (通常名, 不透明名, carried名)
LEAF_TARGETS = {
    "oak": ("leaves_oak", "leaves_oak_opaque", "leaves_oak_carried"),
    "spruce": ("leaves_spruce", "leaves_spruce_opaque", "leaves_spruce_carried"),
    "birch": ("leaves_birch", "leaves_birch_opaque", "leaves_birch_carried"),
    "jungle": ("leaves_jungle", "leaves_jungle_opaque", "leaves_jungle_carried"),
    "acacia": ("leaves_acacia", "leaves_acacia_opaque", "leaves_acacia_carried"),
    "dark_oak": ("leaves_big_oak", "leaves_big_oak_opaque", "leaves_big_oak_carried"),
    "mangrove": ("mangrove_leaves", "mangrove_leaves_opaque", "mangrove_leaves_carried"),
    "cherry": ("cherry_leaves", "cherry_leaves_opaque", "cherry_leaves"),
    "azalea": ("azalea_leaves", "azalea_leaves_opaque", "azalea_leaves"),
    "flowering_azalea": ("azalea_leaves_flowered", "azalea_leaves_flowered_opaque", "azalea_leaves_flowered"),
}

def write_json_nobom(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def classify_species(p: Path):
    s = f"{p.parent.name.lower()}/{p.stem.lower()}"
    if "leav" not in s or "bamboo" in s:
        return None
    if "flowering_azalea" in s or "flowered" in s:
        return "flowering_azalea"
    if "azalea" in s:
        return "azalea"
    if "dark_oak" in s or "big_oak" in s or "dark" in s:
        return "dark_oak"
    if "spruce" in s:
        return "spruce"
    if "birch" in s:
        return "birch"
    if "jungle" in s:
        return "jungle"
    if "acacia" in s:
        return "acacia"
    if "mangrove" in s:
        return "mangrove"
    if "cherry" in s:
        return "cherry"
    if "oak" in s:
        return "oak"
    return None

def find_converted_leaf_sources() -> dict[str, Path]:
    found = {}
    all_pngs = sorted(
        [
            p for p in BASE_BLOCKS_DIR.rglob("*.png")
            if not p.stem.endswith(("_mer", "_normal"))
        ],
        key=lambda x: (0 if x.stem.endswith("_01") else 1, len(x.stem), str(x))
    )
    for p in all_pngs:
        sp = classify_species(p)
        if sp and sp not in found:
            found[sp] = p
    # Stratum側でダークオーク葉がオーク葉と共通(バイオーム着色)の場合はoakをフォールバック割り当て
    if "dark_oak" not in found and "oak" in found:
        found["dark_oak"] = found["oak"]
    return found

def copy_with_pbr(src_color: Path, dest_dir: Path, target_name: str, override_rgba: np.ndarray = None) -> bool:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_color = dest_dir / f"{target_name}.png"
    if override_rgba is not None:
        Image.fromarray(override_rgba, mode="RGBA").save(dest_color, format="PNG", compress_level=4)
    else:
        if src_color.resolve() != dest_color.resolve():
            shutil.copy2(src_color, dest_color)

    mer_src = src_color.with_name(f"{src_color.stem}_mer.png")
    nrm_src = src_color.with_name(f"{src_color.stem}_normal.png")

    ts_layer = {"color": target_name}
    has_pbr = False
    if mer_src.exists():
        dest_mer = dest_dir / f"{target_name}_mer.png"
        if mer_src.resolve() != dest_mer.resolve():
            shutil.copy2(mer_src, dest_mer)
        ts_layer["metalness_emissive_roughness"] = f"{target_name}_mer"
        has_pbr = True
    if nrm_src.exists():
        dest_nrm = dest_dir / f"{target_name}_normal.png"
        if nrm_src.resolve() != dest_nrm.resolve():
            shutil.copy2(nrm_src, dest_nrm)
        ts_layer["normal"] = f"{target_name}_normal"
        has_pbr = True

    if has_pbr:
        write_json_nobom(
            dest_dir / f"{target_name}.texture_set.json",
            {"format_version": "1.16.100", "minecraft:texture_set": ts_layer}
        )
    return has_pbr

def make_fast_variants(src_color: Path) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(src_color) as im:
        arr = np.array(im.convert("RGBA"), dtype=np.float32) / 255.0

    # 半透明境界を完全二値化（アルファソート負荷削減）
    mask = arr[:, :, 3] >= 0.42
    cutout = arr.copy()
    cutout[:, :, 3] = np.where(mask, 1.0, 0.0)

    # _opaque 用：透過穴を黒(0,0,0)にせず葉の暗色平均で埋めて「美しい葉: OFF」時の黒潰れを防止
    opaque = arr.copy()
    mean_rgb = (opaque[:, :, :3][mask].mean(axis=0) * 0.38) if np.any(mask) else np.array([0.18, 0.18, 0.18], dtype=np.float32)
    opaque[:, :, :3] = np.where(mask[:, :, None], opaque[:, :, :3], mean_rgb[None, None, :])
    opaque[:, :, 3] = 1.0

    return (
        np.clip(np.rint(cutout * 255.0), 0, 255).astype(np.uint8),
        np.clip(np.rint(opaque * 255.0), 0, 255).astype(np.uint8),
    )

def pack_zip(src_root: Path, out_mcpack: Path):
    if out_mcpack.exists():
        out_mcpack.unlink()
    with zipfile.ZipFile(out_mcpack, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in src_root.rglob("*"):
            if fp.is_file():
                zf.write(fp, fp.relative_to(src_root).as_posix())

def main():
    t0 = time.perf_counter()
    if not BASE_BLOCKS_DIR.exists():
        raise SystemExit("[Error] _build_texture_64x が見つかりません。")

    sources = find_converted_leaf_sources()
    print(f"[Detect] サブフォルダから検出した葉テクスチャ: {len(sources)} 樹種")
    for sp, p in sorted(sources.items()):
        print(f"  - {sp:17s} <- {p.relative_to(BASE_BLOCKS_DIR)}")

    if FAST_OUT_DIR.exists():
        shutil.rmtree(FAST_OUT_DIR)
    FAST_BLOCKS_DIR.mkdir(parents=True, exist_ok=True)

    base_fixed = 0
    fast_built = 0
    pbr_count = 0

    for sp, src_png in sources.items():
        cut_name, opq_name, car_name = LEAF_TARGETS[sp]
        cut_u8, opq_u8 = make_fast_variants(src_png)

        # 1) ベースパック側 (textures/blocks/ 直下へ配置修正 + _opaque は暗色埋め版を配置)
        copy_with_pbr(src_png, BASE_BLOCKS_DIR, cut_name)
        copy_with_pbr(src_png, BASE_BLOCKS_DIR, opq_name, override_rgba=opq_u8)
        if car_name != cut_name:
            copy_with_pbr(src_png, BASE_BLOCKS_DIR, car_name)
        base_fixed += 1

        # 2) FastLeaves アドオン側 (通常・carriedを二値カットアウト化、_opaqueを暗色埋め不透明化)
        if copy_with_pbr(src_png, FAST_BLOCKS_DIR, cut_name, override_rgba=cut_u8):
            pbr_count += 1
        if opq_name != cut_name:
            if copy_with_pbr(src_png, FAST_BLOCKS_DIR, opq_name, override_rgba=opq_u8):
                pbr_count += 1
        if car_name not in (cut_name, opq_name):
            if copy_with_pbr(src_png, FAST_BLOCKS_DIR, car_name, override_rgba=cut_u8):
                pbr_count += 1
        fast_built += 1

    # FastLeaves のアイコンと manifest.json (BOMなし)
    icon_src = FAST_BLOCKS_DIR / "cherry_leaves.png"
    if not icon_src.exists():
        cands = list(FAST_BLOCKS_DIR.glob("*.png"))
        icon_src = cands[0] if cands else None
    if icon_src and icon_src.exists():
        shutil.copy2(icon_src, FAST_OUT_DIR / "pack_icon.png")

    manifest = {
        "format_version": 2,
        "header": {
            "name": "Mifjpn-x64 Fast Leaves (Addon)",
            "description": "Optional 64x Binary-Cutout & Shaded-Opaque Fast Leaves",
            "uuid": str(uuid.uuid4()),
            "version": [1, 0, 0],
            "min_engine_version": [1, 21, 0]
        },
        "modules": [
            {
                "type": "resources",
                "uuid": str(uuid.uuid4()),
                "version": [1, 0, 0]
            }
        ],
        "capabilities": ["pbr"]
    }
    write_json_nobom(FAST_OUT_DIR / "manifest.json", manifest)

    # 両方の .mcpack を最新状態で出力
    pack_zip(BASE_BUILD_DIR, BASE_MCPACK)
    pack_zip(FAST_OUT_DIR, FAST_MCPACK)

    dt = time.perf_counter() - t0
    print(f"\n[Done] {dt:.2f}s | ベース葉直下修正: {base_fixed} 樹種 | FastLeaves生成: {fast_built} 樹種 (PBRセット: {pbr_count} 件)")
    print(f"[Updated] {BASE_MCPACK}")
    print(f"[Output]  {FAST_MCPACK}")

if __name__ == "__main__":
    main()