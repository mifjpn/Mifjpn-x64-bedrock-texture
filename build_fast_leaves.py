import os
import re
import sys
import json
import uuid
import time
import shutil
import zipfile
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

BASE_DIR = Path.cwd()
BASE_BUILD_DIR = BASE_DIR / "_build_texture_64x"
OUT_DIR = BASE_DIR / "_build_fast_leaves_64x"
MCPACK_PATH = BASE_DIR / "Mifjpn-x64-FastLeaves.mcpack"

NOISE_STRENGTH = 0.015
GAUSS_SIGMA = 0.60

LEAF_MAP = {
    "oak_leaves": ("leaves_oak", "leaves_oak_opaque", "leaves_oak_carried"),
    "leaves_oak": ("leaves_oak", "leaves_oak_opaque", "leaves_oak_carried"),
    "leaves_oak_01": ("leaves_oak", "leaves_oak_opaque", "leaves_oak_carried"),
    "spruce_leaves": ("leaves_spruce", "leaves_spruce_opaque", "leaves_spruce_carried"),
    "leaves_spruce": ("leaves_spruce", "leaves_spruce_opaque", "leaves_spruce_carried"),
    "leaves_spruce_01": ("leaves_spruce", "leaves_spruce_opaque", "leaves_spruce_carried"),
    "birch_leaves": ("leaves_birch", "leaves_birch_opaque", "leaves_birch_carried"),
    "leaves_birch": ("leaves_birch", "leaves_birch_opaque", "leaves_birch_carried"),
    "leaves_birch_01": ("leaves_birch", "leaves_birch_opaque", "leaves_birch_carried"),
    "jungle_leaves": ("leaves_jungle", "leaves_jungle_opaque", "leaves_jungle_carried"),
    "leaves_jungle": ("leaves_jungle", "leaves_jungle_opaque", "leaves_jungle_carried"),
    "leaves_jungle_01": ("leaves_jungle", "leaves_jungle_opaque", "leaves_jungle_carried"),
    "acacia_leaves": ("leaves_acacia", "leaves_acacia_opaque", "leaves_acacia_carried"),
    "leaves_acacia": ("leaves_acacia", "leaves_acacia_opaque", "leaves_acacia_carried"),
    "leaves_acacia_01": ("leaves_acacia", "leaves_acacia_opaque", "leaves_acacia_carried"),
    "dark_oak_leaves": ("leaves_big_oak", "leaves_big_oak_opaque", "leaves_big_oak_carried"),
    "leaves_big_oak": ("leaves_big_oak", "leaves_big_oak_opaque", "leaves_big_oak_carried"),
    "leaves_dark_oak_01": ("leaves_big_oak", "leaves_big_oak_opaque", "leaves_big_oak_carried"),
    "mangrove_leaves": ("mangrove_leaves", "mangrove_leaves", "mangrove_leaves_carried"),
    "leaves_mangrove_01": ("mangrove_leaves", "mangrove_leaves", "mangrove_leaves_carried"),
    "cherry_leaves": ("cherry_leaves", "cherry_leaves", "cherry_leaves"),
    "leaves_cherry_blossom_01": ("cherry_leaves", "cherry_leaves", "cherry_leaves"),
    "azalea_leaves": ("azalea_leaves", "azalea_leaves_opaque", "azalea_leaves"),
    "leaves_azalea_01": ("azalea_leaves", "azalea_leaves_opaque", "azalea_leaves"),
    "flowering_azalea_leaves": ("azalea_leaves_flowered", "azalea_leaves_flowered_opaque", "azalea_leaves_flowered"),
    "azalea_leaves_flowered": ("azalea_leaves_flowered", "azalea_leaves_flowered_opaque", "azalea_leaves_flowered"),
    "leaves_flowering_azalea_01": ("azalea_leaves_flowered", "azalea_leaves_flowered_opaque", "azalea_leaves_flowered"),
    "pale_oak_leaves": ("pale_oak_leaves", "pale_oak_leaves_opaque", "pale_oak_leaves"),
}

def write_json_nobom(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def strip_json_comments(text: str) -> str:
    pattern = r'("(?:\\.|[^"\\])*")|(/\*[\s\S]*?\*/|//[^\r\n]*)'
    cleaned = re.sub(pattern, lambda m: m.group(1) if m.group(1) else "", text)
    return re.sub(r",\s*([}\]])", r"\1", cleaned)

def stable_seed(name: str) -> int:
    return int.from_bytes(hashlib.md5(name.encode("utf-8")).digest()[:4], "little") & 0x7FFFFFFF

def make_kernel_np(sigma: float) -> np.ndarray:
    coords = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    g = np.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    k = np.outer(g, g)
    return (k / k.sum()).astype(np.float32)

NP_KERNEL = make_kernel_np(GAUSS_SIGMA)

def circular_blur(arr_f: np.ndarray) -> np.ndarray:
    h, w, _ = arr_f.shape
    if h < 4 or w < 4:
        return arr_f
    pad = np.pad(arr_f, ((1, 1), (1, 1), (0, 0)), mode="wrap")
    out = np.zeros_like(arr_f, dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            out += pad[dy:dy + h, dx:dx + w, :] * NP_KERNEL[dy, dx]
    return out

def normalize_to_64x(arr: np.ndarray) -> np.ndarray:
    """16x/32x/64x/128x いずれの素材でも 64x 基準（縦長アニメ対応）に揃える"""
    h, w, _ = arr.shape
    frames = max(1, h // w) if (w > 0 and h >= w and h % w == 0) else 1
    target_w = 64
    target_h = 64 * frames
    if w == target_w and h == target_h:
        return arr
    im = Image.fromarray(arr, mode="RGBA")
    resample = Image.Resampling.BICUBIC if w > target_w else Image.Resampling.NEAREST
    return np.array(im.resize((target_w, target_h), resample=resample), dtype=np.uint8)

def make_fast_cutout_and_opaque(arr_u8: np.ndarray, seed_val: int, apply_refactor: bool) -> tuple[np.ndarray, np.ndarray]:
    """透過ソート負荷を削る二値カットアウト版と、黒抜けしない不透明(_opaque)版を同時生成"""
    f = arr_u8.astype(np.float32) / 255.0
    if apply_refactor and f.shape[1] >= 128:
        f = circular_blur(f)
    u8_64 = normalize_to_64x(np.clip(np.rint(f * 255.0), 0, 255).astype(np.uint8))
    f64 = u8_64.astype(np.float32) / 255.0

    if apply_refactor:
        rng = np.random.default_rng(seed_val)
        noise = rng.normal(0.0, NOISE_STRENGTH, size=(f64.shape[0], f64.shape[1], 3)).astype(np.float32)
        f64[:, :, :3] = np.clip(f64[:, :, :3] + noise, 0.0, 1.0)

    # 半透明ピクセルを排除して完全二値化（モバイル/RenderDragonのアルファブレンド負荷対策）
    mask = f64[:, :, 3] >= 0.42
    cutout = f64.copy()
    cutout[:, :, 3] = np.where(mask, 1.0, 0.0)

    # _opaque 用：隙間を真っ黒(0,0,0)にせず葉の平均暗色で埋めて自然な塊にする
    opaque = f64.copy()
    if np.any(mask):
        mean_rgb = opaque[:, :, :3][mask].mean(axis=0) * 0.38
    else:
        mean_rgb = np.array([0.18, 0.18, 0.18], dtype=np.float32)
    opaque[:, :, :3] = np.where(mask[:, :, None], opaque[:, :, :3], mean_rgb[None, None, :])
    opaque[:, :, 3] = 1.0

    cut_u8 = np.clip(np.rint(cutout * 255.0), 0, 255).astype(np.uint8)
    opq_u8 = np.clip(np.rint(opaque * 255.0), 0, 255).astype(np.uint8)
    return cut_u8, opq_u8

def inspect_subfolders():
    ignore = {"_build_mcpack", "_build_texture_64x", "_build_fast_leaves_64x", ".git"}
    candidates = []
    print("[Inspect] フォルダ内サブディレクトリ走査:")
    for d in sorted(BASE_DIR.iterdir()):
        if not d.is_dir() or d.name in ignore:
            continue
        pngs = list(d.rglob("*.png"))
        jsons = list(d.rglob("*.json"))
        print(f"  - {d.name}: PNG={len(pngs)}枚, JSON={len(jsons)}個")
        # 500枚超はStratum本体とみなし、それ以外で葉やモデルを含むフォルダをFast Leaves候補にする
        if len(pngs) < 500:
            leaf_related = [p for p in (pngs + jsons) if ("leav" in p.name.lower() or "leaf" in p.name.lower() or p.name.lower() == "blocks.json")]
            if leaf_related or "leav" in d.name.lower() or "leaf" in d.name.lower() or "fast" in d.name.lower():
                candidates.append((d, pngs, jsons))
    return candidates

def main():
    t0 = time.perf_counter()
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    blocks_out = OUT_DIR / "textures" / "blocks"
    blocks_out.mkdir(parents=True, exist_ok=True)

    candidates = inspect_subfolders()
    custom_pngs = []
    blocks_json_src = None

    for d, pngs, jsons in candidates:
        for p in pngs:
            if p.name.lower() != "pack_icon.png" and not p.stem.endswith(("_n", "_s", "_mer", "_normal")):
                if "leav" in p.stem.lower() or "leaf" in p.stem.lower():
                    custom_pngs.append(p)
        for j in jsons:
            if j.name.lower() == "blocks.json":
                blocks_json_src = j

    packed_count = 0
    pbr_copied = 0

    if custom_pngs:
        print(f"[Mode] Fast Leaves 独自PNG検出 ({len(custom_pngs)} 枚) -> 64x 二値透過＋Opaque変換を実行")
        for src in custom_pngs:
            stem = src.stem.lower()
            if stem not in LEAF_MAP:
                continue
            cut_name, opq_name, car_name = LEAF_MAP[stem]
            with Image.open(src) as im:
                arr = np.array(im.convert("RGBA"), dtype=np.uint8)
            cut_u8, opq_u8 = make_fast_cutout_and_opaque(arr, stable_seed(cut_name), apply_refactor=True)
            Image.fromarray(cut_u8, "RGBA").save(blocks_out / f"{cut_name}.png", format="PNG", compress_level=4)
            Image.fromarray(opq_u8, "RGBA").save(blocks_out / f"{opq_name}.png", format="PNG", compress_level=4)
            if car_name != cut_name:
                Image.fromarray(cut_u8, "RGBA").save(blocks_out / f"{car_name}.png", format="PNG", compress_level=4)
            packed_count += 1
    else:
        print("[Mode] 独自葉PNGなし（モデル/設定型 Fast Leaves） -> 変換済み64x葉から軽量カットアウト＆Opaque版を生成")
        if not (BASE_BUILD_DIR / "textures" / "blocks").exists():
            print("[Error] ベース変換フォルダ (_build_texture_64x) が見つかりません。")
            sys.exit(1)

        seen_targets = set()
        for cut_name, opq_name, car_name in LEAF_MAP.values():
            if cut_name in seen_targets:
                continue
            src_png = BASE_BUILD_DIR / "textures" / "blocks" / f"{cut_name}.png"
            if not src_png.exists():
                continue
            seen_targets.add(cut_name)
            with Image.open(src_png) as im:
                arr = np.array(im.convert("RGBA"), dtype=np.uint8)
            cut_u8, opq_u8 = make_fast_cutout_and_opaque(arr, stable_seed(cut_name), apply_refactor=False)
            Image.fromarray(cut_u8, "RGBA").save(blocks_out / f"{cut_name}.png", format="PNG", compress_level=4)
            Image.fromarray(opq_u8, "RGBA").save(blocks_out / f"{opq_name}.png", format="PNG", compress_level=4)
            if car_name != cut_name:
                Image.fromarray(cut_u8, "RGBA").save(blocks_out / f"{car_name}.png", format="PNG", compress_level=4)
            packed_count += 1

    # ベース側に葉の PBR (_mer / _normal) があれば引き継いで質感を維持
    if (BASE_BUILD_DIR / "textures" / "blocks").exists():
        for png_out in list(blocks_out.glob("*.png")):
            stem = png_out.stem
            mer_src = BASE_BUILD_DIR / "textures" / "blocks" / f"{stem}_mer.png"
            nrm_src = BASE_BUILD_DIR / "textures" / "blocks" / f"{stem}_normal.png"
            if not mer_src.exists() and stem.endswith("_opaque"):
                base_s = stem[:-7]
                mer_src = BASE_BUILD_DIR / "textures" / "blocks" / f"{base_s}_mer.png"
                nrm_src = BASE_BUILD_DIR / "textures" / "blocks" / f"{base_s}_normal.png"

            ts_layer = {"color": stem}
            has_pbr = False
            if mer_src.exists():
                shutil.copy2(mer_src, blocks_out / f"{stem}_mer.png")
                ts_layer["metalness_emissive_roughness"] = f"{stem}_mer"
                has_pbr = True
            if nrm_src.exists():
                shutil.copy2(nrm_src, blocks_out / f"{stem}_normal.png")
                ts_layer["normal"] = f"{stem}_normal"
                has_pbr = True
            if has_pbr:
                write_json_nobom(
                    blocks_out / f"{stem}.texture_set.json",
                    {"format_version": "1.16.100", "minecraft:texture_set": ts_layer}
                )
                pbr_copied += 1

    # Bedrock用 blocks.json が同梱されていた場合はBOM/コメントを除去して取り込み
    if blocks_json_src is not None:
        try:
            raw = blocks_json_src.read_text(encoding="utf-8-sig", errors="replace")
            b_data = json.loads(strip_json_comments(raw))
            write_json_nobom(OUT_DIR / "blocks.json", b_data)
            print(f"[Blocks] Fast Leaves の blocks.json を統合: {blocks_json_src.name}")
        except Exception as e:
            print(f"[Warn] blocks.json スキップ: {e}")

    # アイコンと manifest.json (BOMなし)
    icon_cand = blocks_out / "cherry_leaves.png"
    if not icon_cand.exists():
        cands = list(blocks_out.glob("*.png"))
        icon_cand = cands[0] if cands else None
    if icon_cand and icon_cand.exists():
        shutil.copy2(icon_cand, OUT_DIR / "pack_icon.png")

    manifest = {
        "format_version": 2,
        "header": {
            "name": "Mifjpn-x64 Fast Leaves (Addon)",
            "description": "Optional 64x Binary-Cutout & Opaque Fast Leaves Overlay",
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
    write_json_nobom(OUT_DIR / "manifest.json", manifest)

    if MCPACK_PATH.exists():
        MCPACK_PATH.unlink()
    with zipfile.ZipFile(MCPACK_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in OUT_DIR.rglob("*"):
            if fp.is_file():
                zf.write(fp, fp.relative_to(OUT_DIR).as_posix())

    print(f"\n[Done] {time.perf_counter() - t0:.2f}s | 葉セット生成: {packed_count} 種 | PBR付与: {pbr_copied} 件")
    print(f"[Output] {MCPACK_PATH}")

if __name__ == "__main__":
    main()