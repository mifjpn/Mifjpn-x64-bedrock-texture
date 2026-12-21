import os
import sys
import json
import uuid
import time
import shutil
import zipfile
import hashlib
import traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

BASE_DIR = Path.cwd()
OUT_DIR = BASE_DIR / "_build_texture_64x"
MCPACK_PATH = BASE_DIR / "Mifjpn-x64-Texture.mcpack"
ERR_LOG = BASE_DIR / "texture_error_report.log"
UNFIXED_LOG = BASE_DIR / "texture_unfixed_files.txt"

NOISE_STRENGTH = 0.018
GAUSS_SIGMA = 0.65
WORKERS = min(24, max(4, os.cpu_count() or 16))

def build_block_aliases() -> dict[str, list[str]]:
    aliases = {
        # 草・土・自然系
        "grass_block_top": ["grass_top"],
        "grass_block_side": ["grass_side"],
        "grass_block_side_overlay": ["grass_side_carried"],
        "grass_block_snow": ["grass_side_snowed"],
        "dirt_path_top": ["grass_path_top"],
        "dirt_path_side": ["grass_path_side"],
        "podzol_top": ["dirt_podzol_top"],
        "podzol_side": ["dirt_podzol_side"],
        "rooted_dirt": ["dirt_with_roots"],
        "farmland": ["farmland_dry"],
        "farmland_moist": ["farmland_wet"],
        "short_grass": ["tallgrass"],
        "grass": ["tallgrass"],
        "tall_grass_top": ["double_plant_grass_top"],
        "tall_grass_bottom": ["double_plant_grass_bottom"],
        "large_fern_top": ["double_plant_fern_top"],
        "large_fern_bottom": ["double_plant_fern_bottom"],
        "dead_bush": ["deadbush"],
        "lily_pad": ["waterlily"],
        "sugar_cane": ["reeds"],
        "cobweb": ["web"],
        "spawner": ["mob_spawner"],
        "packed_ice": ["ice_packed"],
        "slime_block": ["slime"],
        "magma_block": ["magma"],

        # 葉（通常名 + Fast Leaves 連番 _01 系対応）
        "oak_leaves": ["leaves_oak", "leaves_oak_opaque", "leaves_oak_carried"],
        "leaves_oak_01": ["leaves_oak", "leaves_oak_opaque", "leaves_oak_carried"],
        "spruce_leaves": ["leaves_spruce", "leaves_spruce_opaque", "leaves_spruce_carried"],
        "leaves_spruce_01": ["leaves_spruce", "leaves_spruce_opaque", "leaves_spruce_carried"],
        "birch_leaves": ["leaves_birch", "leaves_birch_opaque", "leaves_birch_carried"],
        "leaves_birch_01": ["leaves_birch", "leaves_birch_opaque", "leaves_birch_carried"],
        "jungle_leaves": ["leaves_jungle", "leaves_jungle_opaque", "leaves_jungle_carried"],
        "leaves_jungle_01": ["leaves_jungle", "leaves_jungle_opaque", "leaves_jungle_carried"],
        "acacia_leaves": ["leaves_acacia", "leaves_acacia_opaque", "leaves_acacia_carried"],
        "leaves_acacia_01": ["leaves_acacia", "leaves_acacia_opaque", "leaves_acacia_carried"],
        "dark_oak_leaves": ["leaves_big_oak", "leaves_big_oak_opaque", "leaves_big_oak_carried"],
        "leaves_dark_oak_01": ["leaves_big_oak", "leaves_big_oak_opaque", "leaves_big_oak_carried"],
        "mangrove_leaves": ["mangrove_leaves", "mangrove_leaves_carried"],
        "leaves_mangrove_01": ["mangrove_leaves", "mangrove_leaves_carried"],
        "cherry_leaves": ["cherry_leaves"],
        "leaves_cherry_blossom_01": ["cherry_leaves"],
        "azalea_leaves": ["azalea_leaves", "azalea_leaves_opaque"],
        "leaves_azalea_01": ["azalea_leaves", "azalea_leaves_opaque"],
        "flowering_azalea_leaves": ["azalea_leaves_flowered", "azalea_leaves_flowered_opaque"],
        "leaves_flowering_azalea_01": ["azalea_leaves_flowered", "azalea_leaves_flowered_opaque"],

        # 木材・原木・ドア
        "oak_planks": ["planks_oak"],
        "spruce_planks": ["planks_spruce"],
        "birch_planks": ["planks_birch"],
        "jungle_planks": ["planks_jungle"],
        "acacia_planks": ["planks_acacia"],
        "dark_oak_planks": ["planks_big_oak"],
        "oak_log": ["log_oak"],
        "oak_log_top": ["log_oak_top"],
        "spruce_log": ["log_spruce"],
        "spruce_log_top": ["log_spruce_top"],
        "birch_log": ["log_birch"],
        "birch_log_top": ["log_birch_top"],
        "jungle_log": ["log_jungle"],
        "jungle_log_top": ["log_jungle_top"],
        "acacia_log": ["log_acacia"],
        "acacia_log_top": ["log_acacia_top"],
        "dark_oak_log": ["log_big_oak"],
        "dark_oak_log_top": ["log_big_oak_top"],
        "oak_trapdoor": ["trapdoor"],
        "oak_door_top": ["door_wood_upper"],
        "oak_door_bottom": ["door_wood_lower"],
        "spruce_door_top": ["door_spruce_upper"],
        "spruce_door_bottom": ["door_spruce_lower"],
        "birch_door_top": ["door_birch_upper"],
        "birch_door_bottom": ["door_birch_lower"],
        "jungle_door_top": ["door_jungle_upper"],
        "jungle_door_bottom": ["door_jungle_lower"],
        "acacia_door_top": ["door_acacia_upper"],
        "acacia_door_bottom": ["door_acacia_lower"],
        "dark_oak_door_top": ["door_dark_oak_upper"],
        "dark_oak_door_bottom": ["door_dark_oak_lower"],
        "iron_door_top": ["door_iron_upper"],
        "iron_door_bottom": ["door_iron_lower"],

        # 石材・レンガ・鉱物系
        "mossy_cobblestone": ["cobblestone_mossy"],
        "stone_bricks": ["stonebrick"],
        "mossy_stone_bricks": ["stonebrick_mossy"],
        "cracked_stone_bricks": ["stonebrick_cracked"],
        "chiseled_stone_bricks": ["stonebrick_carved"],
        "bricks": ["brick"],
        "nether_bricks": ["nether_brick"],
        "red_nether_bricks": ["red_nether_brick"],
        "end_stone_bricks": ["end_bricks"],
        "sandstone": ["sandstone_normal"],
        "chiseled_sandstone": ["sandstone_carved"],
        "cut_sandstone": ["sandstone_smooth"],
        "red_sandstone": ["red_sandstone_normal"],
        "chiseled_red_sandstone": ["red_sandstone_carved"],
        "cut_red_sandstone": ["red_sandstone_smooth"],
        "smooth_stone": ["stone_slab_top"],
        "smooth_stone_slab_side": ["stone_slab_side"],
        "andesite": ["stone_andesite"],
        "polished_andesite": ["stone_andesite_smooth"],
        "diorite": ["stone_diorite"],
        "polished_diorite": ["stone_diorite_smooth"],
        "granite": ["stone_granite"],
        "polished_granite": ["stone_granite_smooth"],
        "prismarine": ["prismarine_rough"],
        "dark_prismarine": ["prismarine_dark"],
        "terracotta": ["hardened_clay"],

        # 設備・レッドストーン・流体
        "furnace_front": ["furnace_front_off"],
        "blast_furnace_front": ["blast_furnace_front_off"],
        "smoker_front": ["smoker_front_off"],
        "redstone_lamp": ["redstone_lamp_off"],
        "torch": ["torch_on"],
        "redstone_torch": ["redstone_torch_on"],
        "repeater": ["repeater_off"],
        "comparator": ["comparator_off"],
        "rail": ["rail_normal"],
        "rail_corner": ["rail_normal_turned"],
        "powered_rail": ["rail_golden"],
        "powered_rail_on": ["rail_golden_powered"],
        "detector_rail": ["rail_detector"],
        "detector_rail_on": ["rail_detector_powered"],
        "activator_rail": ["rail_activator"],
        "activator_rail_on": ["rail_activator_powered"],
        "water_still": ["water_still", "water_still_grey"],
        "water_flow": ["water_flow", "water_flow_grey"],
    }

    colors = {
        "white": "white", "orange": "orange", "magenta": "magenta", "light_blue": "light_blue",
        "yellow": "yellow", "lime": "lime", "pink": "pink", "gray": "gray",
        "light_gray": "silver", "cyan": "cyan", "purple": "purple", "blue": "blue",
        "brown": "brown", "green": "green", "red": "red", "black": "black"
    }
    for j_col, b_col in colors.items():
        aliases[f"{j_col}_wool"] = [f"wool_colored_{b_col}"]
        aliases[f"{j_col}_stained_glass"] = [f"glass_{b_col}"]
        aliases[f"{j_col}_stained_glass_pane_top"] = [f"glass_pane_top_{b_col}"]
        aliases[f"{j_col}_terracotta"] = [f"hardened_clay_stained_{b_col}"]
        aliases[f"{j_col}_glazed_terracotta"] = [f"glazed_terracotta_{b_col}"]
        aliases[f"{j_col}_concrete"] = [f"concrete_{b_col}"]
        aliases[f"{j_col}_concrete_powder"] = [f"concrete_powder_{b_col}"]

    return aliases

BLOCK_ALIASES = build_block_aliases()
ALLOWED_TEX_CATS = {"blocks", "items", "entity", "environment", "painting", "particle", "colormap", "models"}

def make_kernel_np(sigma: float) -> np.ndarray:
    coords = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    g = np.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    k = np.outer(g, g)
    return (k / k.sum()).astype(np.float32)

NP_KERNEL = make_kernel_np(GAUSS_SIGMA)

def log_event(msg: str):
    with open(ERR_LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

def write_json_nobom(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def stable_seed(name: str) -> int:
    return int.from_bytes(hashlib.md5(name.encode("utf-8")).digest()[:4], "little") & 0x7FFFFFFF

def cpu_circular_blur(arr_f: np.ndarray) -> np.ndarray:
    h, w, _ = arr_f.shape
    if h < 4 or w < 4:
        return arr_f
    pad = np.pad(arr_f, ((1, 1), (1, 1), (0, 0)), mode="wrap")
    out = np.zeros_like(arr_f, dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            out += pad[dy:dy + h, dx:dx + w, :] * NP_KERNEL[dy, dx]
    return out

def cpu_resize_half(arr_f: np.ndarray, mode_pil=Image.Resampling.BICUBIC) -> np.ndarray:
    h, w, _ = arr_f.shape
    nh, nw = max(1, h // 2), max(1, w // 2)
    if nh == h and nw == w:
        return arr_f
    u8 = np.clip(np.rint(arr_f * 255.0), 0, 255).astype(np.uint8)
    im = Image.fromarray(u8, mode="RGBA").resize((nw, nh), resample=mode_pil)
    return np.asarray(im, dtype=np.float32) / 255.0

def process_cpu(arr: np.ndarray, kind: str, is_fast_leaf: bool, seed_val: int) -> np.ndarray:
    f = arr.astype(np.float32) / 255.0
    if kind == "color":
        f = cpu_circular_blur(f)
        f = cpu_resize_half(f, Image.Resampling.BICUBIC)
        if f.shape[0] >= 2 and f.shape[1] >= 2:
            rng = np.random.default_rng(seed_val)
            noise = rng.normal(0.0, NOISE_STRENGTH, size=(f.shape[0], f.shape[1], 3)).astype(np.float32)
            f[:, :, :3] = np.clip(f[:, :, :3] + noise, 0.0, 1.0)
        f[:, :, 3] = np.where(f[:, :, 3] > 0.35, 1.0, 0.0) if is_fast_leaf else np.clip(f[:, :, 3], 0.0, 1.0)
        return np.clip(np.rint(f * 255.0), 0, 255).astype(np.uint8)

    elif kind == "mer":
        f = cpu_resize_half(f, Image.Resampling.BILINEAR)
        smooth, f0_raw, alpha_raw = f[:, :, 0], f[:, :, 1] * 255.0, f[:, :, 3] * 255.0
        rough = np.clip((1.0 - smooth) ** 2, 0.0, 1.0)
        metal = np.where(f0_raw >= 230.0, 1.0, 0.0).astype(np.float32)
        emissive = np.where(alpha_raw < 254.5, alpha_raw / 254.0, 0.0).astype(np.float32)
        mer = np.stack([metal, emissive, rough, np.ones_like(rough)], axis=-1)
        return np.clip(np.rint(mer * 255.0), 0, 255).astype(np.uint8)

    else:
        f = cpu_circular_blur(f)
        f = cpu_resize_half(f, Image.Resampling.BILINEAR)
        nx, ny = f[:, :, 0] * 2.0 - 1.0, f[:, :, 1] * 2.0 - 1.0
        nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
        norm = np.sqrt(nx * nx + ny * ny + nz * nz + 1e-6)
        out = np.stack([(nx / norm) * 0.5 + 0.5, (ny / norm) * 0.5 + 0.5, (nz / norm) * 0.5 + 0.5, np.ones_like(nz)], axis=-1)
        return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)

def resolve_bedrock_relpath(src: Path):
    parts = [p.lower() for p in src.parts]
    is_fast_leaf = any("fast" in p and "leav" in p for p in parts) or (
        "leav" in src.stem.lower() and any("leaf" in p or "leav" in p for p in parts)
    )
    if "textures" not in parts:
        return None
    idx = len(parts) - 1 - parts[::-1].index("textures")
    after = list(src.parts[idx + 1:])
    if len(after) < 2:
        return None

    top = after[0].lower()
    if top in ("block", "blocks"):
        sub_cat = "blocks"
    elif top in ("item", "items"):
        sub_cat = "items"
    elif top in ALLOWED_TEX_CATS:
        sub_cat = top
    else:
        return None

    rel_sub = "/".join(after[1:])
    return sub_cat, rel_sub, is_fast_leaf

def worker_convert_one(src_path: Path) -> list[tuple[str, str, str]]:
    """1ファイル読み込み〜純CPU変換〜書き出しまでスレッド内で完結させ、PBR登録情報だけ返す"""
    resolved = resolve_bedrock_relpath(src_path)
    if resolved is None:
        return []

    with Image.open(src_path) as im:
        im.load()
        arr = np.array(im.convert("RGBA"), dtype=np.uint8)

    h, w, _ = arr.shape
    if h < 1 or w < 1:
        raise ValueError(f"Invalid empty dimensions ({w}x{h})")

    sub_cat, rel_sub, is_fast_leaf = resolved
    rel_path = Path(rel_sub)
    stem = rel_path.stem

    kind, base_stem = "color", stem
    if stem.endswith("_n") and len(stem) > 2:
        kind, base_stem = "normal", stem[:-2]
    elif stem.endswith("_s") and len(stem) > 2:
        kind, base_stem = "mer", stem[:-2]

    target_stems = [base_stem]
    if sub_cat == "blocks" and base_stem in BLOCK_ALIASES:
        for alias in BLOCK_ALIASES[base_stem]:
            if alias not in target_stems:
                target_stems.append(alias)

    out_arr = process_cpu(arr, kind, is_fast_leaf, stable_seed(base_stem))
    suffix = "" if kind == "color" else ("_mer" if kind == "mer" else "_normal")
    out_im = Image.fromarray(out_arr, mode="RGBA")

    pbr_records = []
    for t_stem in target_stems:
        dest_base = OUT_DIR / "textures" / sub_cat / rel_path.parent / t_stem
        dest_png = dest_base.with_name(f"{t_stem}{suffix}.png")
        dest_png.parent.mkdir(parents=True, exist_ok=True)
        out_im.save(dest_png, format="PNG", optimize=False, compress_level=4)

        if sub_cat in ("blocks", "items"):
            pbr_records.append((str(dest_base), t_stem, kind))

    return pbr_records

def ensure_pack_icon():
    icon_path = OUT_DIR / "pack_icon.png"
    if icon_path.exists():
        return
    for cand in ["grass_side.png", "stonebrick.png", "cobblestone.png", "planks_oak.png"]:
        p = OUT_DIR / "textures" / "blocks" / cand
        if p.exists():
            shutil.copy2(p, icon_path)
            return

def collect_sources() -> tuple[list[Path], list[Path]]:
    ignore_dirs = {"_build_mcpack", "_build_texture_64x"}
    base_pngs = []
    leaf_pngs = []
    for p in BASE_DIR.rglob("*.png"):
        if any(ig in p.parts for ig in ignore_dirs) or p.name.lower() == "pack_icon.png":
            continue
        if resolve_bedrock_relpath(p) is not None:
            low = str(p).lower()
            if "fast" in low and "leav" in low:
                leaf_pngs.append(p)
            else:
                base_pngs.append(p)
    base_pngs.sort(key=str)
    leaf_pngs.sort(key=str)
    return base_pngs, leaf_pngs

def run_batch(files: list[Path], label: str, pbr_tracker: dict, retry_list: list) -> int:
    if not files:
        return 0
    ok = 0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        fut_map = {pool.submit(worker_convert_one, fp): fp for fp in files}
        for idx, fut in enumerate(as_completed(fut_map), 1):
            fp = fut_map[fut]
            try:
                recs = fut.result()
                for base_str, t_stem, kind in recs:
                    entry = pbr_tracker.setdefault(base_str, {"base": base_str, "name": t_stem, "color": False, "mer": False, "normal": False})
                    entry[kind] = True
                ok += 1
            except Exception as e:
                log_event(f"[RETRY_QUEUED] {fp} -> {repr(e)}")
                retry_list.append(fp)

            if idx % 500 == 0 or idx == len(files):
                print(f"  [{label}: {idx}/{len(files)}] OK={ok} | Retry={len(retry_list)} ({time.perf_counter() - t0:.1f}s)")
    return ok

def main():
    if ERR_LOG.exists():
        ERR_LOG.unlink()
    if UNFIXED_LOG.exists():
        UNFIXED_LOG.unlink()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    base_files, leaf_files = collect_sources()
    total_count = len(base_files) + len(leaf_files)
    if total_count == 0:
        print("[Error] textures/ 配下のPNGが見つかりません。")
        sys.exit(1)

    print(f"[Init] Pure-CPU Parallel Mode | Threads: {WORKERS}")
    print(f"[Scan] Base Textures: {len(base_files)} 枚 | Fast Leaves Override: {len(leaf_files)} 枚 | 計: {total_count} 枚")

    t_start = time.perf_counter()
    pbr_tracker = {}
    retry_list = []

    # 1. ベーステクスチャ並列変換 → 2. Fast Leaves 並列上書き（競合なしで順序保証）
    ok_base = run_batch(base_files, "Base-CPU", pbr_tracker, retry_list)
    ok_leaf = run_batch(leaf_files, "FastLeaves-CPU", pbr_tracker, retry_list)

    # 万が一のI/O競合こぼれを単一スレッドで即時リカバリ（sleepなし）
    repaired = 0
    unfixed = []
    if retry_list:
        print(f"\n--- [Fallback] Single-Thread CPU Retry ({len(retry_list)} files) ---")
        for fp in retry_list:
            try:
                recs = worker_convert_one(fp)
                for base_str, t_stem, kind in recs:
                    entry = pbr_tracker.setdefault(base_str, {"base": base_str, "name": t_stem, "color": False, "mer": False, "normal": False})
                    entry[kind] = True
                repaired += 1
            except Exception as e2:
                unfixed.append(str(fp))
                log_event(f"[UNFIXED] {fp} -> {repr(e2)}\n{traceback.format_exc().splitlines()[-1]}")

    if unfixed:
        UNFIXED_LOG.write_text("\n".join(unfixed) + "\n", encoding="utf-8")

    # PBR texture_set.json 生成 (BOMなし)
    ts_count = 0
    for rec in pbr_tracker.values():
        if rec["color"] and (rec["mer"] or rec["normal"]):
            dest_base = Path(rec["base"])
            ts_layer = {"color": rec["name"]}
            if rec["mer"]:
                ts_layer["metalness_emissive_roughness"] = f"{rec['name']}_mer"
            if rec["normal"]:
                ts_layer["normal"] = f"{rec['name']}_normal"
            write_json_nobom(
                dest_base.with_name(f"{rec['name']}.texture_set.json"),
                {"format_version": "1.16.100", "minecraft:texture_set": ts_layer}
            )
            ts_count += 1

    ensure_pack_icon()

    manifest = {
        "format_version": 2,
        "header": {
            "name": "Mifjpn-x64 Base Textures",
            "description": "64x Pure-CPU Refactored Textures + Fast Leaves (PBR MER)",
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
        for file_path in OUT_DIR.rglob("*"):
            if file_path.is_file():
                zf.write(file_path, file_path.relative_to(OUT_DIR).as_posix())

    total_dt = time.perf_counter() - t_start
    print(f"\n[Done] {total_dt:.1f}s | 成功: {ok_base + ok_leaf} | リトライ救出: {repaired} | 未解決: {len(unfixed)} | texture_set: {ts_count}")
    print(f"[Output] {MCPACK_PATH}")

if __name__ == "__main__":
    main()