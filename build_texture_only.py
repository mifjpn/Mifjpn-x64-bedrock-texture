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
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

HAS_TORCH = False
try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

BASE_DIR = Path.cwd()
OUT_DIR = BASE_DIR / "_build_texture_64x"
STATE_FILE = OUT_DIR / "_texture_state.json"
MCPACK_PATH = BASE_DIR / "Mifjpn-x64-Texture.mcpack"
ERR_LOG = BASE_DIR / "texture_error_report.log"
UNFIXED_LOG = BASE_DIR / "texture_unfixed_files.txt"

NOISE_STRENGTH = 0.018
GAUSS_SIGMA = 0.65
PASS1_TIMEOUT = 4.0
LAG_WARN_SEC = 1.2
WORKERS = min(16, max(4, (os.cpu_count() or 8) - 2))

USE_CUDA = HAS_TORCH and torch.cuda.is_available()
GPU_DEV = torch.device("cuda") if USE_CUDA else (torch.device("cpu") if HAS_TORCH else None)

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

        # 葉（Fast Leaves の透過・不透明両対応）
        "oak_leaves": ["leaves_oak", "leaves_oak_opaque", "leaves_oak_carried"],
        "spruce_leaves": ["leaves_spruce", "leaves_spruce_opaque", "leaves_spruce_carried"],
        "birch_leaves": ["leaves_birch", "leaves_birch_opaque", "leaves_birch_carried"],
        "jungle_leaves": ["leaves_jungle", "leaves_jungle_opaque", "leaves_jungle_carried"],
        "acacia_leaves": ["leaves_acacia", "leaves_acacia_opaque", "leaves_acacia_carried"],
        "dark_oak_leaves": ["leaves_big_oak", "leaves_big_oak_opaque", "leaves_big_oak_carried"],
        "mangrove_leaves": ["mangrove_leaves", "mangrove_leaves_carried"],
        "cherry_leaves": ["cherry_leaves"],
        "azalea_leaves": ["azalea_leaves", "azalea_leaves_opaque"],
        "flowering_azalea_leaves": ["azalea_leaves_flowered", "azalea_leaves_flowered_opaque"],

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

    # 16色ブロック一括マッピング (Java light_gray -> Bedrock silver 対応)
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

def log_event(msg: str):
    with open(ERR_LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

def write_json_nobom(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def stable_seed(name: str) -> int:
    return int.from_bytes(hashlib.md5(name.encode("utf-8")).digest()[:4], "little") & 0x7FFFFFFF

def make_kernel_np(sigma: float) -> np.ndarray:
    coords = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    g = np.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    k = np.outer(g, g)
    return (k / k.sum()).astype(np.float32)

NP_KERNEL = make_kernel_np(GAUSS_SIGMA)
TORCH_KERNEL_GPU = None
if HAS_TORCH and GPU_DEV is not None:
    TORCH_KERNEL_GPU = torch.from_numpy(NP_KERNEL).to(GPU_DEV).view(1, 1, 3, 3).repeat(4, 1, 1, 1)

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

def process_cpu_fallback(arr: np.ndarray, kind: str, is_fast_leaf: bool, seed_val: int) -> np.ndarray:
    f = arr.astype(np.float32) / 255.0
    if kind == "color":
        f = cpu_circular_blur(f)
        f = cpu_resize_half(f, Image.Resampling.BICUBIC)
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

def process_gpu_fast(arr: np.ndarray, kind: str, is_fast_leaf: bool, seed_val: int) -> np.ndarray:
    if not USE_CUDA:
        return process_cpu_fallback(arr, kind, is_fast_leaf, seed_val)
    h, w, _ = arr.shape
    t = torch.from_numpy(arr).to(GPU_DEV, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    nh, nw = max(1, h // 2), max(1, w // 2)

    if kind == "color":
        if h >= 4 and w >= 4:
            t = F.conv2d(F.pad(t, (1, 1, 1, 1), mode="circular"), TORCH_KERNEL_GPU, groups=4)
        if nh != h or nw != w:
            t = F.interpolate(t, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True)
        gen = torch.Generator(device=GPU_DEV)
        gen.manual_seed(seed_val)
        noise = torch.randn((1, 3, nh, nw), generator=gen, device=GPU_DEV) * NOISE_STRENGTH
        t[:, :3] = torch.clamp(t[:, :3] + noise, 0.0, 1.0)
        if is_fast_leaf:
            a = t[:, 3:4]
            t[:, 3:4] = torch.where(a > 0.35, torch.ones_like(a), torch.zeros_like(a))
        else:
            t[:, 3:4] = torch.clamp(t[:, 3:4], 0.0, 1.0)
        return (t.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
    elif kind == "mer":
        if nh != h or nw != w:
            t = F.interpolate(t, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
        smooth, f0_raw, alpha_raw = t[:, 0], t[:, 1] * 255.0, t[:, 3] * 255.0
        rough = torch.clamp((1.0 - smooth) ** 2, 0.0, 1.0)
        metal = torch.where(f0_raw >= 230.0, torch.ones_like(f0_raw), torch.zeros_like(f0_raw))
        emissive = torch.where(alpha_raw < 254.5, alpha_raw / 254.0, torch.zeros_like(alpha_raw))
        mer = torch.stack([metal, emissive, rough, torch.ones_like(rough)], dim=1)
        return (mer.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
    else:
        if h >= 4 and w >= 4:
            t = F.conv2d(F.pad(t, (1, 1, 1, 1), mode="circular"), TORCH_KERNEL_GPU, groups=4)
        if nh != h or nw != w:
            t = F.interpolate(t, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
        nx, ny = t[:, 0] * 2.0 - 1.0, t[:, 1] * 2.0 - 1.0
        nz = np.sqrt(torch.clamp(1.0 - nx * nx - ny * ny, 0.0, 1.0))
        norm = np.sqrt(nx * nx + ny * ny + nz * nz + 1e-6)
        out_t = torch.stack([(nx / norm) * 0.5 + 0.5, (ny / norm) * 0.5 + 0.5, (nz / norm) * 0.5 + 0.5, torch.ones_like(nz)], dim=1)
        return (out_t.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()

def load_rgba_cpu(path: Path):
    t0 = time.perf_counter()
    with Image.open(path) as im:
        im.load()
        arr = np.array(im.convert("RGBA"), dtype=np.uint8)
    return path, arr, (time.perf_counter() - t0)

def resolve_bedrock_relpath(src: Path):
    """textures/ 配下の有効カテゴリのみ抽出し、関係ないUIや外部画像はスキップする"""
    parts = [p.lower() for p in src.parts]
    is_fast_leaf = any("fast" in p and "leav" in p for p in parts) or (
        "leaves" in src.stem.lower() and any("leaf" in p or "leav" in p for p in parts)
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

def save_converted_outputs(src_path: Path, arr: np.ndarray, use_gpu: bool, pbr_tracker: dict) -> bool:
    resolved = resolve_bedrock_relpath(src_path)
    if resolved is None:
        return False

    h, w, _ = arr.shape
    if h < 2 or w < 2:
        raise ValueError(f"Image too small ({w}x{h})")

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

    seed_val = stable_seed(base_stem)
    out_arr = process_gpu_fast(arr, kind, is_fast_leaf, seed_val) if use_gpu else process_cpu_fallback(arr, kind, is_fast_leaf, seed_val)
    suffix = "" if kind == "color" else ("_mer" if kind == "mer" else "_normal")
    out_im = Image.fromarray(out_arr, mode="RGBA")

    for t_stem in target_stems:
        dest_base = OUT_DIR / "textures" / sub_cat / rel_path.parent / t_stem
        dest_png = dest_base.with_name(f"{t_stem}{suffix}.png")
        dest_png.parent.mkdir(parents=True, exist_ok=True)
        out_im.save(dest_png, format="PNG", optimize=False, compress_level=4)

        if sub_cat in ("blocks", "items"):
            key_str = str(dest_base)
            rec = pbr_tracker.setdefault(key_str, {"base": key_str, "name": t_stem, "color": False, "mer": False, "normal": False})
            rec[kind] = True
    return True

def ensure_pack_icon():
    icon_path = OUT_DIR / "pack_icon.png"
    if icon_path.exists():
        return
    for cand in ["grass_side.png", "stonebrick.png", "cobblestone.png", "planks_oak.png"]:
        p = OUT_DIR / "textures" / "blocks" / cand
        if p.exists():
            shutil.copy2(p, icon_path)
            return

def collect_sources() -> list[Path]:
    ignore_dirs = {"_build_mcpack", "_build_texture_64x"}
    pngs = []
    for p in BASE_DIR.rglob("*.png"):
        if any(ig in p.parts for ig in ignore_dirs):
            continue
        if p.name.lower() == "pack_icon.png":
            continue
        if resolve_bedrock_relpath(p) is not None:
            pngs.append(p)
    # 通常テクスチャ → Fast Leaves の順に処理して葉を上書き優先
    pngs.sort(key=lambda x: (1 if ("fast" in str(x).lower() and "leav" in str(x).lower()) else 0, str(x)))
    return pngs

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if UNFIXED_LOG.exists():
        UNFIXED_LOG.unlink()

    gpu_label = torch.cuda.get_device_name(0) if USE_CUDA else "CPU-Only Mode"
    print(f"[Init] Accel: {gpu_label} | CPU Workers: {WORKERS}")

    done_map, pbr_tracker = {}, {}
    if STATE_FILE.exists():
        try:
            saved = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            done_map = saved.get("done_map", {})
            pbr_tracker = saved.get("pbr_tracker", {})
        except Exception:
            done_map, pbr_tracker = {}, {}

    all_files = collect_sources()
    if not all_files:
        print("[Error] textures/ 配下の変換対象PNGが見つかりません。展開先を確認してください。")
        sys.exit(1)

    pending_files = [fp for fp in all_files if done_map.get(str(fp.resolve())) != fp.stat().st_mtime_ns]
    print(f"[Scan] 対象テクスチャPNG: {len(all_files)} 枚 | 未処理: {len(pending_files)} 枚 (完了済: {len(all_files) - len(pending_files)} 枚)")

    retry_queue = []
    p1_ok = 0
    t_start = time.perf_counter()

    # Pass 1: RTX 5070 + 並列CPUデコード
    if pending_files:
        print("\n--- [Pass 1] RTX 5070 + Multi-CPU Texture Pipeline ---")
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = [(fp, pool.submit(load_rgba_cpu, fp)) for fp in pending_files]
            for idx, (fp, fut) in enumerate(futures, 1):
                try:
                    src_path, arr, io_dt = fut.result(timeout=PASS1_TIMEOUT)
                    if io_dt > LAG_WARN_SEC:
                        log_event(f"[PASS1_CPU_LAG] {io_dt:.2f}s slow decode: {fp}")
                    save_converted_outputs(src_path, arr, use_gpu=True, pbr_tracker=pbr_tracker)
                    done_map[str(fp.resolve())] = fp.stat().st_mtime_ns
                    p1_ok += 1
                except FuturesTimeout:
                    log_event(f"[PASS1_TIMEOUT] Queued for Pass 2 CPU repair: {fp}")
                    retry_queue.append((fp, "CPU_TIMEOUT"))
                except Exception as e:
                    log_event(f"[PASS1_ERR] Queued for Pass 2 CPU repair: {fp} -> {repr(e)}")
                    retry_queue.append((fp, repr(e)))

                if idx % 250 == 0 or idx == len(pending_files):
                    el = time.perf_counter() - t_start
                    print(f"  [Pass 1: {idx}/{len(pending_files)}] OK={p1_ok} | RepairQueue={len(retry_queue)} ({el:.1f}s)")

    # Pass 2: 遅延・失敗分の単一スレッド純CPUリカバリ
    repaired_ok = 0
    unfixed = []
    if retry_queue:
        if USE_CUDA:
            torch.cuda.empty_cache()
        print(f"\n--- [Pass 2] Single-Thread Pure-CPU Repair ({len(retry_queue)} files) ---")
        for r_idx, (fp, reason) in enumerate(retry_queue, 1):
            try:
                time.sleep(0.02)
                src_path, arr, io_dt = load_rgba_cpu(fp)
                save_converted_outputs(src_path, arr, use_gpu=False, pbr_tracker=pbr_tracker)
                done_map[str(fp.resolve())] = fp.stat().st_mtime_ns
                repaired_ok += 1
                log_event(f"[PASS2_REPAIRED] Fixed on CPU ({io_dt:.2f}s, prev={reason}): {fp}")
                print(f"  [Repaired {r_idx}/{len(retry_queue)}] {fp.name}")
            except Exception as e2:
                unfixed.append(str(fp))
                log_event(f"[PASS2_UNFIXED] {fp} -> {repr(e2)}\n{traceback.format_exc().splitlines()[-1]}")

    write_json_nobom(STATE_FILE, {"done_map": done_map, "pbr_tracker": pbr_tracker})
    if unfixed:
        UNFIXED_LOG.write_text("\n".join(unfixed) + "\n", encoding="utf-8")

    # PBR texture_set.json 出力 (BOMなし)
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

    manifest_path = OUT_DIR / "manifest.json"
    if not manifest_path.exists():
        manifest = {
            "format_version": 2,
            "header": {
                "name": "Mifjpn-x64 Base Textures",
                "description": "64x Refactored Textures + Fast Leaves (PBR MER)",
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
        write_json_nobom(manifest_path, manifest)

    if MCPACK_PATH.exists():
        MCPACK_PATH.unlink()
    with zipfile.ZipFile(MCPACK_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in OUT_DIR.rglob("*"):
            if file_path.is_file() and file_path.name != "_texture_state.json":
                zf.write(file_path, file_path.relative_to(OUT_DIR).as_posix())

    total_dt = time.perf_counter() - t_start
    print(f"\n[Done] {total_dt:.1f}s | Pass1: {p1_ok} | Pass2救出: {repaired_ok} | 未解決: {len(unfixed)} | texture_set: {ts_count}")
    print(f"[Output] {MCPACK_PATH}")

if __name__ == "__main__":
    main()