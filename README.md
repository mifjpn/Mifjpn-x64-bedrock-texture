# Mifjpn-x64-bedrock-texture

![Platform](https://img.shields.io/badge/Minecraft-Bedrock_1.21%2B-2ea44f?style=flat-square)
![Engine](https://img.shields.io/badge/RenderDragon-PBR_%2F_MER-007ec6?style=flat-square)
![Resolution](https://img.shields.io/badge/Resolution-64x-orange?style=flat-square)
![Pipeline](https://img.shields.io/badge/Pipeline-Pure--CPU_NumPy-blueviolet?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

**64x refactored PBR resource pack & pure-CPU parallel build pipeline for Minecraft Bedrock Edition (RenderDragon).**  
Built for high-efficiency cross-play environments spanning Windows Desktop, Mobile (ARM), and Geyser networks.

高解像度Java版PBR資産（128x LabPBR系）を統合版（RenderDragon）向けに64xへリファクタリング・再構成する、純CPU並列ビルドパイプラインおよびモジュラー型 `.mcpack` リポジトリです。

---

## Packages / パッケージ構成

本リポジトリは他のモジュール（AmbientSounds / PhysicsMod / 3D Models / UI等）と競合しないよう、**ベーステクスチャ層のみ**を独立分離しています。

| Package | Layer | Target / Role |
| :--- | :--- | :--- |
| **`Mifjpn-x64-Texture.mcpack`** | Base Pack | 64x Refactored Albedo + Bedrock PBR (`_mer` / `_normal` / `texture_set.json` 1,100+ sets) |
| **`Mifjpn-x64-FastLeaves.mcpack`** | Optional Addon | Binary-cutout & shaded-opaque leaf overlay for reducing alpha-sorting load on mobile/forests |

### Recommended Load Order / 推奨ロード順

モバイル端末や密林バイオームなどで透過描画負荷を抑えたい場合のみ、`FastLeaves` をベースパックより上位に配置します。

```text
[Top / 優先度:高]
  ├── (Other Modular Packs: UI / Punches / 3D / PhysicsMod / AmbientSounds)
  ├── Mifjpn-x64-FastLeaves.mcpack   <-- Optional (ON/OFF切替用)
  └── Mifjpn-x64-Texture.mcpack      <-- Base 64x PBR Pack
[Bottom / 優先度:低]
```

---

## Signal & PBR Refactoring Specs / 技術仕様

小サイズタイルにおけるPCIe/VRAM転送レイテンシを排し、マルチスレッドCPUキャッシュ＋NumPy SIMDベクトル演算のみで約3,000枚の変換とPBR再構成を数秒台（24スレッド環境で約5〜6秒）で完結させています。

### 1. Circular Gaussian Pre-Filtering (`mode="wrap"`, `σ = 0.65`)
ダウンスケール前に上下左右を周期境界（Wrap）で折り返した 3×3 ガウシアン畳み込みを実施。一般的なゼロパディングやエッジ複製で生じる「タイル外周1pxの色ズレ・碁盤目状の継ぎ目」を抑えます。

### 2. Aspect-Preserving 1/2 Downscale
固定 `64×64` 変換ではなく、入力解像度に対する `1/2` スケーリングを採用。水・溶岩・炎・ポータル等の縦長アニメーションストリップ（例：`128×4096` → `64×2048`）のフレーム構造をそのまま維持します。

### 3. Deterministic Phase-Noise Contamination
縮小に伴うディテールの平坦化（プラスチック感）を緩和するため、アセット名をMD5ハッシュ化した固定シードで微小ガウシアンノイズ（`strength = 0.018`）をRGBチャンネルのみへ重畳。アルファ境界は保護します。

### 4. LabPBR to Bedrock RenderDragon Remapping
Java版シェーダー規格（LabPBR `_s` / `_n`）から統合版RenderDragon規格（`_mer` / `_normal`）へチャンネルと法線ベクトルを再構成し、BOMなしUTF-8で `*.texture_set.json`（`format_version: "1.16.100"`）を自動出力します。

* **MER Conversion (`_s.png` → `_mer.png`)**
  * `R (Metalness)` : LabPBR `G >= 230` の金属領域を抽出
  * `G (Emissive)` : LabPBR `A < 255` の発光強度を正規化マッピング（`255` は非発光 `0` 処理）
  * `B (Roughness)` : `(1.0 - Smoothness)^2` による知覚ラフネス変換
* **Normal Z-Reconstruction (`_n.png` → `_normal.png`)**
  * LabPBRの2チャンネル法線 `(X, Y)` から `Z = sqrt(max(0, 1 - X^2 - Y^2))` を復元し、単位ベクトルへ再正規化

### 5. Java-to-Bedrock Aliasing & Shaded-Opaque Leaves
* 16色ブロック群（`light_gray` → `silver` 変換を含む羊毛・色ガラス・テラコッタ・コンクリート等）、草側面、石レンガ、原木、ドア、レール等の命名差分を統合版ツリーへ自動展開。
* サブフォルダ階層に格納された樹種別テクスチャを `textures/blocks/` 直下へ正規化し、「美しい葉：OFF」設定時でも隙間が黒潰れしないよう、葉の暗色平均値で背景を埋めた `_opaque` テクスチャを自動生成します。

---

## Build from Source / ビルド方法

著作権保護およびリポジトリ軽量化のため、変換元の生アセット（`assets/` 等）や中間生成ディレクトリ（`_build_*/`）は `.gitignore` で除外しています。手元で再ビルドする場合は、対象アセットを展開したうえで以下を実行してください。

### Requirements
* Windows PowerShell 5.1+ / Python 3.10+
* Dependencies: `pillow`, `numpy` (PyTorch / CUDA 不要)

```powershell
pip install --upgrade pillow numpy

# 1. 64x Base PBR Pack ビルド
python .\build_texture_cpu.py

# 2. 葉テクスチャ階層補正 & FastLeaves Addon ビルド
python .\fix_and_build_fast_leaves.py
```

All JSON manifests and texture sets are strictly written in **UTF-8 without BOM** to prevent Bedrock parser rejections.

---

## License

Pipeline scripts and build tooling in this repository are licensed under the **MIT License**.  
Author: **mifjpn**
