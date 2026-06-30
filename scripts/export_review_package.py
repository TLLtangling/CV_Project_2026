#!/usr/bin/env python
"""
导出离线人工审核包（交互式 HTML + 图片 → zip）

生成一个自包含的交互式 HTML 审核页面：
- 每张图片旁有四个判定按钮：CORRECT*2 / CORRECT / INCORRECT / UNCLEAR
- 顶部实时显示审核进度（带颜色圆点区分）
- 全部审核完成后点击 Export CSV 按钮下载填好的审查表
- CSV 上传回服务器即可进行统计分析

用法:
    python scripts/export_review_package.py

    # 自定义参数
    python scripts/export_review_package.py \\
        --input outputs/results/stage3_vlm_verification.csv \\
        --output outputs/review_package \
        --samples 200
"""

import os
import sys
import json
import shutil
import argparse
import zipfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from src.data.imagenet_zh import IMAGENET_ZH


def _get_zh(label: str) -> str:
    """Get Chinese translation for an English ImageNet label, or empty string."""
    return IMAGENET_ZH.get(label, "")


def create_interactive_review_html(df: pd.DataFrame, output_path: str, image_dir: str = "images"):
    """
    Generate an interactive HTML review page.

    Features:
      - 4 decision buttons per sample: CORRECT*2 / CORRECT / INCORRECT / UNCLEAR
      - Chinese translations of labels shown in parentheses
      - Top toolbar with real-time progress (colored dots)
      - Export CSV button enabled after all samples reviewed
    """
    # ---- Build sample data JSON ----
    samples = []
    for _, row in df.iterrows():
        img_filename = os.path.basename(str(row.get("image_path", "")))
        orig_en = str(row.get("original_label_name", "?"))
        vlm_en = str(row.get("vlm_top1_name", "?"))
        samples.append({
            "idx": len(samples),
            "img": f"{image_dir}/{img_filename}" if img_filename else "",
            "filename": img_filename,
            "orig_label": orig_en,
            "orig_label_zh": _get_zh(orig_en),
            "vlm_label": vlm_en,
            "vlm_label_zh": _get_zh(vlm_en),
            "vlm_score": float(row.get("vlm_top1_score", 0)),
            "orig_score": float(row.get("original_score", 0)),
            "gap": float(row.get("confidence_gap", 0)),
            "severity": str(row.get("severity", "LOW")).upper(),
            "orig_label_idx": int(row.get("original_label", -1)),
        })
    samples_json = json.dumps(samples, ensure_ascii=False)

    html = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>标签噪声审核</title>
<style>
  :root {{
    --color-correct2: #f39c12;
    --color-correct: #27ae60;
    --color-incorrect: #e74c3c;
    --color-unclear: #3498db;
    --color-unreviewed: #bdc3c7;
    --bg: #f0f2f5;
    --card-bg: #ffffff;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
    background: var(--bg); color: #2c3e50; padding-bottom: 100px;
  }}

  /* ===== 顶部固定工具栏 ===== */
  .toolbar {{
    position: sticky; top: 0; z-index: 100;
    background: #fff; border-bottom: 1px solid #e0e0e0;
    padding: 12px 24px; display: flex; align-items: center; gap: 24px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06); flex-wrap: wrap;
  }}
  .toolbar h1 {{ font-size: 20px; white-space: nowrap; }}
  .toolbar .stats {{ display: flex; gap: 16px; font-size: 14px; flex-wrap: wrap; }}
  .toolbar .stat {{ display: flex; align-items: center; gap: 4px; }}
  .toolbar .stat .dot {{
    width: 10px; height: 10px; border-radius: 50%; display: inline-block;
  }}
  .dot-correct2  {{ background: var(--color-correct2); }}
  .dot-correct   {{ background: var(--color-correct); }}
  .dot-incorrect {{ background: var(--color-incorrect); }}
  .dot-unclear   {{ background: var(--color-unclear); }}
  .dot-pending   {{ background: var(--color-unreviewed); }}
  .toolbar .btn-export {{
    margin-left: auto; padding: 8px 20px; border: none; border-radius: 6px;
    font-size: 14px; font-weight: 600; cursor: pointer; transition: 0.2s;
  }}
  .btn-export.ready {{ background: #27ae60; color: #fff; }}
  .btn-export.ready:hover {{ background: #219a52; }}
  .btn-export.disabled {{ background: #bdc3c7; color: #fff; cursor: not-allowed; }}
  .btn-jump {{
    padding: 6px 12px; border: 1px solid #ddd; border-radius: 6px;
    background: #fff; cursor: pointer; font-size: 13px; transition: 0.2s;
  }}
  .btn-jump:hover {{ background: #f0f0f0; }}

  /* ===== 内容区 ===== */
  .container {{ max-width: 960px; margin: 0 auto; padding: 16px 20px; }}
  .legend {{
    background: #fff; padding: 12px 16px; border-radius: 8px; margin-bottom: 8px;
    font-size: 13px; color: #666; display: flex; gap: 20px; flex-wrap: wrap;
    box-shadow: 0 1px 2px rgba(0,0,0,0.04);
  }}
  .notice {{
    background: #fdecea; border: 1px solid #e74c3c; border-radius: 8px;
    padding: 10px 16px; margin-bottom: 12px; font-size: 13px; line-height: 1.7;
    box-shadow: 0 1px 2px rgba(0,0,0,0.04);
  }}

  /* ===== 样本卡片 ===== */
  .sample {{
    background: var(--card-bg); margin: 10px 0; padding: 16px;
    border-radius: 10px; display: flex; align-items: flex-start; gap: 18px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05); transition: 0.2s;
    border-left: 4px solid var(--color-unreviewed);
  }}
  .sample:hover {{ box-shadow: 0 3px 10px rgba(0,0,0,0.10); }}
  .sample.decided-correct2  {{ border-left-color: var(--color-correct2); }}
  .sample.decided-correct   {{ border-left-color: var(--color-correct); }}
  .sample.decided-incorrect {{ border-left-color: var(--color-incorrect); }}
  .sample.decided-unclear   {{ border-left-color: var(--color-unclear); }}
  .sample.severity-HIGH    {{ /* default border handled by .decided-* */ }}

  .sample img {{
    width: 200px; height: 200px; object-fit: cover; border-radius: 8px;
    border: 1px solid #eee; flex-shrink: 0; background: #fafafa;
  }}
  .sample .img-placeholder {{
    width: 200px; height: 200px; border-radius: 8px; flex-shrink: 0;
    background: #eee; display: flex; align-items: center; justify-content: center;
    color: #999; font-size: 14px;
  }}

  .sample .info {{ flex: 1; min-width: 0; }}
  .sample .info .row {{
    display: flex; align-items: baseline; gap: 8px; padding: 3px 0;
    font-size: 14px; line-height: 1.6;
  }}
  .sample .info .row .key {{ color: #888; min-width: 80px; font-size: 12px; }}
  .sample .info .row .val {{ font-weight: 500; }}
  .sample .info .orig-label {{ color: #2c3e50; font-size: 16px; font-weight: 700; }}
  .sample .info .vlm-label {{ color: #7f8c8d; font-size: 14px; }}
  .sample .info .gap-high {{ color: #e74c3c; font-weight: 700; }}
  .sample .info .gap-med  {{ color: #f39c12; font-weight: 600; }}
  .sample .info .gap-low  {{ color: #3498db; }}

  /* ===== 判定按钮组 ===== */
  .decision-group {{
    display: flex; flex-direction: column; gap: 5px; flex-shrink: 0;
    min-width: 150px; align-items: stretch;
  }}
  .decision-group .btn {{
    padding: 7px 12px; border: 2px solid #e0e0e0; border-radius: 6px;
    background: #fff; cursor: pointer; font-size: 13px; font-weight: 500;
    transition: all 0.15s; text-align: center; user-select: none;
  }}
  .decision-group .btn:hover {{ border-color: #aaa; }}
  .decision-group .btn.selected {{ color: #fff; font-weight: 700; }}
  .btn-correct2.selected  {{ background: var(--color-correct2); border-color: var(--color-correct2); }}
  .btn-correct.selected   {{ background: var(--color-correct);   border-color: var(--color-correct); }}
  .btn-incorrect.selected {{ background: var(--color-incorrect); border-color: var(--color-incorrect); }}
  .btn-unclear.selected   {{ background: var(--color-unclear);   border-color: var(--color-unclear); }}


  /* ===== Toast 提示 ===== */
  .toast {{
    position: fixed; top: 80px; left: 50%; transform: translateX(-50%);
    background: #2c3e50; color: #fff; padding: 10px 24px; border-radius: 8px;
    font-size: 14px; z-index: 200; opacity: 0; transition: opacity 0.3s;
    pointer-events: none;
  }}
  .toast.show {{ opacity: 1; }}

  /* ===== 键盘快捷键提示 ===== */
  .shortcuts {{ font-size: 12px; color: #aaa; margin-top: 2px; }}

  @media (max-width: 700px) {{
    .sample {{ flex-direction: column; }}
    .decision-group {{ flex-direction: row; min-width: auto; }}
    .toolbar {{ flex-direction: column; align-items: flex-start; gap: 8px; }}
    .toolbar .btn-export {{ margin-left: 0; }}
  }}
</style>
</head>
<body>

<!-- Toast -->
<div class="toast" id="toast"></div>

<!-- 顶部工具栏 -->
<div class="toolbar">
  <h1>标签噪声审核</h1>
  <div class="stats">
    <div class="stat"><span class="dot dot-correct2"></span> CORRECT*2: <strong id="cnt-correct2">0</strong></div>
    <div class="stat"><span class="dot dot-correct"></span> CORRECT: <strong id="cnt-correct">0</strong></div>
    <div class="stat"><span class="dot dot-incorrect"></span> INCORRECT: <strong id="cnt-incorrect">0</strong></div>
    <div class="stat"><span class="dot dot-unclear"></span> UNCLEAR: <strong id="cnt-unclear">0</strong></div>
    <div class="stat"><span class="dot dot-pending"></span> 待审核: <strong id="cnt-pending">{len(samples)}</strong></div>
  </div>
  <button class="btn-export disabled" id="btn-export" disabled onclick="exportCSV()">
    导出 CSV
  </button>
</div>

<div class="container">
  <div class="legend">
    <span><strong>键盘快捷键：</strong> <strong>1</strong>=CORRECT*2 <strong>2</strong>=CORRECT <strong>3</strong>=INCORRECT <strong>4</strong>=UNCLEAR <strong>J</strong>=跳转到第一个未审核</span>
  </div>
  <div class="notice">
    <strong>判定指南：</strong><br>
    <span style="color:#c0392b;"><strong>CORRECT*2</strong> = 模型质疑正确，且 CLIP 建议标签也正确 —— 这是<strong>标签噪声</strong>（最强信号）</span><br>
    <strong>CORRECT</strong> = 模型质疑正确，但 CLIP 建议标签错误 —— 标签确实有问题，但 CLIP 没给出正确修正<br>
    <strong>INCORRECT</strong> = 模型质疑错误 —— 原始标签没问题（假警报）<br>
    <strong>UNCLEAR</strong> = 无法判断
  </div>
  <div id="samples-container"></div>
</div>

<script>
// ===== 样本数据 =====
const SAMPLES = {samples_json};

// ===== 审核状态 =====
// decisions[idx] = {{ decision: "CORRECT*2"|"CORRECT"|"INCORRECT"|"UNCLEAR"|null }}
//   CORRECT*2 = 模型质疑正确且CLIP建议标签正确 (label noise, strongest)
//   CORRECT   = 模型质疑正确但CLIP建议标签错误 (label is wrong)
//   INCORRECT = 模型质疑错误，原标签正确 (false alarm)
//   UNCLEAR   = 无法判断
const decisions = SAMPLES.map(() => ({{ decision: null }}));

// ===== 渲染所有样本 =====
function renderAll() {{
  const container = document.getElementById("samples-container");
  container.innerHTML = SAMPLES.map((s, i) => {{
    const sev = s.severity;
    const gapClass = s.gap > 0.5 ? "gap-high" : (s.gap > 0.3 ? "gap-med" : "gap-low");
    const gapStr = s.gap.toFixed(4);

    return `
    <div class="sample severity-${{sev}}" id="sample-${{i}}" data-idx="${{i}}">
      ${{ s.img
        ? `<img src="${{s.img}}" alt="sample ${{i}}" loading="lazy"
             onerror="this.style.display='none';this.nextElementSibling.style.display='flex';" />
           <div class="img-placeholder" style="display:none">图片未找到</div>`
        : `<div class="img-placeholder">无图片</div>`
      }}
      <div class="info">
        <div class="row"><span class="key">#</span><span class="val">${{i + 1}} / ${{SAMPLES.length}}</span></div>
        <div class="row">
          <span class="key">原始标签</span>
          <span class="val orig-label">${{s.orig_label}}${{s.orig_label_zh ? ' （' + s.orig_label_zh + '）' : ''}}</span>
        </div>
        <div class="row">
          <span class="key">CLIP 判断</span>
          <span class="val vlm-label">${{s.vlm_label}}${{s.vlm_label_zh ? ' （' + s.vlm_label_zh + '）' : ''}}</span>
        </div>
        <div class="row">
          <span class="key">置信度差距</span>
          <span class="val ${{gapClass}}">${{gapStr}}</span>
          <span style="font-size:11px;color:#aaa;">(CLIP ${{s.vlm_score.toFixed(4)}} vs 原始 ${{s.orig_score.toFixed(6)}})</span>
        </div>
      </div>
      <div class="decision-group" id="btns-${{i}}">
        <button class="btn btn-correct2" onclick="decide(${{i}}, 'CORRECT*2')" id="btn-correct2-${{i}}"
                title="模型质疑正确，且 CLIP 建议标签也正确 —— 标签噪声！">
          CORRECT*2
        </button>
        <button class="btn btn-correct" onclick="decide(${{i}}, 'CORRECT')" id="btn-correct-${{i}}"
                title="模型质疑正确，但 CLIP 建议标签错误">
          CORRECT
        </button>
        <button class="btn btn-incorrect" onclick="decide(${{i}}, 'INCORRECT')" id="btn-incorrect-${{i}}"
                title="模型质疑错误 —— 原始标签没问题（假警报）">
          INCORRECT
        </button>
        <button class="btn btn-unclear" onclick="decide(${{i}}, 'UNCLEAR')" id="btn-unclear-${{i}}"
                title="无法判断">
          UNCLEAR
        </button>
      </div>
    </div>`;
  }}).join("");
}}

// ===== 判定逻辑 =====
function decide(idx, decision) {{
  // 点击已选中的按钮 → 不做任何事（不会取消）
  if (decisions[idx].decision === decision) return;

  const sampleEl = document.getElementById("sample-" + idx);

  // 记录新判定
  decisions[idx].decision = decision;

  // 更新按钮样式
  clearButtons(idx);
  document.getElementById("btn-" + decision.replace('*','').toLowerCase() + "-" + idx).classList.add("selected");

  // 更新卡片边框颜色
  const borderMap = {{ "CORRECT*2": "decided-correct2", CORRECT: "decided-correct", INCORRECT: "decided-incorrect", UNCLEAR: "decided-unclear" }};
  sampleEl.className = "sample severity-" + SAMPLES[idx].severity + " " + borderMap[decision];

  updateStats();
}}

function clearButtons(idx) {{
  ["correct2", "correct", "incorrect", "unclear"].forEach(d => {{
    document.getElementById("btn-" + d + "-" + idx).classList.remove("selected");
  }});
}}

// ===== 统计更新 =====
function updateStats() {{
  let correct2 = 0, correct = 0, incorrect = 0, unclear = 0, pending = 0;
  decisions.forEach(d => {{
    if (d.decision === "CORRECT*2") correct2++;
    else if (d.decision === "CORRECT") correct++;
    else if (d.decision === "INCORRECT") incorrect++;
    else if (d.decision === "UNCLEAR") unclear++;
    else pending++;
  }});

  document.getElementById("cnt-correct2").textContent = correct2;
  document.getElementById("cnt-correct").textContent = correct;
  document.getElementById("cnt-incorrect").textContent = incorrect;
  document.getElementById("cnt-unclear").textContent = unclear;
  document.getElementById("cnt-pending").textContent = pending;

  const allDone = pending === 0;
  const btnExport = document.getElementById("btn-export");
  if (allDone) {{
    btnExport.className = "btn-export ready";
    btnExport.disabled = false;
    btnExport.textContent = "导出 CSV ✓";
  }} else {{
    btnExport.className = "btn-export disabled";
    btnExport.disabled = true;
    btnExport.textContent = "导出 CSV（" + pending + " 待审核）";
  }}
}}

// ===== 导出 CSV =====
function exportCSV() {{
  const pending = decisions.filter(d => !d.decision).length;
  if (pending > 0) {{
    showToast("还有 " + pending + " 个样本未审核，请全部审核后再导出。");
    return;
  }}

  // 构建 CSV 内容
  const header = ["image_path", "original_label_name", "vlm_top1_name",
                  "vlm_top1_score", "original_score", "confidence_gap",
                  "severity", "human_decision", "human_notes"];
  const rows = [header.join(",")];

  // 添加一行注释说明判定规则
  rows.push("# CORRECT*2=模型质疑正确且CLIP建议标签也正确, CORRECT=模型质疑正确但CLIP建议标签错误, INCORRECT=模型质疑错误(原标签正确), UNCLEAR=无法判断");

  SAMPLES.forEach((s, i) => {{
    const d = decisions[i];
    const row = [
      '"' + s.img.replace(/"/g, '""') + '"',
      '"' + s.orig_label.replace(/"/g, '""') + '"',
      '"' + s.vlm_label.replace(/"/g, '""') + '"',
      s.vlm_score.toFixed(6),
      s.orig_score.toFixed(10),
      s.gap.toFixed(6),
      s.severity,
      d.decision || "",
      '""'
    ];
    rows.push(row.join(","));
  }});

  const csvContent = rows.join("\\n");
  const blob = new Blob(["\\uFEFF" + csvContent], {{ type: "text/csv;charset=utf-8;" }});
  const url = URL.createObjectURL(blob);

  const a = document.createElement("a");
  a.href = url;
  const now = new Date();
  const ts = now.getFullYear() +
    String(now.getMonth() + 1).padStart(2, "0") +
    String(now.getDate()).padStart(2, "0") + "_" +
    String(now.getHours()).padStart(2, "0") +
    String(now.getMinutes()).padStart(2, "0");
  a.download = "review_sheet_" + ts + ".csv";
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);

  showToast("CSV 已导出！可上传回服务器进行分析。");
}}

// ===== Toast =====
let toastTimer;
function showToast(msg) {{
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 2500);
}}

// ===== 键盘快捷键 =====
document.addEventListener("keydown", (e) => {{
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;

  // 找到当前视口中第一个样本
  let currentIdx = 0;
  const samples = document.querySelectorAll(".sample");
  const viewTop = window.scrollY + 120;
  for (const el of samples) {{
    if (el.offsetTop >= viewTop) {{
      currentIdx = parseInt(el.dataset.idx);
      break;
    }}
  }}

  switch (e.key) {{
    case "1": decide(currentIdx, "CORRECT*2"); e.preventDefault(); break;
    case "2": decide(currentIdx, "CORRECT"); e.preventDefault(); break;
    case "3": decide(currentIdx, "INCORRECT"); e.preventDefault(); break;
    case "4": decide(currentIdx, "UNCLEAR"); e.preventDefault(); break;
    case "j": case "J":
      // 跳转到第一个未审核的样本
      for (let i = 0; i < SAMPLES.length; i++) {{
        if (!decisions[i].decision) {{
          const el = document.getElementById("sample-" + i);
          if (el) el.scrollIntoView({{ behavior: "smooth", block: "center" }});
          break;
        }}
      }}
      e.preventDefault();
      break;
  }}
}});

// ===== 初始化 =====
renderAll();
updateStats();
</script>
</body>
</html>'''

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"  ✅ 交互式 HTML 审核页面已生成: {output_path}")


def export_review_package(
    input_csv: str,
    output_dir: str,
    num_samples: int = 200,
):
    """导出离线审核包：将抽样图片 + 交互式 HTML 打包为 zip。"""
    print(f"📂 读取 VLM 验证结果: {input_csv}")
    df = pd.read_csv(input_csv)
    print(f"   共 {len(df)} 条记录，抽取前 {num_samples} 条")

    if "image_path" not in df.columns:
        print("❌ 输入 CSV 缺少 'image_path' 列")
        return

    df_sample = df.head(num_samples).copy()

    # 创建目录结构
    img_dir = os.path.join(output_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    print(f"📁 输出目录: {output_dir}/")
    print(f"   ├── images/   (图片)")
    print(f"   └── review.html")

    # 拷贝图片
    print(f"\n🖼️  拷贝图片到 images/ ...")
    copied, missing = 0, 0
    for _, row in df_sample.iterrows():
        src = row["image_path"]
        if not src or not os.path.isfile(src):
            missing += 1
            continue
        dst = os.path.join(img_dir, os.path.basename(src))
        shutil.copy2(src, dst)
        copied += 1
        if copied % 50 == 0:
            print(f"   已拷贝 {copied}/{len(df_sample)} ...")

    print(f"   ✅ 拷贝完成: {copied} 张成功" + (f", {missing} 张缺失" if missing else ""))

    # 生成交互式 HTML
    print(f"\n🌐 生成交互式 HTML 审核页面 ...")
    html_path = os.path.join(output_dir, "review.html")
    create_interactive_review_html(df_sample, html_path, image_dir="images")

    # 打包为 zip
    print(f"\n📦 打包为 zip ...")
    zip_path = output_dir.rstrip("/") + ".zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(output_dir):
            for fname in files:
                full_path = os.path.join(root, fname)
                arcname = os.path.relpath(full_path, os.path.dirname(output_dir))
                zf.write(full_path, arcname)
    zip_size = os.path.getsize(zip_path) / (1024 * 1024)
    print(f"   ✅ 已打包: {zip_path} ({zip_size:.1f} MB)")

    print(f"\n{'=' * 60}")
    print(f"  🎉 审核包导出完成！")
    print(f"{'=' * 60}")
    print(f"")
    print(f"  📥 下载到本地:")
    print(f"    {zip_path}")
    print(f"")
    print(f"  📝 本地审核:")
    print(f"    1. 解压 zip，打开 review.html")
    print(f"    2. 逐张查看图片，点击按钮判定（支持键盘快捷键 1/2/3）")
    print(f"    3. 全部审核完成后，点击「导出 CSV」下载填好的审查表")
    print(f"    4. 将 CSV 上传回服务器")
    print(f"")
    print(f"  📊 服务器分析:")
    print(f"    python -c \"")
    print(f"from src.verification.manual_review import load_review_results, compute_review_statistics")
    print(f"df = load_review_results('上传的review_sheet.csv')")
    print(f"print(compute_review_statistics(df))")
    print(f'    \"')
    print(f"")


def main():
    parser = argparse.ArgumentParser(
        description="导出离线人工审核包（交互式 HTML + 图片 → zip）"
    )
    parser.add_argument("--input", type=str, default="outputs/results/stage3_vlm_verification.csv",
                        help="VLM 验证结果 CSV（Stage 3 输出）")
    parser.add_argument("--output", type=str, default="outputs/review_package",
                        help="输出目录（会同时生成 .zip 文件）")
    parser.add_argument("--samples", type=int, default=200,
                        help="抽样数量（默认 200）")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"❌ 输入文件不存在: {args.input}")
        print("   请先运行 Stage 3 VLM 验证，或指定 --input 参数")
        sys.exit(1)

    export_review_package(args.input, args.output, args.samples)


if __name__ == "__main__":
    main()
