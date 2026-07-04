"""
AI 图像生成系统
基于 Stable Diffusion Turbo — 单步出图，CPU 可运行
"""

import os
import sys

# ============================================================
# 配置（必须在 import diffusers 之前设置）
# ============================================================
# HuggingFace 国内镜像（直连已被墙，必须使用）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

MODEL_ID = "stabilityai/sd-turbo"  # ~2.5GB，CPU 可运行

# 确保 Windows 终端能正确输出中文
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ============================================================
# 第三方库导入
# ============================================================
import gradio as gr
import torch
from diffusers import AutoPipelineForText2Image

# ============================================================
# 中文翻译模块
# ============================================================
try:
    from deep_translator import GoogleTranslator

    def translate_to_english(text: str) -> str:
        """将中文翻译为英文，翻译失败则返回原文"""
        try:
            result = GoogleTranslator(source="auto", target="en").translate(text)
            return result
        except Exception:
            return text
except ImportError:
    def translate_to_english(text: str) -> str:
        return text

# ============================================================
# 模型加载（启动时执行一次）
# ============================================================
print(f"[INFO] 正在加载模型: {MODEL_ID}")
print("   首次运行需下载约 2.5GB 模型文件，视网速可能需要 10-60 分钟")
print("   下载进度见下方进度条，请耐心等待...")
print("   后续再次启动时模型已在本地，秒级加载\n")

pipe = AutoPipelineForText2Image.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32,  # CPU 必须用 float32
)

# 内存优化：切片注意力机制，降低内存占用
try:
    pipe.enable_attention_slicing()
    print("[OK] 已启用注意力切片 (attention slicing)")
except Exception:
    pass

print("[OK] 模型加载完成！可以开始生成图片\n")

# ============================================================
# 推理函数
# ============================================================
def generate_image(prompt: str, steps: int, seed: int):
    """
    根据提示词生成图片

    Args:
        prompt: 用户输入的提示词（支持中文）
        steps:  去噪推理步数 (1~4)
        seed:   随机种子，-1 表示随机
    """
    # 1. 中文 → 英文翻译
    en_prompt = translate_to_english(prompt)

    # 2. 设置随机种子
    if seed == -1:
        generator = None  # 随机
    else:
        generator = torch.Generator().manual_seed(int(seed))

    # 3. 推理生成
    result = pipe(
        prompt=en_prompt,
        num_inference_steps=int(steps),
        guidance_scale=0.0,  # SDXL-Turbo 训练时未使用 CFG，设为 0
        generator=generator,
    )

    image = result.images[0]

    # 4. 返回结果
    info = f"英文提示词: {en_prompt}"
    return image, info

# ============================================================
# Gradio 界面
# ============================================================
with gr.Blocks(title="AI 图像生成系统") as demo:
    # --- 标题 ---
    gr.Markdown(
        """
        # 🎨 AI 图像生成系统
        **Stable Diffusion Turbo** — 单步去噪，CPU 也能跑
        """
    )

    # --- 主体布局 ---
    with gr.Row(equal_height=True):
        # 左侧：控制面板
        with gr.Column(scale=1, min_width=320):
            gr.Markdown("### ⚙️ 参数设置")

            prompt = gr.Textbox(
                label="📝 提示词",
                placeholder="支持中文输入，例如：一只在阳光下睡觉的橘猫",
                lines=3,
            )

            with gr.Row():
                steps = gr.Slider(
                    minimum=1,
                    maximum=4,
                    value=1,
                    step=1,
                    label="🪜 推理步数",
                    info="步数越多质量越高，但耗时越长",
                )
                seed = gr.Number(
                    value=-1,
                    label="🎲 随机种子",
                    info="-1 表示每次随机生成",
                    precision=0,
                )

            btn = gr.Button("🎨 生成图片", variant="primary", size="lg")

            en_prompt_label = gr.Textbox(
                label="🌐 翻译为英文",
                interactive=False,
            )

        # 右侧：图片展示
        with gr.Column(scale=1, min_width=400):
            output = gr.Image(
                label="🖼️ 生成结果",
                type="pil",
                height=512,
                width=512,
            )

    # --- 事件绑定 ---
    btn.click(
        fn=generate_image,
        inputs=[prompt, steps, seed],
        outputs=[output, en_prompt_label],
    )

    # --- 使用说明 ---
    gr.Markdown(
        """
        ---
        ### 📋 参数说明

        | 参数 | 作用 | 取值范围 |
        |------|------|----------|
        | **提示词** | 描述你想要的画面内容 | 详细描述效果更好 |
        | **推理步数** | 去噪迭代次数 | 1~4（Turbo 模型） |
        | **随机种子** | 控制生成随机性 | 相同种子+相同提示=相同结果 |

        ---
        ### 💡 使用技巧

        1. **固定种子 + 固定步数**，只改变提示词，可以对比不同描述的效果
        2. **固定种子 + 固定提示词**，逐步增加步数，观察画质变化
        3. 在提示词中加入风格关键词，探索不同风格：
           - 🎨 *"油画风格"* / *"水墨画风格"* / *"赛博朋克风格"*
           - 📷 *"照片级真实"* / *"卡通风格"* / *"像素艺术"*
        """
    )

# ============================================================
# 启动
# ============================================================
if __name__ == "__main__":
    print("🚀 启动 Gradio 界面...")
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,  # 如需局域网共享或公网链接，改为 True
    )
