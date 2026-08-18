import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr

from config import (
    BEST_MODEL_PATH,
    CLASS_NAMES, CLASS_NAMES_FA,
    CLASS_COLORS, CLASS_EMOJIS,
    NUM_CLASSES,
)
from data_loader import get_tta_transforms, get_transforms
from model import KinshipModel
from robust_augmentation import detect_image_quality
from utils import get_device


def load_model():
    device = get_device()
    if not os.path.isfile(BEST_MODEL_PATH):
        return None, device, f"WARNING: مدل پیدا نشد: {BEST_MODEL_PATH}"
    try:
        model = KinshipModel(pretrained=False, num_classes=NUM_CLASSES)
        state = torch.load(BEST_MODEL_PATH, map_location=device)
        model.load_state_dict(state["model_state_dict"], strict=False)
        model = model.to(device)
        model.eval()
        epoch   = state.get("epoch", "?")
        val_acc = state.get("best_val_acc", 0)
        info    = (
            f"[OK] مدل لود شد | "
            f"Epoch: {epoch} | "
            f"Val Accuracy: {val_acc:.3f}"
        )
        return model, device, info
    except Exception as e:
        return None, device, f"[ERROR] خطا: {str(e)}"


print("لود مدل ...")
MODEL, DEVICE, MODEL_INFO = load_model()
print(MODEL_INFO)

TTA_TRANSFORMS  = get_tta_transforms()
BASIC_TRANSFORM = get_transforms(train=False)


def predict_kinship(img1: np.ndarray, img2: np.ndarray, use_tta: bool = True):
    if MODEL is None:
        return "[ERROR] مدل لود نشده!", None, "", MODEL_INFO

    if img1 is None or img2 is None:
        return "[WARNING] هر دو عکس رو آپلود کن!", None, "", ""

    try:
        pil1 = Image.fromarray(img1.astype(np.uint8)).convert("RGB")
        pil2 = Image.fromarray(img2.astype(np.uint8)).convert("RGB")

        quality1 = detect_image_quality(pil1)
        quality2 = detect_image_quality(pil2)

        with torch.no_grad():
            if use_tta: #tta
                all_probs = []
                for tfm in TTA_TRANSFORMS:
                    try:
                        t1     = tfm(pil1).unsqueeze(0).to(DEVICE)
                        t2     = tfm(pil2).unsqueeze(0).to(DEVICE)
                        logits = MODEL(t1, t2)
                        probs  = F.softmax(logits, dim=1).squeeze(0)
                        all_probs.append(probs.cpu())
                    except Exception:
                        continue
                avg_probs = torch.stack(all_probs).mean(dim=0) #avg
            else:
                t1        = BASIC_TRANSFORM(pil1).unsqueeze(0).to(DEVICE)
                t2        = BASIC_TRANSFORM(pil2).unsqueeze(0).to(DEVICE)
                logits    = MODEL(t1, t2)
                avg_probs = F.softmax(logits, dim=1).squeeze(0).cpu()

        probs_list      = avg_probs.tolist()
        predicted_class = int(np.argmax(probs_list))
        confidence      = probs_list[predicted_class]
        emoji           = CLASS_EMOJIS[predicted_class]
        label_fa        = CLASS_NAMES_FA[predicted_class]
        label_en        = CLASS_NAMES[predicted_class]
        conf_bar        = (
            "[" + "=" * int(confidence * 10) +
            " " * (10 - int(confidence * 10)) + "]"
        )

        if predicted_class == 0:
            result_md = (
                f"## {emoji} بدون رابطه خویشاوندی\n\n"
                f"این دو نفر **رابطه درجه اول ندارن**\n\n"
                f"**اطمینان:** {confidence*100:.1f}% {conf_bar}\n\n"
            )
        else:
            result_md = (
                f"## {emoji} {label_fa}\n\n"
                f"**رابطه:** {label_en}\n\n"
                f"**اطمینان:** {confidence*100:.1f}% {conf_bar}\n\n"
            )

        quality_text = _build_quality_text(quality1, quality2)
        result_md   += f"\n---\n{quality_text}"
        result_md   += f"\n\n*TTA: {'فعال [OK]' if use_tta else 'غیرفعال'}*"

        chart = make_chart(probs_list, predicted_class)

        lines = ["### [Chart] احتمال هر کلاس\n"]
        for i, prob in enumerate(probs_list):
            bar    = "█" * int(prob * 20)
            pad    = "░" * (20 - len(bar))
            marker = " << [PREDICTED]" if i == predicted_class else ""
            lines.append(
                f"{CLASS_EMOJIS[i]} **{CLASS_NAMES_FA[i]}** "
                f"({CLASS_NAMES[i]}): "
                f"**{prob*100:.1f}%** `{bar}{pad}`{marker}"
            )

        lines.append("\n---")
        lines.append("### [Quality] کیفیت تصویر\n")
        lines.append(
            f"**عکس ۱:** امتیاز: {quality1['quality_score']}/100"
        )
        lines.append(
            f"**عکس ۲:** امتیاز: {quality2['quality_score']}/100"
        )

        detail_md = "\n\n".join(lines)

        return result_md, chart, detail_md, ""

    except Exception as e:
        err = f"[ERROR] خطا: {str(e)}"
        return err, None, "", err


def _build_quality_text(q1: dict, q2: dict) -> str:
    all_warnings = []
    if q1["warnings"]:
        all_warnings.append("**عکس ۱:**")
        all_warnings.extend(q1["warnings"])
    if q2["warnings"]:
        all_warnings.append("**عکس ۲:**")
        all_warnings.extend(q2["warnings"])

    if not all_warnings:
        return "[OK] کیفیت هر دو تصویر قابل قبول است"

    text  = "### [WARNING] هشدار کیفیت\n\n"
    text += "\n\n".join(all_warnings)
    text += (
        "\n\n*مدل برای شرایط سخت آموزش دیده، "
        "ولی دقت ممکن است کاهش یابد.*"
    )
    return text


def make_chart(probs: list, predicted_class: int):
    fig, ax   = plt.subplots(figsize=(9, 4))
    labels    = [
        f"{CLASS_EMOJIS[i]}\n{CLASS_NAMES[i]}"
        for i in range(NUM_CLASSES)
    ]
    colors    = [
        CLASS_COLORS[i] if i == predicted_class else "#E8E8E8"
        for i in range(NUM_CLASSES)
    ]
    bar_probs = [p * 100 for p in probs]

    bars = ax.bar(labels, bar_probs, color=colors,
                  edgecolor="black", linewidth=0.8)
    for bar, prob in zip(bars, bar_probs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{prob:.1f}%",
            ha="center", va="bottom",
            fontsize=11, fontweight="bold",
        )

    ax.set_ylim(0, 115)
    ax.set_ylabel("Probability (%)", fontsize=12)
    ax.set_title(
        f"Prediction: {CLASS_EMOJIS[predicted_class]} "
        f"{CLASS_NAMES[predicted_class]} "
        f"({probs[predicted_class]*100:.1f}%)",
        fontsize=13, fontweight="bold",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return fig

#rabet karbari
def create_ui():
    with gr.Blocks(
        title="Kinship Recognition",
        theme=gr.themes.Soft(),
        css="""
        .gradio-container { max-width: 1150px; margin: auto; }
        footer { visibility: hidden }
        """,
    ) as demo:

        gr.HTML("""
        <div style="
            text-align:center; padding:25px;
            background:linear-gradient(135deg,#667eea,#764ba2);
            border-radius:15px; margin-bottom:20px; color:white;
        ">
            <h1 style="margin:0; font-size:2.2em;">
                Kinship Recognition System
            </h1>
            <p style="margin:10px 0 0; font-size:1.1em; opacity:0.9;">
                تشخیص رابطه خویشاوندی | مقاوم در برابر شرایط سخت
            </p>
            <p style="margin:5px 0 0; font-size:0.9em; opacity:0.8;">
                [OK] کیفیت پایین &nbsp;|&nbsp;
                [OK] فلش &nbsp;|&nbsp;
                [OK] عینک &nbsp;|&nbsp;
                [OK] ماسک &nbsp;|&nbsp;
                [OK] نور کم
            </p>
        </div>
        """)

        gr.Markdown(f"**وضعیت مدل:** {MODEL_INFO}")

        with gr.Accordion("[Guide] راهنما", open=False):
            gr.Markdown("""
            ### چطور استفاده کنم؟
            1. عکس **پدر یا مادر** رو آپلود کن
            2. عکس **پسر یا دختر** رو آپلود کن
            3. دکمه **پیش‌بینی** رو بزن

            ### کلاس‌ها:
            | | کلاس | فارسی |
            |--|------|-------|
            | [X] | No Relation | بدون رابطه |
            | [Father-Son] | Father - Son | پدر - پسر |
            | [Father-Daughter] | Father - Daughter | پدر - دختر |
            | [Mother-Son] | Mother - Son | مادر - پسر |
            | [Mother-Daughter] | Mother - Daughter | مادر - دختر |
            """)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### [Upload] آپلود عکس‌ها")
                with gr.Row():
                    img1 = gr.Image(
                        label="عکس اول (پدر / مادر)",
                        type="numpy", height=260,
                    )
                    img2 = gr.Image(
                        label="عکس دوم (پسر / دختر)",
                        type="numpy", height=260,
                    )

                use_tta = gr.Checkbox(
                    label="TTA - دقت بالاتر",
                    value=True,
                )

                with gr.Row():
                    predict_btn = gr.Button(
                        "[Predict] پیش‌بینی کن",
                        variant="primary", size="lg",
                    )
                    clear_btn = gr.Button(
                        "[Clear] پاک کردن",
                        variant="secondary",
                    )

            with gr.Column(scale=1):
                gr.Markdown("### [Chart] نتیجه")
                result_out = gr.Markdown("*منتظر آپلود عکس ...*")
                chart_out  = gr.Plot(label="نمودار احتمالات")
                detail_out = gr.Markdown()
                error_out  = gr.Markdown(visible=False)

        predict_btn.click(
            fn=predict_kinship,
            inputs=[img1, img2, use_tta],
            outputs=[result_out, chart_out, detail_out, error_out],
        )

        def clear():
            return None, None, "*منتظر آپلود عکس ...*", None, "", ""

        clear_btn.click(
            fn=clear,
            inputs=[],
            outputs=[img1, img2, result_out,
                     chart_out, detail_out, error_out],
        )

        gr.HTML("""
        <div style="
            text-align:center; padding:15px; color:#666;
            font-size:0.9em; margin-top:20px;
            border-top:1px solid #eee;
        ">
            Kinship Recognition |
            EfficientNet-B4 + Cross-Attention + TTA |
            KinFaceW Dataset
        </div>
        """)

    return demo


if __name__ == "__main__":
    demo = create_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        inbrowser=True,
    )