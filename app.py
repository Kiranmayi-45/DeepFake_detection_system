"""
Gradio UI: multimodal deepfake detection with confidence + reference validation accuracy.
Edit model_metrics.json after training (rgb_acc, spec_acc, specrgb_acc from main.py).
"""
import json
import os
import re

import gradio as gr

import inference_2 as inference

_METRICS_PATH = os.path.join(os.path.dirname(__file__), "model_metrics.json")
_METRIC_KEYS = (
    "notebook_image_test_acc",
    "notebook_video_frame_test_acc",
    "image_rgb_val_acc",
    "audio_spec_val_acc",
    "multimodal_val_acc",
)
_DEFAULT_NOTE = (
    "<strong>Notebook</strong> (EfficientNet): run <code>model_training_and_evaluation.ipynb</code> → exports "
    "<code>notebook_*</code>. <strong>ETMC</strong>: run <code>main.py</code> → rgb / spec / fusion."
)


def _fmt_pct(val):
    if val is None:
        return "N/A"
    try:
        return f"{float(val):.2f}%"
    except (TypeError, ValueError):
        return "N/A"


def _load_metrics():
    m = {k: None for k in _METRIC_KEYS}
    note = _DEFAULT_NOTE
    try:
        if os.path.isfile(_METRICS_PATH):
            with open(_METRICS_PATH, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data.get("note"), str):
                note = data["note"]
            for key in _METRIC_KEYS:
                if key not in data:
                    continue
                v = data[key]
                if v is None:
                    m[key] = None
                elif isinstance(v, (int, float)):
                    m[key] = float(v)
    except (json.JSONDecodeError, OSError, TypeError):
        pass
    return m, note


MODEL_METRICS, METRICS_NOTE = _load_metrics()


def _metrics_block_html(compact: bool = False) -> str:
    nb_img = _fmt_pct(MODEL_METRICS.get("notebook_image_test_acc"))
    nb_vid = _fmt_pct(MODEL_METRICS.get("notebook_video_frame_test_acc"))
    etmc_rgb = _fmt_pct(MODEL_METRICS.get("image_rgb_val_acc"))
    aud = _fmt_pct(MODEL_METRICS.get("audio_spec_val_acc"))
    mm = _fmt_pct(MODEL_METRICS.get("multimodal_val_acc"))
    cls = "model-metrics model-metrics--compact" if compact else "model-metrics"
    return f"""
<div class="{cls}">
  <div class="model-metrics-title">Model accuracy</div>
  <div class="model-metrics-grid">
    <div class="metric-cell"><span class="metric-label">Image — notebook (EfficientNet-B0 test)</span><strong class="metric-val">{nb_img}</strong></div>
    <div class="metric-cell"><span class="metric-label">Video — notebook (same model, frame-level)</span><strong class="metric-val">{nb_vid}</strong></div>
    <div class="metric-cell"><span class="metric-label">ETMC image branch — main.py rgb_acc</span><strong class="metric-val">{etmc_rgb}</strong></div>
    <div class="metric-cell"><span class="metric-label">ETMC audio — main.py spec_acc</span><strong class="metric-val">{aud}</strong></div>
    <div class="metric-cell"><span class="metric-label">ETMC multimodal — main.py specrgb_acc</span><strong class="metric-val">{mm}</strong></div>
  </div>
  <p class="metrics-footnote">{METRICS_NOTE}</p>
</div>
""".strip()


def _format_image_video_output(raw: str) -> str:
    if not raw or not raw.strip():
        return (
            '<div class="panel-stack">'
            '<div class="empty-state">Upload a file and click <strong>Run detection</strong> for this sample’s '
            "<strong>confidence score</strong>. Below: validation accuracy for each modality (not this file).</div>"
            + _metrics_block_html(compact=True)
            + "</div>"
        )

    raw = raw.strip()
    first = raw.split("\n")[0] if raw else ""
    is_fake = "FAKE" in first.upper() and "NOT" not in first.upper()
    is_real = "REAL" in first.upper()

    m = re.search(r"Confidence[^:]*:\s*([\d.]+)", raw, re.I)
    conf = m.group(1) if m else "—"

    if is_fake:
        badge, subtitle, card_class = "FAKE", "Model classifies this sample as synthetic / manipulated.", "result-fake"
    elif is_real:
        badge, subtitle, card_class = "REAL", "Model classifies this sample as likely authentic.", "result-real"
    else:
        badge, subtitle, card_class = "Result", "", "result-neutral"

    conf_block = f'<div class="conf-big">{conf}<span class="pct">%</span></div>' if conf != "—" else ""

    return f"""
<div class="panel-stack">
<div class="result-card {card_class}">
  <div class="result-badge">{badge}</div>
  <p class="result-sub">{subtitle}</p>
  {conf_block}
  <p class="conf-label">Confidence score (this sample)</p>
</div>
{_metrics_block_html(compact=False)}
</div>
""".strip()


def _format_audio_output(raw: str) -> str:
    if not raw or not raw.strip():
        return (
            '<div class="panel-stack">'
            '<div class="empty-state">Upload audio and click <strong>Run detection</strong>.</div>'
            + _metrics_block_html(compact=True)
            + "</div>"
        )
    raw = raw.strip()
    if "REAL" in raw.upper():
        card_class, badge = "result-real", "REAL"
    elif "FAKE" in raw.upper():
        card_class, badge = "result-fake", "FAKE"
    else:
        card_class, badge = "result-neutral", "—"

    return f"""
<div class="panel-stack">
<div class="result-card {card_class}">
  <div class="result-badge">{badge}</div>
  <p class="result-audio-msg">{raw}</p>
</div>
{_metrics_block_html(compact=False)}
</div>
""".strip()


def run_image(img):
    if img is None:
        return _format_image_video_output("")
    try:
        raw = inference.deepfakes_image_predict(img)
    except Exception as e:
        return f'<div class="error-box">Error: {str(e)}</div>'
    return _format_image_video_output(raw)


def run_video(vid):
    if vid is None:
        return _format_image_video_output("")
    try:
        raw = inference.deepfakes_video_predict(vid)
    except Exception as e:
        return f'<div class="error-box">Error: {str(e)}</div>'
    return _format_image_video_output(raw)


def run_audio(aud):
    if aud is None:
        return _format_audio_output("")
    try:
        raw = inference.deepfakes_spec_predict(aud)
    except Exception as e:
        return f'<div class="error-box">Error: {str(e)}</div>'
    return _format_audio_output(raw)


def _empty_panel_image():
    return _format_image_video_output("")


def _empty_panel_video():
    return _format_image_video_output("")


def _empty_panel_audio():
    return _format_audio_output("")


CUSTOM_CSS = """
/* Black & white UI — light mode */
.gradio-container { max-width: 1100px !important; margin: auto !important; }
footer { display: none !important; }

.app-hero-wrap {
  padding: 0.25rem 0 1rem 0;
  border-bottom: 2px solid #000000;
  margin-bottom: 1rem;
}
.app-hero-title {
  font-size: 1.9rem;
  font-weight: 800;
  margin: 0 0 0.5rem 0;
  color: #000000;
  letter-spacing: -0.02em;
}
.app-hero-desc {
  margin: 0;
  font-size: 1.02rem;
  line-height: 1.6;
  color: #404040;
}
.app-hero-desc strong { color: #000000; }
.app-hero-desc code {
  background: #e8e8e8;
  color: #000000;
  padding: 0.1em 0.35em;
  border-radius: 4px;
  font-size: 0.9em;
  border: 1px solid #b0b0b0;
}

.panel-stack { display: flex; flex-direction: column; gap: 1rem; }
.empty-state {
  color: #333333;
  padding: 1.25rem;
  text-align: center;
  border: 1px dashed #000000;
  border-radius: 12px;
  background: #fafafa;
}
.empty-state strong { color: #000000; text-decoration: underline; text-underline-offset: 3px; }

.result-card {
  border-radius: 16px;
  padding: 1.75rem;
  min-height: 160px;
  border: 1px solid #000000;
  background: #ffffff;
  box-shadow: 4px 4px 0 #000000;
}
/* REAL vs FAKE: contrast by border weight only (no colour) */
.result-real { border-left: 6px solid #000000; }
.result-fake { border-left: 6px solid #737373; }
.result-neutral { border-left: 6px solid #b0b0b0; }
.result-badge {
  font-size: 1.45rem;
  font-weight: 800;
  letter-spacing: 0.08em;
  margin-bottom: 0.5rem;
}
.result-real .result-badge { color: #000000; }
.result-fake .result-badge { color: #404040; }
.result-sub { color: #525252; font-size: 0.95rem; margin: 0 0 1rem 0; line-height: 1.45; }
.conf-label { color: #737373; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.1em; margin: 0; }
.conf-big {
  font-size: 2.75rem;
  font-weight: 700;
  color: #000000;
  line-height: 1;
  margin: 0.25rem 0 0.5rem 0;
}
.conf-big .pct { font-size: 1.4rem; color: #737373; margin-left: 2px; }
.result-audio-msg { color: #262626; margin: 0; font-size: 1.05rem; line-height: 1.5; }

.model-metrics {
  border-radius: 12px;
  padding: 1rem 1.15rem;
  background: #f5f5f5;
  border: 2px solid #000000;
}
.model-metrics--compact { padding: 0.75rem 1rem; }
.model-metrics-title {
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.12em;
  color: #000000;
  font-weight: 700;
  margin-bottom: 0.65rem;
}
.model-metrics-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(148px, 1fr));
  gap: 0.5rem;
}
.metric-cell {
  background: #ffffff;
  border-radius: 8px;
  padding: 0.5rem 0.65rem;
  border: 1px solid #000000;
}
.metric-label { display: block; font-size: 0.75rem; color: #525252; margin-bottom: 0.2rem; }
.metric-val { font-size: 1.15rem; color: #000000; font-weight: 700; }
.metrics-footnote {
  margin: 0.65rem 0 0 0;
  font-size: 0.72rem;
  color: #525252;
  line-height: 1.4;
}

.error-box {
  padding: 1rem;
  border-radius: 12px;
  background: #f0f0f0;
  border: 2px solid #000000;
  color: #000000;
}
.tab-hint { font-size: 0.9rem; color: #404040; margin-top: 0.25rem; margin-bottom: 1rem; }

.app-footer-note {
  text-align: center;
  font-size: 0.85rem;
  margin: 1rem 0 0 0;
  color: #525252;
}
.app-footer-note code {
  background: #e8e8e8;
  color: #000000;
  padding: 0.1em 0.35em;
  border-radius: 4px;
  border: 1px solid #b0b0b0;
}
.dark .app-footer-note,
[data-theme="dark"] .app-footer-note { color: #a3a3a3 !important; }
.dark .app-footer-note code,
[data-theme="dark"] .app-footer-note code {
  background: #262626 !important;
  color: #ffffff !important;
  border-color: #737373 !important;
}

/* Gradio tabs: black accent */
button.selected,
.tab-nav button.selected { border-color: #000000 !important; }

/* Dark theme — white on black, grey accents only */
.dark .app-hero-wrap,
[data-theme="dark"] .app-hero-wrap { border-bottom-color: #ffffff !important; }
.dark .app-hero-title,
[data-theme="dark"] .app-hero-title { color: #ffffff !important; }
.dark .app-hero-desc,
[data-theme="dark"] .app-hero-desc { color: #d4d4d4 !important; }
.dark .app-hero-desc strong,
[data-theme="dark"] .app-hero-desc strong { color: #ffffff !important; }
.dark .app-hero-desc code,
[data-theme="dark"] .app-hero-desc code {
  background: #262626 !important;
  color: #ffffff !important;
  border-color: #737373 !important;
}

.dark .tab-hint,
[data-theme="dark"] .tab-hint { color: #a3a3a3 !important; }

.dark .empty-state,
[data-theme="dark"] .empty-state {
  background: #171717 !important;
  border-color: #ffffff !important;
  color: #e5e5e5 !important;
}
.dark .empty-state strong,
[data-theme="dark"] .empty-state strong { color: #ffffff !important; }

.dark .result-card,
[data-theme="dark"] .result-card {
  background: #0a0a0a !important;
  border-color: #ffffff !important;
  box-shadow: 4px 4px 0 #525252 !important;
}
.dark .result-real,
[data-theme="dark"] .result-real { border-left-color: #ffffff !important; }
.dark .result-fake,
[data-theme="dark"] .result-fake { border-left-color: #a3a3a3 !important; }
.dark .result-neutral,
[data-theme="dark"] .result-neutral { border-left-color: #737373 !important; }

.dark .result-real .result-badge,
[data-theme="dark"] .result-real .result-badge { color: #ffffff !important; }
.dark .result-fake .result-badge,
[data-theme="dark"] .result-fake .result-badge { color: #d4d4d4 !important; }

.dark .result-sub,
[data-theme="dark"] .result-sub { color: #a3a3a3 !important; }
.dark .conf-label,
[data-theme="dark"] .conf-label { color: #a3a3a3 !important; }
.dark .conf-big,
[data-theme="dark"] .conf-big { color: #ffffff !important; }
.dark .conf-big .pct,
[data-theme="dark"] .conf-big .pct { color: #a3a3a3 !important; }
.dark .result-audio-msg,
[data-theme="dark"] .result-audio-msg { color: #e5e5e5 !important; }

.dark .model-metrics,
[data-theme="dark"] .model-metrics {
  background: #171717 !important;
  border-color: #ffffff !important;
}
.dark .model-metrics-title,
[data-theme="dark"] .model-metrics-title { color: #ffffff !important; }
.dark .metric-cell,
[data-theme="dark"] .metric-cell {
  background: #0a0a0a !important;
  border-color: #737373 !important;
}
.dark .metric-label,
[data-theme="dark"] .metric-label { color: #a3a3a3 !important; }
.dark .metric-val,
[data-theme="dark"] .metric-val { color: #ffffff !important; }
.dark .metrics-footnote,
[data-theme="dark"] .metrics-footnote { color: #a3a3a3 !important; }

.dark .error-box,
[data-theme="dark"] .error-box {
  background: #262626 !important;
  border-color: #ffffff !important;
  color: #ffffff !important;
}
"""

if hasattr(gr.themes, "Monochrome"):
    theme = gr.themes.Monochrome()
else:
    theme = gr.themes.Soft(primary_hue="zinc", secondary_hue="zinc", neutral_hue="zinc")

with gr.Blocks(
    theme=theme,
    css=CUSTOM_CSS,
    title="DeepFake Detector",
) as app:
    gr.HTML(
        """
        <div class="app-hero-wrap">
          <h1 class="app-hero-title">Multimodal DeepFake Detector</h1>
          <p class="app-hero-desc">
            Analyze <strong>images</strong>, <strong>videos</strong>, or <strong>audio</strong>.
            Each run shows a <strong>confidence score</strong> for that file and
            <strong>validation accuracy</strong> for the trained modalities.
            Update numbers in <code>model_metrics.json</code> after you train.
          </p>
        </div>
        """
    )

    with gr.Tabs():
        with gr.Tab("Image"):
            gr.Markdown('<p class="tab-hint">Clear face or portrait. JPG, PNG, WebP.</p>')
            with gr.Row(equal_height=True):
                with gr.Column(scale=1):
                    img_in = gr.Image(label="Upload image", type="numpy", height=320)
                    with gr.Row():
                        btn_img = gr.Button("Run detection", variant="primary", scale=2)
                        clr_img = gr.Button("Clear", variant="secondary")
                with gr.Column(scale=1):
                    out_img = gr.HTML(value=_empty_panel_image())
            gr.Examples(
                examples=["images/lady.jpg", "images/fake_image.jpg"],
                inputs=img_in,
                label="Quick examples",
            )
            btn_img.click(run_image, inputs=[img_in], outputs=[out_img])
            clr_img.click(lambda: (None, _empty_panel_image()), outputs=[img_in, out_img])

        with gr.Tab("Video"):
            gr.Markdown('<p class="tab-hint">Short clips; a few frames are sampled.</p>')
            with gr.Row(equal_height=True):
                with gr.Column(scale=1):
                    vid_in = gr.Video(label="Upload video", height=320)
                    with gr.Row():
                        btn_vid = gr.Button("Run detection", variant="primary", scale=2)
                        clr_vid = gr.Button("Clear", variant="secondary")
                with gr.Column(scale=1):
                    out_vid = gr.HTML(value=_empty_panel_video())
            gr.Examples(
                examples=["videos/celeb_synthesis.mp4", "videos/real-1.mp4"],
                inputs=vid_in,
                label="Quick examples",
            )
            btn_vid.click(run_video, inputs=[vid_in], outputs=[out_vid])
            clr_vid.click(lambda: (None, _empty_panel_video()), outputs=[vid_in, out_vid])

        with gr.Tab("Audio"):
            gr.Markdown('<p class="tab-hint">WAV, MP3, FLAC, etc.</p>')
            with gr.Row(equal_height=True):
                with gr.Column(scale=1):
                    aud_in = gr.Audio(label="Upload audio", type="numpy")
                    with gr.Row():
                        btn_aud = gr.Button("Run detection", variant="primary", scale=2)
                        clr_aud = gr.Button("Clear", variant="secondary")
                with gr.Column(scale=1):
                    out_aud = gr.HTML(value=_empty_panel_audio())
            gr.Examples(
                examples=["audios/DF_E_2000027.flac", "audios/DF_E_2000031.flac"],
                inputs=aud_in,
                label="Quick examples",
            )
            btn_aud.click(run_audio, inputs=[aud_in], outputs=[out_aud])
            clr_aud.click(lambda: (None, _empty_panel_audio()), outputs=[aud_in, out_aud])

    gr.Markdown(
        """
        ---
        <p class="app-footer-note">
          Model estimates only — not legal proof. Edit <code>model_metrics.json</code> with your validation accuracies.
        </p>
        """
    )

if __name__ == "__main__":
    app.launch(share=False)
