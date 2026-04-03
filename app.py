"""Diabetic Retinopathy Detection & Staging Application
Uses a fine-tuned EfficientNet-B0 for classification and HuggingFace Moondream2
for generating natural language explanations of the analysis.
"""

import streamlit as st
import os
import json
from io import BytesIO
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import transforms, models
from transformers import AutoModelForCausalLM, AutoTokenizer
from dotenv import load_dotenv
from PIL import Image

# ─── Load environment variables ───
load_dotenv()

# ─── Page Configuration ───
st.set_page_config(
    page_title="DR Detect — Diabetic Retinopathy Analyzer",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS for Premium UI ───
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Global */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Header area */
    .main-header {
        text-align: center;
        padding: 2rem 0 1rem;
    }
    .main-header h1 {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6C63FF, #48C6EF, #6C63FF);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: gradient-shift 4s ease infinite;
        margin-bottom: 0.3rem;
    }
    @keyframes gradient-shift {
        0% { background-position: 0% center; }
        50% { background-position: 100% center; }
        100% { background-position: 0% center; }
    }
    .main-header p {
        color: #8892B0;
        font-size: 1.1rem;
        font-weight: 300;
    }

    /* Upload area */
    .upload-zone {
        border: 2px dashed #6C63FF44;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        background: linear-gradient(135deg, #6C63FF08, #48C6EF08);
        transition: all 0.3s ease;
    }
    .upload-zone:hover {
        border-color: #6C63FF;
        background: linear-gradient(135deg, #6C63FF12, #48C6EF12);
    }

    /* Stage cards */
    .stage-card {
        border-radius: 16px;
        padding: 1.8rem;
        margin: 1rem 0;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255,255,255,0.08);
        animation: fade-in 0.6s ease;
    }
    @keyframes fade-in {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .stage-0 { background: linear-gradient(135deg, #1a3a2a, #0E1117); border-left: 4px solid #10B981; }
    .stage-1 { background: linear-gradient(135deg, #2a3a1a, #0E1117); border-left: 4px solid #84CC16; }
    .stage-2 { background: linear-gradient(135deg, #3a3a1a, #0E1117); border-left: 4px solid #F59E0B; }
    .stage-3 { background: linear-gradient(135deg, #3a2a1a, #0E1117); border-left: 4px solid #F97316; }
    .stage-4 { background: linear-gradient(135deg, #3a1a1a, #0E1117); border-left: 4px solid #EF4444; }

    .stage-badge {
        display: inline-block;
        padding: 0.35rem 1rem;
        border-radius: 99px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 0.8rem;
    }
    .badge-0 { background: #10B98122; color: #10B981; }
    .badge-1 { background: #84CC1622; color: #84CC16; }
    .badge-2 { background: #F59E0B22; color: #F59E0B; }
    .badge-3 { background: #F9731622; color: #F97316; }
    .badge-4 { background: #EF444422; color: #EF4444; }

    /* Info cards */
    .info-card {
        background: linear-gradient(135deg, #1A1D29, #151821);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 14px;
        padding: 1.5rem;
        margin: 0.5rem 0;
    }
    .info-card h4 {
        color: #6C63FF;
        margin-bottom: 0.5rem;
    }

    /* Metric boxes */
    .metric-row {
        display: flex;
        gap: 1rem;
        margin: 1rem 0;
    }
    .metric-box {
        flex: 1;
        background: linear-gradient(135deg, #1A1D29, #151821);
        border: 1px solid rgba(108, 99, 255, 0.15);
        border-radius: 14px;
        padding: 1.2rem;
        text-align: center;
    }
    .metric-box .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #6C63FF;
    }
    .metric-box .metric-label {
        font-size: 0.8rem;
        color: #8892B0;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 0.3rem;
    }

    /* Progress bar */
    .severity-bar {
        height: 8px;
        border-radius: 99px;
        background: #1A1D29;
        overflow: hidden;
        margin: 1rem 0;
    }
    .severity-fill {
        height: 100%;
        border-radius: 99px;
        transition: width 1s ease;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0E1117, #151821);
    }

    /* Hide streamlit branding */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header { visibility: hidden; }

    /* Smooth image rendering */
    .stImage img {
        border-radius: 12px;
        border: 1px solid rgba(255,255,255,0.08);
    }

    /* Divider */
    .custom-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, #6C63FF44, transparent);
        margin: 2rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ─── Constants ───
STAGE_INFO = {
    0: {
        "name": "No DR",
        "severity": "None",
        "color": "#10B981",
        "description": "No visible signs of diabetic retinopathy detected.",
        "recommendation": "Continue regular annual eye examinations. Maintain blood sugar control.",
    },
    1: {
        "name": "Mild NPDR",
        "severity": "Low",
        "color": "#84CC16",
        "description": "Mild Non-Proliferative Diabetic Retinopathy — microaneurysms present.",
        "recommendation": "Schedule follow-up in 9–12 months. Optimize glycemic and blood pressure control.",
    },
    2: {
        "name": "Moderate NPDR",
        "severity": "Moderate",
        "color": "#F59E0B",
        "description": "Moderate Non-Proliferative Diabetic Retinopathy — more than just microaneurysms.",
        "recommendation": "Follow-up in 6 months. Refer to ophthalmologist. Strict metabolic control advised.",
    },
    3: {
        "name": "Severe NPDR",
        "severity": "High",
        "color": "#F97316",
        "description": "Severe Non-Proliferative Diabetic Retinopathy — extensive retinal abnormalities.",
        "recommendation": "Urgent ophthalmology referral. Consider pan-retinal photocoagulation. Follow-up in 2–3 months.",
    },
    4: {
        "name": "Proliferative DR",
        "severity": "Critical",
        "color": "#EF4444",
        "description": "Proliferative Diabetic Retinopathy — neovascularization and high risk of vision loss.",
        "recommendation": "Immediate treatment required. Pan-retinal photocoagulation or anti-VEGF therapy. Close monitoring.",
    },
}

# Clinical features typically associated with each stage (rule-based fallback)
STAGE_CLINICAL_FEATURES = {
    0: {"microaneurysms": False, "hemorrhages": False, "hard_exudates": False,
        "cotton_wool_spots": False, "venous_beading": False, "irma": False,
        "neovascularization": False, "vitreous_hemorrhage": False, "macular_edema_signs": False},
    1: {"microaneurysms": True, "hemorrhages": False, "hard_exudates": False,
        "cotton_wool_spots": False, "venous_beading": False, "irma": False,
        "neovascularization": False, "vitreous_hemorrhage": False, "macular_edema_signs": False},
    2: {"microaneurysms": True, "hemorrhages": True, "hard_exudates": True,
        "cotton_wool_spots": True, "venous_beading": False, "irma": False,
        "neovascularization": False, "vitreous_hemorrhage": False, "macular_edema_signs": False},
    3: {"microaneurysms": True, "hemorrhages": True, "hard_exudates": True,
        "cotton_wool_spots": True, "venous_beading": True, "irma": True,
        "neovascularization": False, "vitreous_hemorrhage": False, "macular_edema_signs": True},
    4: {"microaneurysms": True, "hemorrhages": True, "hard_exudates": True,
        "cotton_wool_spots": True, "venous_beading": True, "irma": True,
        "neovascularization": True, "vitreous_hemorrhage": True, "macular_edema_signs": True},
}


# ─── Model Loading ───
MODEL_PATH = Path("models/dr_classifier.pth")


@st.cache_resource
def load_moondream_model():
    """Load HuggingFace Moondream2 model for explanations."""
    try:
        model_id = "vikhyatk/moondream2"
        revision = "2024-08-26"
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        model = AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=True, revision=revision
        ).to(device)
        model.eval()
        return model, tokenizer, device
    except Exception as e:
        st.error(f"Failed to load Moondream model: {e}")
        return None, None, None

@st.cache_resource
def load_dr_model():
    """Load the trained EfficientNet-B0 DR classifier."""
    if not MODEL_PATH.exists():
        return None, None

    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)

    # Rebuild model architecture
    model = models.efficientnet_b0(weights=None)
    num_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, checkpoint["num_classes"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Build inference transform
    img_size = checkpoint.get("img_size", 224)
    inference_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return model, inference_transform


def classify_image(model, transform, image: Image.Image) -> tuple:
    """
    Classify a retinal image using the trained CNN.
    Returns (predicted_stage, confidence, all_probabilities).
    """
    img_tensor = transform(image.convert("RGB")).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]
        confidence, predicted = torch.max(probabilities, 0)

    return predicted.item(), confidence.item(), probabilities.numpy()


def get_moondream_explanation(image: Image.Image, stage: int, stage_name: str, confidence: float, md_model=None, md_tokenizer=None) -> dict:
    """
    Use moondream to generate a detailed clinical explanation
    based on the image and the CNN classification result.
    """
    prompt = f"""You are an expert ophthalmologist. A deep learning model has classified this retinal fundus image as:

Stage {stage}: {stage_name} (Confidence: {confidence:.0%})

The diabetic retinopathy stages are:
- Stage 0: No DR — no visible abnormalities
- Stage 1: Mild NPDR — microaneurysms only
- Stage 2: Moderate NPDR — hemorrhages, hard exudates, cotton wool spots
- Stage 3: Severe NPDR — extensive hemorrhages, venous beading, IRMA
- Stage 4: Proliferative DR — neovascularization, vitreous hemorrhage

Based on what you can see in this retinal image and the model's classification, provide:
1. A list of 2-4 specific clinical findings visible in this image
2. A detailed 3-5 sentence clinical explanation of the assessment

You MUST respond with ONLY a valid JSON object (no markdown, no code fences):
{{
    "findings": ["<finding 1>", "<finding 2>", ...],
    "explanation": "<detailed clinical explanation>"
}}

Respond with ONLY the JSON object."""

    if md_model is None or md_tokenizer is None:
        stage_info = STAGE_INFO[stage]
        return {
            "findings": [stage_info["description"]],
            "explanation": f"{stage_info['description']} {stage_info['recommendation']} (Moondream not loaded)",
        }

    try:
        with torch.no_grad():
            img_enc = md_model.encode_image(image)
            raw = md_model.answer_question(img_enc, prompt, md_tokenizer)

        raw = raw.strip()
        if raw.startswith("```json"):
            raw = raw[7:]
        elif raw.startswith("```"):
            raw = raw.split("\n", 1)[1]
            if raw.endswith("```"):
                raw = raw[:-3]
            raw = raw.strip()

        return json.loads(raw)

    except Exception as e:
        # Fallback: return rule-based explanation
        stage_info = STAGE_INFO[stage]
        return {
            "findings": [stage_info["description"]],
            "explanation": f"{stage_info['description']} {stage_info['recommendation']}",
        }


def analyze_retinal_image(model, transform, image: Image.Image) -> dict:
    """
    Two-stage analysis pipeline:
    1. CNN classifies DR stage
    2. Moondream generates explanation
    """
    # Stage 1: CNN Classification
    stage, confidence, probabilities = classify_image(model, transform, image)
    stage_info = STAGE_INFO.get(stage, STAGE_INFO[0])

    # Stage 2: Moondream Explanation (Note: this function assumes md_model and md_tokenizer are passed when used outside main)
    # We will just pass None here as this function is not the primary app entry point
    moondream_result = get_moondream_explanation(
        image, stage, stage_info["name"], confidence, None, None
    )

    return {
        "stage": stage,
        "stage_name": stage_info["name"],
        "confidence": confidence,
        "findings": moondream_result.get("findings", [stage_info["description"]]),
        "explanation": moondream_result.get("explanation", stage_info["description"]),
        "clinical_features": STAGE_CLINICAL_FEATURES.get(stage, STAGE_CLINICAL_FEATURES[0]),
        "probabilities": {
            STAGE_INFO[i]["name"]: float(probabilities[i])
            for i in range(len(probabilities))
        },
    }


def render_header():
    """Render the main application header."""
    st.markdown("""
    <div class="main-header">
        <h1>👁️ DR Detect</h1>
        <p>AI-Powered Diabetic Retinopathy Screening & Analysis</p>
    </div>
    <div class="custom-divider"></div>
    """, unsafe_allow_html=True)


def render_sidebar():
    """Render the sidebar with DR stage information."""
    with st.sidebar:
        st.markdown("### 📋 About DR Stages")

        for stage_num, info in STAGE_INFO.items():
            with st.expander(f"Stage {stage_num}: {info['name']}"):
                st.markdown(f"**Severity:** {info['severity']}")
                st.markdown(info["description"])
                st.markdown(f"**Recommendation:** {info['recommendation']}")

        st.markdown("---")
        st.markdown("""
        <div style="text-align:center; color:#8892B0; font-size:0.8rem;">
            <p>⚠️ <strong>Disclaimer</strong></p>
            <p>This tool is for educational & screening purposes only. 
            It should not replace professional medical diagnosis.</p>
        </div>
        """, unsafe_allow_html=True)


def render_results(result: dict):
    """Render the analysis results with styled components."""
    stage = result.get("stage", 0)
    stage_info = STAGE_INFO.get(stage, STAGE_INFO[0])
    confidence = result.get("confidence", 0.0)
    findings = result.get("findings", [])
    explanation = result.get("explanation", "")
    clinical_features = result.get("clinical_features", {})
    probabilities = result.get("probabilities", {})

    # ── Stage Result Card ──
    severity_percent = int((stage / 4) * 100)
    severity_colors = {
        0: "#10B981", 1: "#84CC16", 2: "#F59E0B", 3: "#F97316", 4: "#EF4444",
    }
    bar_color = severity_colors.get(stage, "#6C63FF")

    st.markdown(f"""
    <div class="stage-card stage-{stage}">
        <span class="stage-badge badge-{stage}">STAGE {stage}</span>
        <h2 style="margin:0; font-size:1.8rem; font-weight:700;">{stage_info['name']}</h2>
        <p style="color:#8892B0; margin-top:0.3rem;">{stage_info['description']}</p>
        <div class="severity-bar">
            <div class="severity-fill" style="width:{severity_percent}%; background:linear-gradient(90deg, {bar_color}88, {bar_color});"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Metrics Row ──
    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-box">
            <div class="metric-value">{stage}</div>
            <div class="metric-label">DR Stage</div>
        </div>
        <div class="metric-box">
            <div class="metric-value" style="color:{bar_color};">{stage_info['severity']}</div>
            <div class="metric-label">Severity</div>
        </div>
        <div class="metric-box">
            <div class="metric-value">{confidence:.0%}</div>
            <div class="metric-label">Confidence</div>
        </div>
        <div class="metric-box">
            <div class="metric-value">{len(findings)}</div>
            <div class="metric-label">Findings</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Class Probabilities Chart ──
    if probabilities:
        st.markdown("""
        <div class="info-card">
            <h4>📊 Classification Probabilities</h4>
        </div>
        """, unsafe_allow_html=True)
        prob_df = {name: prob for name, prob in probabilities.items()}
        st.bar_chart(prob_df)

    # ── Two-column detailed info ──
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h4>🔬 Clinical Explanation</h4>
        </div>
        """, unsafe_allow_html=True)
        st.markdown(explanation)

        st.markdown("""
        <div class="info-card">
            <h4>💊 Recommendation</h4>
        </div>
        """, unsafe_allow_html=True)
        st.markdown(stage_info["recommendation"])

    with col2:
        st.markdown("""
        <div class="info-card">
            <h4>📝 Key Findings</h4>
        </div>
        """, unsafe_allow_html=True)
        if findings:
            for finding in findings:
                st.markdown(f"- {finding}")
        else:
            st.markdown("_No significant findings detected._")

        st.markdown("""
        <div class="info-card">
            <h4>🧬 Clinical Features Detected</h4>
        </div>
        """, unsafe_allow_html=True)
        if clinical_features:
            feature_labels = {
                "microaneurysms": "Microaneurysms",
                "hemorrhages": "Hemorrhages",
                "hard_exudates": "Hard Exudates",
                "cotton_wool_spots": "Cotton Wool Spots",
                "venous_beading": "Venous Beading",
                "irma": "IRMA",
                "neovascularization": "Neovascularization",
                "vitreous_hemorrhage": "Vitreous Hemorrhage",
                "macular_edema_signs": "Macular Edema Signs",
            }
            for key, label in feature_labels.items():
                present = clinical_features.get(key, False)
                icon = "✅" if present else "❌"
                st.markdown(f"{icon} {label}")


# ═══════════════════════════════════════════════
#              MAIN APPLICATION
# ═══════════════════════════════════════════════

def main():
    render_header()
    render_sidebar()

    # Load models
    model, transform = load_dr_model()
    md_model, md_tokenizer, md_device = load_moondream_model()

    if model is None:
        st.warning(
            "⚠️ **DR classification model not found.** "
            "Please train the model first by running:\n\n"
            "```\npython train_model.py\n```"
        )

    # ── Upload Section ──
    st.markdown("### 📤 Upload Retinal Fundus Image")
    st.markdown("""
    <div class="upload-zone">
        <p style="font-size:1.1rem; color:#CCD6F6;">
            Upload a retinal fundus photograph for AI-powered DR analysis
        </p>
        <p style="color:#8892B0; font-size:0.85rem;">
            Supported formats: JPG, JPEG, PNG &nbsp;|&nbsp; Max size: 10 MB
        </p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose a retinal fundus image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)

        col_img, col_info = st.columns([1.5, 1])
        with col_img:
            st.image(image, caption="Uploaded Retinal Image", use_container_width=True)
        with col_info:
            st.markdown("""
            <div class="info-card">
                <h4>📷 Image Details</h4>
            </div>
            """, unsafe_allow_html=True)
            st.markdown(f"**Filename:** {uploaded_file.name}")
            st.markdown(f"**Size:** {uploaded_file.size / 1024:.1f} KB")
            st.markdown(f"**Dimensions:** {image.size[0]} × {image.size[1]} px")
            st.markdown(f"**Format:** {image.format or uploaded_file.type}")

        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

        # ── Analysis Button ──
        analyze_btn = st.button(
            "🔍  Analyze for Diabetic Retinopathy",
            use_container_width=True,
            type="primary",
        )

        if analyze_btn:
            if model is None:
                st.error("⚠️ Model not trained yet. Run `python train_model.py` first.")
                return

            try:
                with st.spinner("🧠 Classifying retinal image..."):
                    # Quick CNN classification
                    stage, confidence, probs = classify_image(model, transform, image)

                st.success(f"✅ Classification complete — Stage {stage}: {STAGE_INFO[stage]['name']} ({confidence:.0%})")

                with st.spinner("💬 Generating detailed explanation with AI..."):
                    result = {
                        "stage": stage,
                        "stage_name": STAGE_INFO[stage]["name"],
                        "confidence": confidence,
                        "clinical_features": STAGE_CLINICAL_FEATURES.get(stage, STAGE_CLINICAL_FEATURES[0]),
                        "probabilities": {
                            STAGE_INFO[i]["name"]: float(probs[i]) for i in range(len(probs))
                        },
                    }
                    # Get moondream explanation
                    moondream_result = get_moondream_explanation(
                        image, stage, STAGE_INFO[stage]["name"], confidence, md_model, md_tokenizer
                    )
                    result["findings"] = moondream_result.get("findings", [STAGE_INFO[stage]["description"]])
                    result["explanation"] = moondream_result.get("explanation", STAGE_INFO[stage]["description"])

                st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
                st.markdown("### 📊 Analysis Results")
                render_results(result)

            except json.JSONDecodeError:
                st.error("❌ Failed to parse AI explanation. Please try again.")
            except Exception as e:
                st.error(f"❌ Error during analysis: {str(e)}")

    else:
        # Show sample info when no image uploaded
        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

        st.markdown("### 🩺 How It Works")
        cols = st.columns(3)
        steps = [
            ("1️⃣", "Upload Image", "Upload a retinal fundus photograph captured during an eye examination."),
            ("2️⃣", "AI Classification", "A trained deep learning model classifies the DR stage with high accuracy."),
            ("3️⃣", "Get Results", "Receive the DR stage, confidence, clinical findings, and recommendations."),
        ]
        for col, (icon, title, desc) in zip(cols, steps):
            with col:
                st.markdown(f"""
                <div class="info-card" style="text-align:center; min-height:180px;">
                    <div style="font-size:2.5rem;">{icon}</div>
                    <h4>{title}</h4>
                    <p style="color:#8892B0; font-size:0.9rem;">{desc}</p>
                </div>
                """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
