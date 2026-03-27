"""
╔══════════════════════════════════════════════════════════════╗
║         CIFAKE — Détecteur d'Images IA vs Réelles            ║
║         Application Streamlit — 3 Modèles disponibles        ║
╚══════════════════════════════════════════════════════════════╝

Lancer avec :  streamlit run app.py
"""

import os
import io
import warnings
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CIFAKE Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

/* ── Header ── */
.main-header {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    padding: 2.5rem 2rem;
    border-radius: 16px;
    margin-bottom: 2rem;
    text-align: center;
    color: white;
}
.main-header h1 { font-size: 2.8rem; font-weight: 700; margin: 0; letter-spacing: -1px; }
.main-header p  { font-size: 1.1rem; opacity: 0.75; margin-top: 0.5rem; }

/* ── Cards ── */
.card {
    background: #1a1a2e;
    border: 1px solid #2d2d4e;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}
.metric-card {
    background: linear-gradient(135deg, #1a1a2e, #16213e);
    border: 1px solid #0f3460;
    border-radius: 12px;
    padding: 1.2rem;
    text-align: center;
}

/* ── Prediction badges ── */
.badge-fake {
    background: linear-gradient(135deg, #c0392b, #e74c3c);
    color: white; padding: 1rem 2rem; border-radius: 50px;
    font-size: 1.8rem; font-weight: 700; display: inline-block;
    box-shadow: 0 4px 20px rgba(231,76,60,0.4);
}
.badge-real {
    background: linear-gradient(135deg, #1e8449, #2ecc71);
    color: white; padding: 1rem 2rem; border-radius: 50px;
    font-size: 1.8rem; font-weight: 700; display: inline-block;
    box-shadow: 0 4px 20px rgba(46,204,113,0.4);
}

/* ── Progress bar override ── */
div[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, #302b63, #e74c3c) !important;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #0f0c29;
    border-right: 1px solid #2d2d4e;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
    background: #1a1a2e; border-radius: 8px 8px 0 0;
    color: #aaa; border: 1px solid #2d2d4e; border-bottom: none;
}
.stTabs [aria-selected="true"] {
    background: #302b63 !important; color: white !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# HELPERS — IMAGE ANALYSIS
# ─────────────────────────────────────────────────────────────
def analyze_image(img: Image.Image):
    """Compute visual stats on the uploaded image."""
    arr = np.array(img.convert("RGB"))
    stats = {
        "mean_r": float(arr[:, :, 0].mean()),
        "mean_g": float(arr[:, :, 1].mean()),
        "mean_b": float(arr[:, :, 2].mean()),
        "std_r":  float(arr[:, :, 0].std()),
        "std_g":  float(arr[:, :, 1].std()),
        "std_b":  float(arr[:, :, 2].std()),
        "contrast": float(arr.mean(axis=2).std()),
        "brightness": float(arr.mean()),
    }
    return arr, stats


def plot_pixel_histogram(arr):
    """RGB channel histogram."""
    fig, ax = plt.subplots(figsize=(7, 3), facecolor="#1a1a2e")
    ax.set_facecolor("#1a1a2e")
    colors = [("#e74c3c", "Rouge"), ("#2ecc71", "Vert"), ("#3498db", "Bleu")]
    for ch, (color, label) in enumerate(colors):
        ax.hist(arr[:, :, ch].flatten(), bins=64, color=color,
                alpha=0.6, label=label, density=True)
    ax.set_xlabel("Intensité pixel", color="white")
    ax.set_ylabel("Densité", color="white")
    ax.set_title("Distribution RGB", color="white", fontweight="bold")
    ax.tick_params(colors="white")
    ax.legend(facecolor="#2d2d4e", labelcolor="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#2d2d4e")
    fig.tight_layout()
    return fig


def plot_channel_bars(stats):
    """Mean and std bar chart per channel."""
    fig, ax = plt.subplots(figsize=(5, 3), facecolor="#1a1a2e")
    ax.set_facecolor("#1a1a2e")
    channels = ["Rouge", "Vert", "Bleu"]
    means = [stats["mean_r"], stats["mean_g"], stats["mean_b"]]
    stds  = [stats["std_r"],  stats["std_g"],  stats["std_b"]]
    colors = ["#e74c3c", "#2ecc71", "#3498db"]
    bars = ax.bar(channels, means, yerr=stds, color=colors, alpha=0.8,
                  capsize=6, width=0.5)
    ax.set_ylim(0, 280)
    ax.set_ylabel("Intensité moyenne", color="white")
    ax.set_title("Canaux RGB", color="white", fontweight="bold")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#2d2d4e")
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────
# MODEL LOADERS  (cached — loaded only once)
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="⏳ Chargement du Modèle 1 (ViT)…")
def load_vit():
    from transformers import ViTForImageClassification, ViTFeatureExtractor
    name = "dima806/ai_vs_real_image_detection"
    model = ViTForImageClassification.from_pretrained(name)
    extractor = ViTFeatureExtractor.from_pretrained(name)
    return model, extractor


@st.cache_resource(show_spinner="⏳ Chargement du Modèle 2 (CNN 32×32)…")
def load_cnn2(model_path: str):
    import tensorflow as tf
    return tf.keras.models.load_model(model_path)


@st.cache_resource(show_spinner="⏳ Chargement du Modèle 3 (CNN 128×128)…")
def load_cnn3(model_path: str):
    import tensorflow as tf
    return tf.keras.models.load_model(model_path)


# ─────────────────────────────────────────────────────────────
# PREDICTION FUNCTIONS
# ─────────────────────────────────────────────────────────────
def predict_vit(img: Image.Image):
    """Model 1 — HuggingFace ViT."""
    import torch
    model, extractor = load_vit()
    inputs = extractor(images=img.convert("RGB"), return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1).squeeze().numpy()
        pred = int(torch.argmax(logits, dim=1).item())
    # model: 0=FAKE, 1=REAL  (verify with model.config.id2label)
    label = "REAL" if pred == 1 else "FAKE"
    confidence = float(probs[pred])
    return label, confidence, {
        "FAKE": float(probs[0]),
        "REAL": float(probs[1]),
    }


def predict_cnn2(img: Image.Image, model_path: str):
    """Model 2 — Keras CNN 32×32 (sigmoid output, Rescaling built-in)."""
    import numpy as np
    model = load_cnn2(model_path)
    img_resized = img.convert("RGB").resize((32, 32))
    arr = np.array(img_resized, dtype=np.float32)          # model has Rescaling(1/255) inside
    arr = np.expand_dims(arr, axis=0)
    prob_real = float(model.predict(arr, verbose=0)[0][0])  # sigmoid → P(REAL)
    prob_fake = 1.0 - prob_real
    label = "REAL" if prob_real > 0.5 else "FAKE"
    confidence = prob_real if label == "REAL" else prob_fake
    return label, confidence, {"FAKE": prob_fake, "REAL": prob_real}


def predict_cnn3(img: Image.Image, model_path: str):
    """Model 3 — Keras CNN 128×128 (softmax 2 classes, manual /255)."""
    import numpy as np
    model = load_cnn3(model_path)
    img_resized = img.convert("RGB").resize((128, 128))
    arr = np.array(img_resized, dtype=np.float32) / 255.0  # manual normalisation
    arr = np.expand_dims(arr, axis=0)
    probs = model.predict(arr, verbose=0)[0]               # [P(FAKE), P(REAL)]
    label = "REAL" if np.argmax(probs) == 1 else "FAKE"
    confidence = float(probs[1] if label == "REAL" else probs[0])
    return label, confidence, {"FAKE": float(probs[0]), "REAL": float(probs[1])}


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 CIFAKE Detector")
    st.markdown("---")

    st.markdown("### 🤖 Choix du Modèle")
    model_choice = st.selectbox(
        "Modèle",
        options=["Modèle 1 — ViT (HuggingFace)", 
                 "Modèle 2 — CNN 32×32 (TensorFlow)",
                 "Modèle 3 — CNN 128×128 (TensorFlow)"],
        index=0,
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("### 📁 Chemins des modèles sauvegardés")

    if model_choice == "Modèle 2 — CNN 32×32 (TensorFlow)":
        model_path = st.text_input(
            "Chemin vers my_model.keras",
            value="my_model.keras",
            help="Fichier .keras ou .h5 sauvegardé après l'entraînement",
        )
    elif model_choice == "Modèle 3 — CNN 128×128 (TensorFlow)":
        model_path = st.text_input(
            "Chemin vers le modèle CNN 128px",
            value="model_casia_AI_image_predictor_cnn.h5",
            help="Fichier .h5 sauvegardé après l'entraînement",
        )
    else:
        model_path = None  # ViT loaded from HuggingFace

    st.markdown("---")
    st.markdown("### ℹ️ À propos des modèles")
    info = {
        "Modèle 1 — ViT (HuggingFace)": {
            "acc": "~98%", "input": "Toute taille",
            "desc": "Vision Transformer pré-entraîné sur HuggingFace. Très précis, nécessite `transformers` + `torch`.",
        },
        "Modèle 2 — CNN 32×32 (TensorFlow)": {
            "acc": "~92.7%", "input": "32×32 px",
            "desc": "CNN léger entraîné from scratch. Normalisation incluse (couche Rescaling). Rapide et efficace.",
        },
        "Modèle 3 — CNN 128×128 (TensorFlow)": {
            "acc": "~93.5%", "input": "128×128 px",
            "desc": "CNN profond avec Dropout. Images normalisées /255 manuellement. Meilleure généralisation.",
        },
    }[model_choice]

    st.metric("Accuracy (validation)", info["acc"])
    st.metric("Résolution d'entrée", info["input"])
    st.caption(info["desc"])

    st.markdown("---")
    st.markdown("### 📊 Dataset")
    st.caption(
        "CIFAKE : 60 000 images réelles (CIFAR-10) + "
        "60 000 images générées par Stable Diffusion v1-4."
    )


# ─────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🔍 CIFAKE Detector</h1>
    <p>Détection d'images générées par IA — Real vs Fake</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🖼️ Analyse d'image", "📊 Comparaison des modèles", "📖 Documentation"])


# ══════════════════════════════════════════════════════════════
# TAB 1 — IMAGE ANALYSIS
# ══════════════════════════════════════════════════════════════
with tab1:
    col_upload, col_result = st.columns([1, 1], gap="large")

    with col_upload:
        st.markdown("### 📤 Uploader une image")
        uploaded = st.file_uploader(
            "Choisir une image (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
        )

        if uploaded:
            img = Image.open(uploaded)
            st.image(img, caption=f"Image uploadée — {img.size[0]}×{img.size[1]} px",
                     use_column_width=True)

            # Image stats
            arr, stats = analyze_image(img)
            st.markdown("#### 📐 Informations")
            c1, c2, c3 = st.columns(3)
            c1.metric("Largeur",    f"{img.size[0]} px")
            c2.metric("Hauteur",    f"{img.size[1]} px")
            c3.metric("Mode",       img.mode)

            c4, c5, c6 = st.columns(3)
            c4.metric("Luminosité", f"{stats['brightness']:.1f}")
            c5.metric("Contraste",  f"{stats['contrast']:.1f}")
            c6.metric("Taille",     f"{uploaded.size / 1024:.1f} KB")

    with col_result:
        if uploaded:
            st.markdown("### 🎯 Prédiction")

            predict_btn = st.button("🚀 Analyser l'image", type="primary",
                                    use_container_width=True)

            if predict_btn:
                with st.spinner("Analyse en cours…"):
                    try:
                        if model_choice == "Modèle 1 — ViT (HuggingFace)":
                            label, confidence, all_probs = predict_vit(img)

                        elif model_choice == "Modèle 2 — CNN 32×32 (TensorFlow)":
                            if not os.path.exists(model_path):
                                st.error(f"❌ Fichier introuvable : `{model_path}`  \n"
                                         "Vérifiez le chemin dans la sidebar.")
                                st.stop()
                            label, confidence, all_probs = predict_cnn2(img, model_path)

                        else:  # Modèle 3
                            if not os.path.exists(model_path):
                                st.error(f"❌ Fichier introuvable : `{model_path}`  \n"
                                         "Vérifiez le chemin dans la sidebar.")
                                st.stop()
                            label, confidence, all_probs = predict_cnn3(img, model_path)

                        # ── Result badge ────────────────────────────
                        badge_class = "badge-fake" if label == "FAKE" else "badge-real"
                        emoji = "🤖" if label == "FAKE" else "📷"
                        st.markdown(
                            f'<div style="text-align:center; margin: 1.5rem 0">'
                            f'<span class="{badge_class}">{emoji} {label}</span>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

                        # ── Confidence ───────────────────────────────
                        st.markdown(f"**Confiance : {confidence*100:.1f}%**")
                        st.progress(confidence)

                        # ── Probability bars ─────────────────────────
                        st.markdown("#### Probabilités par classe")
                        col_f, col_r = st.columns(2)

                        p_fake = all_probs["FAKE"]
                        p_real = all_probs["REAL"]

                        with col_f:
                            st.metric("🤖 FAKE", f"{p_fake*100:.1f}%",
                                      delta=None)
                            st.progress(p_fake)
                        with col_r:
                            st.metric("📷 REAL", f"{p_real*100:.1f}%",
                                      delta=None)
                            st.progress(p_real)

                        # ── Verdict ──────────────────────────────────
                        st.markdown("---")
                        verdict_color = "#e74c3c" if label == "FAKE" else "#2ecc71"
                        verdict_text = (
                            "⚠️ Cette image semble avoir été **générée par IA** (Stable Diffusion ou similaire)."
                            if label == "FAKE"
                            else "✅ Cette image semble être une **photo réelle** (non générée par IA)."
                        )
                        st.markdown(
                            f'<div style="background:{verdict_color}22; border-left: 4px solid {verdict_color}; '
                            f'padding: 1rem; border-radius: 8px;">{verdict_text}</div>',
                            unsafe_allow_html=True,
                        )

                        if confidence < 0.65:
                            st.warning("⚠️ La confiance est faible (<65%). Essayez un autre modèle pour confirmer.")

                    except ImportError as e:
                        st.error(f"❌ Bibliothèque manquante : {e}  \n"
                                 "Installez-la avec `pip install transformers torch` (ViT) ou "
                                 "`pip install tensorflow` (CNN).")
                    except Exception as e:
                        st.error(f"❌ Erreur lors de la prédiction : {e}")

        else:
            st.info("👆 Uploadez une image pour commencer l'analyse.")

    # ── Visual analysis (below upload/result) ──────────────────
    if uploaded:
        st.markdown("---")
        st.markdown("### 📊 Analyse Visuelle")

        col_hist, col_bars = st.columns([2, 1])

        with col_hist:
            fig_hist = plot_pixel_histogram(arr)
            st.pyplot(fig_hist, use_container_width=True)
            plt.close(fig_hist)

        with col_bars:
            fig_bars = plot_channel_bars(stats)
            st.pyplot(fig_bars, use_container_width=True)
            plt.close(fig_bars)

        # Edge visualization
        st.markdown("#### 🔎 Détection de contours (Sobel)")
        gray = np.array(img.convert("L").resize((256, 256)), dtype=np.float64)
        sobel_x = np.array([[1,0,-1],[2,0,-2],[1,0,-1]])
        sobel_y = np.array([[1,2,1],[0,0,0],[-1,-2,-1]])
        from scipy.ndimage import convolve
        edges_x = np.abs(convolve(gray, sobel_x))
        edges_y = np.abs(convolve(gray, sobel_y))
        edges   = np.clip(edges_x + edges_y, 0, 255).astype(np.uint8)

        fig_edge, axes_e = plt.subplots(1, 3, figsize=(12, 3.5),
                                         facecolor="#1a1a2e")
        titles = ["Original (256px)", "Sobel X", "Sobel Y + X (contours)"]
        imgs_e = [np.array(img.resize((256, 256))), edges_x, edges]
        cmaps  = [None, "hot", "hot"]
        for ax, title, im, cmap in zip(axes_e, titles, imgs_e, cmaps):
            ax.set_facecolor("#1a1a2e")
            ax.imshow(im, cmap=cmap)
            ax.set_title(title, color="white", fontsize=10)
            ax.axis("off")
        fig_edge.tight_layout(pad=0.5)
        st.pyplot(fig_edge, use_container_width=True)
        plt.close(fig_edge)

        edge_density = int(np.sum(edges > 100))
        st.caption(f"Densité de contours : **{edge_density:,} pixels** actifs  "
                   f"({'haute — image détaillée' if edge_density > 5000 else 'faible — image lisse ou uniforme'})")


# ══════════════════════════════════════════════════════════════
# TAB 2 — MODEL COMPARISON
# ══════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 📊 Comparaison des 3 Modèles")

    # Table
    data = {
        "Modèle": ["Modèle 1 — ViT", "Modèle 2 — CNN 32px", "Modèle 3 — CNN 128px"],
        "Architecture": ["Vision Transformer", "CNN + ANN léger", "CNN profond + Dropout"],
        "Résolution": ["Variable", "32×32", "128×128"],
        "Accuracy Val.": ["~98%", "~92.7%", "~93.5%"],
        "Params (approx)": ["86M", "~50K", "~200K"],
        "Framework": ["PyTorch (HF)", "TensorFlow/Keras", "TensorFlow/Keras"],
        "Activation sortie": ["softmax", "sigmoid", "softmax"],
    }

    import pandas as pd
    df = pd.DataFrame(data)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # Bar chart comparison
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("#### Accuracy (Validation)")
        fig_acc, ax = plt.subplots(figsize=(6, 3.5), facecolor="#1a1a2e")
        ax.set_facecolor("#1a1a2e")
        models_names = ["ViT\n(HuggingFace)", "CNN 32px\n(Modèle 2)", "CNN 128px\n(Modèle 3)"]
        accs = [98.0, 92.7, 93.5]
        colors_bar = ["#9b59b6", "#3498db", "#2ecc71"]
        bars = ax.bar(models_names, accs, color=colors_bar, alpha=0.85, width=0.5)
        for bar, val in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f"{val}%", ha="center", color="white", fontweight="bold")
        ax.set_ylim(88, 102)
        ax.set_ylabel("Accuracy (%)", color="white")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#2d2d4e")
        ax.set_title("Accuracy par modèle", color="white", fontweight="bold")
        fig_acc.tight_layout()
        st.pyplot(fig_acc, use_container_width=True)
        plt.close(fig_acc)

    with col_b:
        st.markdown("#### Avantages / Inconvénients")
        st.markdown("""
| Modèle | ✅ Avantages | ❌ Inconvénients |
|--------|-------------|-----------------|
| **ViT** | Très haute précision (~98%), pré-entraîné | Lourd, nécessite torch + transformers, lent |
| **CNN 32px** | Ultra-léger, rapide, TF natif | Résolution basse (32px), moins précis |
| **CNN 128px** | Bon compromis, résolution acceptable | Plus de RAM, plus lent que Modèle 2 |
        """)

    st.markdown("---")
    st.markdown("### 🎯 Quand utiliser quel modèle ?")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
<div class="card">
<h4 style="color:#9b59b6">🤖 Modèle 1 — ViT</h4>
<ul>
<li>Tu veux la meilleure précision</li>
<li>Tu as une bonne machine (GPU recommandé)</li>
<li>Pas de contrainte de vitesse</li>
</ul>
</div>
""", unsafe_allow_html=True)

    with col2:
        st.markdown("""
<div class="card">
<h4 style="color:#3498db">⚡ Modèle 2 — CNN 32px</h4>
<ul>
<li>Déploiement rapide sur CPU</li>
<li>App légère / ressources limitées</li>
<li>Prototype ou démonstration</li>
</ul>
</div>
""", unsafe_allow_html=True)

    with col3:
        st.markdown("""
<div class="card">
<h4 style="color:#2ecc71">🎯 Modèle 3 — CNN 128px</h4>
<ul>
<li>Meilleur rapport performance/coût</li>
<li>Images avec plus de détails</li>
<li>Usage production recommandé</li>
</ul>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# TAB 3 — DOCUMENTATION
# ══════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 📖 Documentation & Guide d'utilisation")

    st.markdown("""
## 🚀 Installation

```bash
# 1. Installer les dépendances
pip install streamlit tensorflow pillow matplotlib scipy pandas numpy

# Pour le Modèle 1 (ViT) uniquement :
pip install transformers torch torchvision

# 2. Lancer l'application
streamlit run app.py
```

---

## 📁 Structure attendue du dataset

```
dataset_cifake/
├── train/
│   ├── FAKE/          ← images générées par IA
│   └── REAL/          ← images réelles (CIFAR-10)
└── test/
    ├── FAKE/
    └── REAL/
```

---

## 🤖 Modèle 1 — Vision Transformer (ViT)

**Chargé depuis HuggingFace** : `dima806/ai_vs_real_image_detection`

```python
from transformers import ViTForImageClassification, ViTFeatureExtractor
model = ViTForImageClassification.from_pretrained("dima806/ai_vs_real_image_detection")
```

- Ne nécessite **pas** de fichier local sauvegardé
- Se télécharge automatiquement au premier lancement (~330MB)

---

## 🔵 Modèle 2 — CNN 32×32

**Architecture** :
```
Rescaling(1/255) → Conv2D(32, 3, relu) → MaxPool
→ Flatten → Dense(64, relu) → Dense(1, sigmoid)
```

**Fichier requis** : `my_model.keras` (sauvegardé dans le notebook)

```python
model.save('my_model.keras')
```

---

## 🟢 Modèle 3 — CNN 128×128

**Architecture** :
```
Conv2D(32, 5, relu) → Conv2D(32, 5, relu) → MaxPool → Dropout(0.25)
→ Flatten → Dense(256, relu) → Dropout(0.5) → Dense(2, softmax)
```

**Fichier requis** : `model_casia_AI_image_predictor_cnn.h5`

```python
model.save('model_casia_AI_image_predictor_cnn.h5')
```

---

## ⚠️ Erreurs courantes

| Erreur | Solution |
|--------|----------|
| `FileNotFoundError: model.keras` | Vérifier le chemin dans la sidebar |
| `ModuleNotFoundError: transformers` | `pip install transformers torch` |
| `ModuleNotFoundError: tensorflow` | `pip install tensorflow` |
| `scipy` manquant | `pip install scipy` |
| Image trop grande / lente | Redimensionner avant upload |

---

## 📊 Dataset CIFAKE

- **Source** : [Kaggle — CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)
- **60 000** images réelles (CIFAR-10)
- **60 000** images synthétiques (Stable Diffusion v1-4)
- Format : JPG, 32×32 pixels
    """)

    st.markdown("---")
    st.markdown("### 🔧 requirements.txt")
    st.code("""streamlit>=1.32.0
tensorflow>=2.13.0
torch>=2.0.0
transformers>=4.38.0
pillow>=10.0.0
numpy>=1.24.0
matplotlib>=3.7.0
scipy>=1.10.0
pandas>=2.0.0
scikit-learn>=1.3.0
""", language="text")

    buf = io.BytesIO()
    buf.write(b"streamlit>=1.32.0\ntensorflow>=2.13.0\ntorch>=2.0.0\ntransformers>=4.38.0\npillow>=10.0.0\nnumpy>=1.24.0\nmatplotlib>=3.7.0\nscipy>=1.10.0\npandas>=2.0.0\nscikit-learn>=1.3.0\n")
    st.download_button(
        "⬇️ Télécharger requirements.txt",
        data=buf.getvalue(),
        file_name="requirements.txt",
        mime="text/plain",
    )