"""Interface web: detecta ferrugem em folhas de café a partir de uma foto."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import streamlit as st
import torch
from PIL import Image

from src.data import ROOT, TAMANHO, variantes_iluminacao
from src.model import CNNFerrugem

MODELO_PATH = ROOT / "models" / "cnn_ferrugem.pt"
RELATORIO = ROOT / "docs" / "relatorio.json"
LIMIAR = 0.40
PESO_FN = 3

st.set_page_config(page_title="Ferrugem do Café — Detector", page_icon="🍃", layout="wide")


@st.cache_resource
def carregar_modelo():
    ckpt = torch.load(MODELO_PATH, map_location="cpu", weights_only=False)
    modelo = CNNFerrugem()
    modelo.load_state_dict(ckpt["state_dict"])
    modelo.eval()
    return modelo, ckpt.get("limiar", LIMIAR), ckpt.get("relatorio", {})


@st.cache_data
def carregar_relatorio():
    return json.loads(RELATORIO.read_text()) if RELATORIO.exists() else {}


def prever(modelo, img: Image.Image) -> float:
    x = torch.from_numpy(np.array(img.convert("RGB").resize((TAMANHO, TAMANHO))).transpose(2, 0, 1))
    with torch.no_grad():
        return float(torch.sigmoid(modelo(x.unsqueeze(0).float() / 255.0)).item())


def visualizar_norma(modelo, img: Image.Image) -> Image.Image:
    """Mostra o que a camada de normalização enxerga: cor sem ganho de luz + textura local."""
    x = torch.from_numpy(np.array(img.convert("RGB").resize((TAMANHO, TAMANHO))).transpose(2, 0, 1))
    with torch.no_grad():
        norm = modelo.norm(x.unsqueeze(0).float() / 255.0)[0]
    rgb = (norm[:3].permute(1, 2, 0).clamp(0, 1) * 255).to(torch.uint8).numpy()
    tex = norm[3].clamp(-0.25, 0.25)
    tex = (((tex + 0.25) / 0.5) * 255).to(torch.uint8).numpy()
    return Image.fromarray(rgb), Image.fromarray(tex)


modelo, limiar, _ = carregar_modelo()
relatorio = carregar_relatorio()

st.title("🍃 Detector de Ferrugem em Folhas de Café")
st.caption(
    "CNN binária treinada com dados públicos (RoCoLe + BRACOL). "
    f"Regra: **>{limiar*100:.0f}% de chance de contaminação → contaminada**; "
    f"erro por deixar passar ferrugem pesa **{PESO_FN}×** mais que um falso alarme."
)

col_envio, col_resultado = st.columns([1, 1.15], gap="large")

with col_envio:
    st.subheader("Envie uma foto da folha")
    arquivo = st.file_uploader("Imagem JPG, PNG ou WebP", type=["jpg", "jpeg", "png", "webp"])
    if arquivo is None:
        st.info("Envie uma foto para receber a classificação e o teste de robustez à iluminação.")
    else:
        img = Image.open(arquivo).convert("RGB")
        st.image(img, caption=f"Foto enviada ({img.width}×{img.height})", width="stretch")

with col_resultado:
    st.subheader("Resultado")
    if arquivo is None:
        st.empty()
    else:
        proba = prever(modelo, img)
        contaminada = proba > limiar
        if contaminada:
            st.error(f"## ⚠️ Contaminada — {proba*100:.1f}% de chance de ferrugem")
            st.write(
                "A probabilidade passou do limiar de 40%. Como omitir uma folha doente "
                "custa 3× mais caro que um falso alarme, o modelo recomenda **tratar/isolhar** "
                "e confirmar com um agrônomo antes de agir."
            )
        else:
            st.success(f"## ✅ Saudável — {(1-proba)*100:.1f}% de confiança")
            st.write(
                f"Probabilidade de ferrugem: **{proba*100:.1f}%**, abaixo do limiar de 40%. "
                "Ainda assim, observe a folha e reavalie se aparecerem manchas alaranjadas."
            )
        st.progress(proba, text=f"Probabilidade de contaminação: {proba*100:.1f}%")

        st.markdown("**Teste de iluminação na mesma foto** — a doença não muda, só a luz:")
        variantes = variantes_iluminacao(img)
        cols = st.columns(5)
        for (nome, variante), cc in zip(variantes.items(), cols):
            p = prever(modelo, variante)
            cc.metric(nome, f"{p*100:.0f}%", delta="contaminada" if p > limiar else "saudável")

        rgb_norm, textura = visualizar_norma(modelo, img)
        c1, c2 = st.columns(2)
        c1.image(rgb_norm, caption="Cor sem ganho global de luz", width="stretch")
        c2.image(textura, caption="Textura local (destaca pústulas, ignora sombra)", width="stretch")

st.divider()
st.subheader("Evidência do treinamento")
if relatorio:
    t = relatorio["teste"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Recall (ferrugem detectada)", f"{t['recall']*100:.1f}%")
    m2.metric("Acurácia", f"{t['acuracia']*100:.1f}%")
    m3.metric("AUC", f"{t['auc']:.3f}")
    m4.metric("Custo 3·FN + FP", t["custo_assimetrico"])
    g1, g2, g3 = st.columns(3)
    g1.image(ROOT / "docs" / "curva_treino.png", caption="Treino com peso 3×", width="stretch")
    g2.image(ROOT / "docs" / "custo_limiar.png", caption="Custo por limiar", width="stretch")
    g3.image(ROOT / "docs" / "robustez_iluminacao.png", caption="Robustez à iluminação", width="stretch")
    with st.expander("Detalhes do conjunto de teste e da robustez à luz"):
        st.json({"teste": t, "robustez_iluminacao": relatorio["robustez_iluminacao"],
                 "baseline_cor": relatorio["baseline_cor"]})
else:
    st.warning("Execute `python -m src.train` para gerar o relatório e os gráficos.")

st.caption("Ferramenta de apoio à decisão; não substitui diagnóstico agronômico em campo.")
