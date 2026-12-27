"""Avaliação: métricas, custo assimétrico, varredura de limiar e robustez à luz."""

from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_auc_score

from src.data import ROOT, variantes_iluminacao
from src.model import probabilidade_contaminacao

LIMIAR = 0.40
PESO_FN = 3  # errar uma folha contaminada custa 3x um falso alarme


def probabilidades(modelo: torch.nn.Module, loader, device: str = "cpu",
                   pos_weight: int = PESO_FN) -> tuple[np.ndarray, np.ndarray]:
    modelo.eval()
    probs, alvos = [], []
    with torch.no_grad():
        for x, y in loader:
            p = probabilidade_contaminacao(modelo(x.to(device)), pos_weight).cpu().numpy()
            probs.append(p)
            alvos.append(y.numpy())
    return np.concatenate(probs), np.concatenate(alvos)


def metricas(y: np.ndarray, p: np.ndarray, limiar: float = LIMIAR) -> dict:
    yhat = (p > limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    esp = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "limiar": limiar,
        "acuracia": round((tp + tn) / len(y), 4),
        "precisao": round(prec, 4),
        "recall": round(rec, 4),
        "especificidade": round(esp, 4),
        "f1": round(f1, 4),
        "auc": round(roc_auc_score(y, p), 4),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "custo_assimetrico": int(PESO_FN * fn + fp),
    }


def varredura_limiares(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    linhas = [metricas(y, p, t) for t in np.arange(0.20, 0.81, 0.05)]
    return pd.DataFrame(linhas)


def teste_iluminacao(
    modelo: torch.nn.Module,
    df_teste: pd.DataFrame,
    transform: Callable,
    device: str = "cpu",
    max_imagens: int = 300,
) -> dict[str, dict]:
    """Avalia o mesmo conjunto sob 5 condições de luz/cor (sem nova doença)."""
    modelo.eval()
    amostra = df_teste.sample(n=min(max_imagens, len(df_teste)), random_state=0)
    resultados = {}
    for nome in ["original", "escuro", "claro", "luz_quente", "luz_fria"]:
        probs, alvos = [], []
        with torch.no_grad():
            for _, row in amostra.iterrows():
                img = Image.open(ROOT / row["path"]).convert("RGB")
                variante = variantes_iluminacao(img)[nome]
                p = probabilidade_contaminacao(
                    modelo(transform(variante).unsqueeze(0).to(device)), PESO_FN
                ).item()
                probs.append(p)
                alvos.append(int(row["rotulo"]))
        resultados[nome] = metricas(np.array(alvos), np.array(probs))
    return resultados


def baseline_cor(df_teste: pd.DataFrame, max_imagens: int = 300) -> dict:
    """Heurística ingênua de cor laranja, para comparar com a CNN sob mudança de luz."""
    amostra = df_teste.sample(n=min(max_imagens, len(df_teste)), random_state=0)
    probs, alvos = [], []
    for _, row in amostra.iterrows():
        arr = np.asarray(Image.open(ROOT / row["path"]).convert("RGB"), dtype=np.float32) / 255.0
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        laranja = ((r > g * 1.12) & (r > b * 1.30) & (g > b * 0.95)).mean()
        probs.append(min(1.0, laranja * 8))
        alvos.append(int(row["rotulo"]))
    return metricas(np.array(alvos), np.array(probs))


def metricas_por_origem(
    modelo: torch.nn.Module,
    df_teste: pd.DataFrame,
    transform: Callable,
    device: str = "cpu",
) -> dict[str, dict]:
    """Verifica se o modelo funciona em cada base separadamente (não decorando a origem)."""
    modelo.eval()
    resultados = {}
    for origem, sub in df_teste.groupby("origem"):
        probs, alvos = [], []
        with torch.no_grad():
            for _, row in sub.iterrows():
                img = Image.open(ROOT / row["path"]).convert("RGB")
                p = probabilidade_contaminacao(
                    modelo(transform(img).unsqueeze(0).to(device)), PESO_FN
                ).item()
                probs.append(p)
                alvos.append(int(row["rotulo"]))
        resultados[origem] = metricas(np.array(alvos), np.array(probs))
    return resultados


def salvar_graficos(df_varredura: pd.DataFrame, luz: dict[str, dict], docs: Path) -> None:
    docs.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(df_varredura["limiar"], df_varredura["custo_assimetrico"], marker="o", color="#C23B22")
    ax.axvline(LIMIAR, linestyle="--", color="#333", label=f"limiar adotado = {LIMIAR:.2f}")
    ax.set(xlabel="Limiar de probabilidade", ylabel="Custo = 3·FN + FP", title="Custo assimétrico por limiar (teste)")
    ax.grid(alpha=0.3); ax.legend(); fig.tight_layout()
    fig.savefig(docs / "custo_limiar.png", dpi=130); plt.close(fig)

    nomes = list(luz.keys())
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(nomes))
    rec = [luz[n]["recall"] for n in nomes]
    acc = [luz[n]["acuracia"] for n in nomes]
    ax.bar(x - 0.19, rec, 0.36, label="Recall (ferrugem)", color="#C23B22")
    ax.bar(x + 0.19, acc, 0.36, label="Acurácia", color="#2E7D32")
    ax.set_xticks(x, nomes, rotation=20); ax.set_ylim(0, 1.05)
    ax.set(title="Robustez à iluminação (mesmo conjunto de teste)", ylabel="Taxa")
    ax.grid(axis="y", alpha=0.3); ax.legend(); fig.tight_layout()
    fig.savefig(docs / "robustez_iluminacao.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    """Reavalia o checkpoint salvo e registra métricas por origem da base."""
    import json
    from torch.utils.data import DataLoader

    from src.data import FolhasDataset, carregar_manifest, transform_avaliacao
    from src.model import CNNFerrugem

    ckpt = torch.load(ROOT / "models" / "cnn_ferrugem.pt", map_location="cpu", weights_only=False)
    modelo = CNNFerrugem()
    modelo.load_state_dict(ckpt["state_dict"])
    modelo.eval()
    df = carregar_manifest()
    teste_df = df[df.split == "test"]
    loader = DataLoader(FolhasDataset(teste_df, transform_avaliacao()), batch_size=32)
    p, y = probabilidades(modelo, loader)
    por_origem = metricas_por_origem(modelo, teste_df, transform_avaliacao())

    rel_path = ROOT / "docs" / "relatorio.json"
    rel = json.loads(rel_path.read_text())
    rel["por_origem"] = por_origem
    rel_path.write_text(json.dumps(rel, indent=2, ensure_ascii=False))
    print("=== POR ORIGEM (teste) ===")
    for k, v in por_origem.items():
        print(f"  {k:8s} acc={v['acuracia']:.3f} recall={v['recall']:.3f} "
              f"prec={v['precisao']:.3f} custo={v['custo_assimetrico']} FN={v['FN']} FP={v['FP']}")
