"""Treina a CNN de ferrugem com perda assimétrica e valida robustez à iluminação."""

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data import (
    ROOT,
    FolhasDataset,
    aumentos_treino,
    carregar_manifest,
    transform_avaliacao,
)
from src.evaluate import (
    LIMIAR,
    PESO_FN,
    baseline_cor,
    metricas,
    probabilidades,
    salvar_graficos,
    teste_iluminacao,
    varredura_limiares,
)
from src.model import CNNFerrugem

EPOCAS = 10
BATCH = 32
LR = 1e-3
SEED = 42
MODELO_PATH = ROOT / "models" / "cnn_ferrugem.pt"
DOCS = ROOT / "docs"


def treinar(epocas: int = EPOCAS) -> dict:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cpu"
    df = carregar_manifest()

    loaders = {
        "train": DataLoader(FolhasDataset(df[df.split == "train"], aumentos_treino()),
                            batch_size=BATCH, shuffle=True, num_workers=2),
        "val": DataLoader(FolhasDataset(df[df.split == "val"], transform_avaliacao()),
                          batch_size=BATCH, shuffle=False, num_workers=2),
        "test": DataLoader(FolhasDataset(df[df.split == "test"], transform_avaliacao()),
                           batch_size=BATCH, shuffle=False, num_workers=2),
    }

    modelo = CNNFerrugem().to(device)
    perda = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(PESO_FN)]).to(device))
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=LR, weight_decay=1e-4)
    agendador = torch.optim.lr_scheduler.CosineAnnealingLR(otimizador, T_max=epocas)

    historico = []
    melhor_custo = 10**9
    melhor_estado = None
    inicio = time.time()

    for epoca in range(1, epocas + 1):
        modelo.train()
        soma = 0.0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device).float()
            otimizador.zero_grad()
            l = perda(modelo(x), y)
            l.backward()
            otimizador.step()
            soma += l.item() * len(y)
        agendador.step()

        p_val, y_val = probabilidades(modelo, loaders["val"], device)
        m_val = metricas(y_val, p_val)
        historico.append({"epoca": epoca, "loss_treino": round(soma / len(loaders["train"].dataset), 4), **m_val})
        print(f"[época {epoca:02d}/{epocas}] loss={soma / len(loaders['train'].dataset):.4f} "
              f"| val: custo={m_val['custo_assimetrico']} recall={m_val['recall']:.3f} "
              f"acc={m_val['acuracia']:.3f} auc={m_val['auc']:.4f} ({time.time() - inicio:.0f}s)", flush=True)
        if m_val["custo_assimetrico"] < melhor_custo:
            melhor_custo = m_val["custo_assimetrico"]
            melhor_estado = {k: v.cpu().clone() for k, v in modelo.state_dict().items()}

    modelo.load_state_dict(melhor_estado)
    DOCS.mkdir(parents=True, exist_ok=True)
    MODELO_PATH.parent.mkdir(parents=True, exist_ok=True)

    # curva de treino/val
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot([h["epoca"] for h in historico], [h["loss_treino"] for h in historico], marker="o", label="Loss treino")
    ax.plot([h["epoca"] for h in historico], [h["custo_assimetrico"] for h in historico], marker="s", label="Custo val (3·FN + FP)")
    ax.set(xlabel="Época", title="Treinamento com peso 3× para falso negativo")
    ax.grid(alpha=0.3); ax.legend(); fig.tight_layout()
    fig.savefig(DOCS / "curva_treino.png", dpi=130); plt.close(fig)

    # avaliação final no conjunto de teste (nunca usado para escolher modelo/limiar)
    p_teste, y_teste = probabilidades(modelo, loaders["test"], device)
    teste = metricas(y_teste, p_teste)
    varredura = varredura_limiares(y_teste, p_teste)
    luz = teste_iluminacao(modelo, df[df.split == "test"], transform_avaliacao(), device)
    heuristica = baseline_cor(df[df.split == "test"])
    salvar_graficos(varredura, luz, DOCS)

    relatorio = {
        "epocas": epocas,
        "pos_weight": PESO_FN,
        "limiar": LIMIAR,
        "imagens": len(df),
        "split": df.groupby("split").size().to_dict(),
        "historico": historico,
        "teste": teste,
        "varredura_limiares": varredura.to_dict(orient="records"),
        "robustez_iluminacao": luz,
        "baseline_cor": heuristica,
        "tempo_segundos": round(time.time() - inicio, 1),
    }
    (DOCS / "relatorio.json").write_text(json.dumps(relatorio, indent=2, ensure_ascii=False))
    torch.save({"state_dict": modelo.state_dict(), "limiar": LIMIAR, "pos_weight": PESO_FN,
                "tamanho": 160, "relatorio": relatorio}, MODELO_PATH)

    print("\n=== TESTE (limiar 0.40, peso FN 3x) ===")
    print(json.dumps(teste, indent=2))
    print("\n=== ROBUSTEZ À ILUMINAÇÃO ===")
    for k, v in luz.items():
        print(f"  {k:12s} acc={v['acuracia']:.3f} recall={v['recall']:.3f} custo={v['custo_assimetrico']}")
    print(f"  baseline cor: acc={heuristica['acuracia']:.3f} recall={heuristica['recall']:.3f}")
    print(f"\nmodelo salvo em {MODELO_PATH} ({time.time() - inicio:.0f}s)")
    return relatorio


if __name__ == "__main__":
    import sys
    treinar(int(sys.argv[1]) if len(sys.argv) > 1 else EPOCAS)
