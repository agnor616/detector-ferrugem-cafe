"""Camada de dados: deduplicação, split estratificado e aumentos de iluminação."""

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = ROOT / "data" / "images"
MANIFEST = ROOT / "data" / "processed" / "manifest.csv"
TAMANHO = 160
SEED = 42

# Rótulo 0 = saudável, 1 = contaminada (ferrugem / Hemileia vastatrix)
CLASSES = {0: "saudável", 1: "contaminada"}


def dhash(caminho: Path, size: int = 16) -> bytes:
    """Hash perceptual simples (diferença de vizinhos) para achar quase-duplicatas."""
    arr = np.asarray(Image.open(caminho).convert("L").resize((size + 1, size)))
    return (arr[:, 1:] > arr[:, :-1]).flatten().tobytes()


def preparar_manifest() -> pd.DataFrame:
    """Varre data/images, remove quase-duplicatas e cria split 70/15/15 estratificado."""
    registros = []
    vistos = set()
    duplicadas = 0
    for caminho in sorted(IMAGES_DIR.rglob("*.jpg")):
        h = dhash(caminho)
        if h in vistos:
            duplicadas += 1
            continue
        vistos.add(h)
        registros.append({
            "path": str(caminho.relative_to(ROOT)),
            "rotulo": 1 if caminho.parent.name == "rust" else 0,
            "origem": caminho.name.split("_")[0],
        })
    df = pd.DataFrame(registros)
    # estratifica por origem + rótulo para não concentrar uma base só no treino
    df["estrato"] = df["origem"] + "_" + df["rotulo"].astype(str)
    df["split"] = ""
    from sklearn.model_selection import train_test_split

    for estrato, idx in df.groupby("estrato").groups.items():
        sub = df.loc[idx]
        treino, resto = train_test_split(sub.index, test_size=0.30, random_state=SEED, shuffle=True)
        val, teste = train_test_split(resto, test_size=0.50, random_state=SEED, shuffle=True)
        df.loc[treino, "split"] = "train"
        df.loc[val, "split"] = "val"
        df.loc[teste, "split"] = "test"
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns="estrato").to_csv(MANIFEST, index=False)
    print(f"[dados] {len(df)} imagens únicas ({duplicadas} quase-duplicatas removidas)")
    print(df.groupby(["split", "rotulo"]).size().to_string())
    return df


def carregar_manifest() -> pd.DataFrame:
    if not MANIFEST.exists():
        return preparar_manifest()
    return pd.read_csv(MANIFEST)


class FolhasDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform: Callable | None = None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        img = Image.open(ROOT / row["path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(row["rotulo"])


def aumentos_treino():
    """Aumentos que simulating luz, cor, rotação e recorte — sem inventar ferrugem."""
    from torchvision import transforms

    return transforms.Compose([
        transforms.Resize((TAMANHO, TAMANHO)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.RandomResizedCrop(TAMANHO, scale=(0.78, 1.0), ratio=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.45, contrast=0.35, saturation=0.30, hue=0.04),
        transforms.ToTensor(),
    ])


def transform_avaliacao():
    from torchvision import transforms

    return transforms.Compose([
        transforms.Resize((TAMANHO, TAMANHO)),
        transforms.ToTensor(),
    ])


def variantes_iluminacao(img: Image.Image) -> dict[str, Image.Image]:
    """Perturbações de luz/cor usadas no teste de robustez (não mudam a doença)."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    def clips(x):
        return Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8))
    return {
        "original": img.convert("RGB"),
        "escuro": clips(arr * 0.50),
        "claro": clips(arr * 1.45),
        "luz_quente": clips(arr * np.array([1.25, 1.02, 0.72], dtype=np.float32)),
        "luz_fria": clips(arr * np.array([0.78, 1.00, 1.28], dtype=np.float32)),
    }
