# Detector de Ferrugem em Folhas de Café

Interface web em Streamlit que classifica uma foto de folha de café como **saudável** ou **contaminada por ferrugem** (*Hemileia vastatrix*), com CNN treinada em imagens públicas de campo.

Repositório: https://github.com/agnor616/detector-ferrugem-cafe

## Regra de decisão e custo do erro

- **Limiar fixo: > 40% de probabilidade de contaminação → classifica como contaminada.**
- **Peso assimétrico 3×:** na perda `BCEWithLogitsLoss(pos_weight=3)`, errar uma folha contaminada (deixar passar ferrugem, **falso negativo**) custa 3 vezes mais que dar um falso alarme (falso positivo). O modelo é treinado e selecionado para minimizar `custo = 3·FN + FP`, não apenas para maximizar acurácia.

| Erro | Custo |
|---|---|
| Falso negativo (folha doente dita saudável) | **3** |
| Falso positivo (folha saudável dita contaminada) | **1** |

## De onde vêm os dados

Duas bases públicas de folhas de café fotografadas em condições reais de campo, com iluminação variável, obtidas no Hugging Face:

| Base | Origem | Saudáveis | Ferrugem | Descartadas (outras doenças) |
|---|---|---|---|---|
| **RoCoLe** (Robusta, Equador) | `InriaXagriscienceFM/rocole_robusta_coffee_leaf_kaggle_classification` (Mendeley / Kaggle, licença MIT) | 791 | 602 | 167 ácaro-rajado |
| **BRACOL** (Arábica, Brasil) | `InriaXagriscienceFM/bracol_brazilian_arabica_coffee_leaf_ima_classification` (Mendeley) | 142 | 465 | 794 outras doenças |

Total binário: **2.000 imagens** (933 saudáveis, 1.067 com ferrugem). As classes de outras doenças são descartadas para não ensinar ao modelo que "qualquer mancha é ferrugem". Antes do split, `src/data.py` remove **55 quase-duplicatas** por hash perceptual (`dhash`), evitando vazamento entre treino e teste: **1.945 imagens únicas**, divididas de forma estratificada por origem e rótulo em 70% treino / 15% validação / 15% teste.

> Os arquivos brutos e as imagens não são versionados (ver `.gitignore`). Para reproduzir do zero:
>
> ```bash
> mkdir -p data/raw data/images/healthy data/images/rust
> curl -L -o data/raw/rocole.parquet "https://huggingface.co/datasets/InriaXagriscienceFM/rocole_robusta_coffee_leaf_kaggle_classification/resolve/main/data/train-00000-of-00001.parquet"
> curl -L -o data/raw/bracol.parquet "https://huggingface.co/datasets/InriaXagriscienceFM/bracol_brazilian_arabica_coffee_leaf_ima_classification/resolve/main/data/train-00000-of-00001.parquet"
> ```
>
> Em seguida extraia, de cada parquet, as linhas com `label == 0` (`healthy`) e `label == 2` (`rust`) para `data/images/healthy/` e `data/images/rust/`.

## Como a CNN separa doença de iluminação

Mancha de ferrugem é **laranja, localizada e texturizada** (pústulas); luz ruim altera o **brilho global de forma suave**. A arquitetura (`src/model.py`) ataca isso em duas frentes:

1. **Camada `IlluminationNorm`:** divide o RGB pela luminância média da imagem (remove ganho de exposição preservando a razão entre canais) e acrescenta um **canal de textura local** (`L − média local 9×9`), que realça pústulas pontuais e ignora sombras suaves.
2. **Aumentos de treino** (`aumentos_treino`): rotação, recorte, flip e `ColorJitter` forte de brilho/contraste/saturação/matiz — forçando a rede a depender de textura e cromaticidade relativa, não da cor absoluta.

Durante os testes, **o mesmo conjunto de imagens** é reavaliado sob 5 condições sintéticas (`original`, `escuro`, `claro`, `luz_quente`, `luz_fria`) e comparado a uma heurística ingênua de cor laranja. A interface também roda essas 5 variantes na foto enviada, mostrando se a decisão se mantém quando a luz muda.

## Instalação e execução

```bash
python3 -m venv ~/.venvs/ml
~/.venvs/ml/bin/pip install -r requirements.txt
~/.venvs/ml/bin/python -m src.data     # gera data/processed/manifest.csv (dedup + split)
~/.venvs/ml/bin/python -m src.train    # treina e salva models/cnn_ferrugem.pt + docs/
~/.venvs/ml/bin/streamlit run app.py
```

Abra `http://localhost:8501`, envie uma foto JPG/PNG/WebP de uma folha de café e veja a probabilidade de contaminação, o teste de iluminação e a visualização do que a camada de normalização enxergou. O modelo treinado (`models/cnn_ferrugem.pt`) já está versionado, então o app funciona sem retreinar.

## Estrutura

| Arquivo | Função |
|---|---|
| `src/data.py` | Deduplicação por `dhash`, split estratificado, aumentos e variantes de iluminação |
| `src/model.py` | `IlluminationNorm` + ResNet18 pré-treinada (ImageNet) adaptada para 4 canais |
| `src/train.py` | Treino com `pos_weight=3`, seleção por custo `3·FN + FP`, relatório e gráficos |
| `src/evaluate.py` | Métricas, varredura de limiares, teste de iluminação e baseline de cor |
| `app.py` | Interface web Streamlit para envio de foto e classificação |
| `models/cnn_ferrugem.pt` | Pesos treinados + metadados (limiar 0.40, pos_weight 3) |
| `docs/relatorio.json` | Resultados completos de teste e robustez |
| `docs/*.png` | Gráficos de curva de treino, custo por limiar e robustez à luz |

## Resultados no conjunto de teste (nunca usado no treino nem na escolha do modelo)

O modelo foi treinado por 8 épocas e selecionado pelo menor custo `3·FN + FP` na validação. O conjunto de teste (293 imagens) foi usado apenas uma vez, ao final.

| Métrica | Valor |
|---|---|
| Épocas treinadas | 8 |
| Limiar de decisão | > 0.40 |
| Peso do falso negativo | 3× |
| Imagens de teste | 293 |
| Acurácia | 95,9% |
| Precisão | 96,8% |
| Recall (ferrugem detectada) | 95,5% |
| Especificidade (saudável detectado) | 96,3% |
| F1 | 96,2% |
| AUC | 0,986 |
| Verdadeiros positivos (TP) | 150 |
| Verdadeiros negativos (TN) | 131 |
| Falsos positivos (FP) | 5 |
| Falsos negativos (FN) | 7 |
| Custo `3·FN + FP` | 26 |

Desempenho por base de origem (sem vazamento entre elas):

| Origem | Acurácia | Recall | Precisão | Custo | FN | FP |
|---|---|---|---|---|---|---|
| BRACOL (Arábica, Brasil) | 100,0% | 100,0% | 100,0% | 0 | 0 | 0 |
| RoCoLe (Robusta, Equador) | 94,0% | 91,9% | 94,1% | 26 | 7 | 5 |

Robustez à iluminação (mesmo conjunto de teste sob 5 condições de luz):

| Condição | Acurácia | Recall | Custo |
|---|---|---|---|
| Original | 95,9% | 95,5% | 26 |
| Escuro | 96,3% | 95,5% | 25 |
| Claro | 94,9% | 94,9% | 31 |
| Luz quente | 93,9% | 94,9% | 34 |
| Luz fria | 88,0% | 77,7% | 105 |

Comparação com heurística ingênua de cor laranja: acurácia 44,7%, recall 18,5%.

*Valores exatos e a varredura de limiares estão em `docs/relatorio.json`.*

## Prints

![Curva de treino e custo](docs/curva_treino.png)

![Custo por limiar](docs/custo_limiar.png)

![Robustez à iluminação](docs/robustez_iluminacao.png)

> Ferramenta de apoio à decisão: não substitui inspeção e diagnóstico agronômico em campo.
