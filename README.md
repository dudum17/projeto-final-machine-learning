# Geração de imagens de futebol: GAN, difusão e flow matching

**Autores:** Caio Stabile e Eduardo Silva Montandon · Machine Learning · Insper · 2026

Este projeto gera imagens de transmissões de partidas de futebol a partir de ruído e compara três
métodos generativos: uma **GAN** (DCGAN), um **modelo de difusão** (DDPM) e o **flow matching**. A
difusão e o flow matching usam exatamente a mesma rede (uma U-Net), os mesmos dados e o mesmo treino,
para que a comparação entre eles meça o efeito do método.

## Resultado principal

Com o mesmo treinamento (200 épocas cada), o **flow matching com 25 passos atinge a mesma qualidade da
difusão com 1.000 passos e gera cada imagem cerca de 40 vezes mais rápido**.

| Método | Passos | FID ↓ | KID ↓ | Tempo por imagem |
| --- | ---: | ---: | ---: | ---: |
| Flow matching | 10 | 210,0 | 0,185 | 13 ms |
| Flow matching | 25 | 196,1 | 0,172 | 31 ms |
| Flow matching | 50 | 197,0 | 0,173 | 63 ms |
| Difusão | 1.000 | 202,3 | 0,167 | 1.255 ms |

FID e KID foram calculados com 500 imagens geradas contra as 1.128 reais (menor é melhor). Os valores
servem para comparar os modelos deste trabalho entre si, e não com números de artigos. A tabela completa
(1 a 100 passos) está na Etapa 5 do `flow_matching.ipynb` e no `Relatório - Projeto final.pdf`.

## Vídeo

Apresentação do projeto: **[assistir no YouTube](https://youtu.be/EWnU_85_OHg)**.

## Arquivos

| Arquivo | O que é |
| --- | --- |
| `flow_matching.ipynb` | Flow matching completo, em etapas: dados, U-Net, treino, geração, teste de cópia e **a comparação quantitativa com a difusão (Etapa 5)**. |
| `diffusion.ipynb` | Modelo de difusão (DDPM) com a U-Net: treino original de 210 épocas e imagens geradas. |
| `gan.ipynb` | GAN (DCGAN): treino de 30 épocas em CPU e imagens geradas. |
| `Football And Player Detection.v10i.yolov8/` | Conjunto de dados: 1.128 imagens de transmissões da Bundesliga (Roboflow, licença CC BY 4.0). Só as imagens são usadas; as anotações de detecção são ignoradas. |
| `checkpoint_diffusion.pth` | Pesos salvos durante o desenvolvimento do modelo de difusão. |
| `gan_futebol_30_epocas.pth` | Pesos da GAN após 30 épocas. |
| `Relatório - Projeto final.pdf` | Relatório do projeto. |

## Como rodar

Os notebooks foram feitos para o **Google Colab com GPU**.

1. Abra o `flow_matching.ipynb` no Colab (botão "Open in Colab" no topo do notebook).
2. **Ambiente de execução → Alterar o tipo de ambiente de execução → GPU T4.**
3. **Ambiente de execução → Executar tudo.**

O notebook baixa sozinho este repositório (com as imagens) e não depende de nenhum arquivo externo. Numa
GPU T4, a execução completa leva cerca de 40 minutos: uns 11 minutos para treinar o flow matching, outros
11 para treinar a difusão nas mesmas condições e o restante para calcular FID e KID.

Para não perder o treino se o Colab desconectar, mude `USAR_DRIVE = True` na Etapa 3.1: os checkpoints
passam a ser salvos no Google Drive, e o treino continua de onde parou ao rodar o notebook de novo.

## Detalhes técnicos

- **Pré-processamento:** imagens redimensionadas para 64 × 64 pixels, com valores entre −1 e 1.
- **U-Net:** cerca de 5,7 milhões de parâmetros; três níveis de codificador (64 → 32 → 16), gargalo
  8 × 8 com atenção e conexões de atalho.
- **Treino da difusão e do flow matching:** AdamW, taxa de aprendizado 10⁻⁴, lotes de 32 imagens,
  corte do gradiente em 1,0 e média móvel dos pesos (EMA 0,999, com aquecimento).
- **Flow matching:** caminho reto entre foto (t = 0) e ruído (t = 1); a rede prevê a velocidade
  v = ruído − foto, e a geração usa o método de Euler.
- **Difusão:** T = 1.000 etapas, agenda linear de β entre 0,0001 e 0,02; a rede prevê o ruído.
- **Bibliotecas:** PyTorch, torchvision, torchmetrics (FID e KID), matplotlib e pandas.
