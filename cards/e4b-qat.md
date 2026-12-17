---
license: apache-2.0
base_model: google/gemma-4-E4B-it-qat-q4_0-unquantized
library_name: litert-lm
pipeline_tag: text-generation
tags:
  - gemma4
  - litert-lm
  - qat
  - on-device
  - android
language:
  - pt
  - en
---

# Gemma 4 E4B QAT (int4) — LiteRT-LM

Versão do **Gemma 4 E4B** convertida para o formato **`.litertlm`** (LiteRT-LM), a partir dos pesos de **treino com consciência de quantização (QAT)** publicados pelo Google em [`google/gemma-4-E4B-it-qat-q4_0-unquantized`](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-unquantized).

O modelo foi treinado pelo Google já pensando na compressão em 4 bits (blocos de 32). Nesta conversão, o modelo de texto foi comprimido exatamente desse jeito (`dynamic_wi4b32_afp32`), o que preserva melhor a qualidade do que a compressão feita depois do treino.

- **Arquivo:** `gemma-4-E4B-it-qat-int4.litertlm` (~4,7 GB)
- **Conversor:** `litert-torch export_hf` (nightly, dezembro de 2026), com `--externalize_embedder`
- **Visão e áudio:** incluídos (int8), carregados só quando usados
- **MTP:** este arquivo **não** inclui o rascunhador MTP

## Medições (Lenovo Legion Y70, Snapdragon 8+ Gen 1, GPU)

| Modelo | 1ª palavra | Geração |
|---|---|---|
| Gemma 4 E4B oficial (litert-community) | 0,8 s | 13,4 tok/s |
| **Gemma 4 E4B QAT (este)** | 0,8 s | 11,2 tok/s |

Memória do app com o modelo carregado: praticamente igual à do arquivo oficial (~1,6 GB, só texto). Em testes de narrativa em português (história dos Três Porquinhos), a versão QAT manteve a estrutura e os papéis corretos com menos palavras deformadas.

## Uso

Funciona em qualquer app que use LiteRT-LM (por exemplo, o **Suriem AI**), na GPU ou na CPU.

## Licença e origem

Derivado do Gemma 4 do Google DeepMind, distribuído sob a licença **Apache 2.0**. Esta é uma conversão independente feita pela Suriem Apps e não é um produto oficial do Google.
