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

# Gemma 4 E4B QAT (int4) — LiteRT-LM (sem rascunhador MTP)

> **Aviso (17/dez/2026):** apesar do "mtp" no nome, este arquivo **não traz o rascunhador MTP**. O conversor atual (litert-torch nightly) exporta só a parte que confere os palpites (`verify`), sem o rascunhador (`tf_lite_mtp_drafter`). Na prática ele funciona **igual à versão sem MTP**: se o app tentar ligar o MTP, não consegue e segue sem ele, sem ganho de velocidade. Estamos tentando incluir o rascunhador; esta página será atualizada se der certo.

Versão do **Gemma 4 E4B** convertida para **`.litertlm`** (LiteRT-LM) a partir dos pesos de **treino com consciência de quantização (QAT)** do Google ([`google/gemma-4-E4B-it-qat-q4_0-unquantized`](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-unquantized)).

- **Arquivo:** `gemma-4-E4B-it-qat-int4-mtp.litertlm` (4.736.303.104 bytes, ~4,7 GB)
- **Compressão do modelo de texto:** int4 em blocos de 32 (`dynamic_wi4b32_afp32`), a mesma usada no treino QAT
- **MTP:** **não funciona** neste arquivo (rascunhador ausente; veja o aviso acima)
- **Observação técnica:** convertido com `--use_sdpa_composite=False` (sem a peça de atenção otimizada para GPU); pode ser um pouco mais lento na GPU que um arquivo oficial.
- **Visão e áudio:** incluídos (int8), carregados só quando usados

## Uso

Funciona em apps que usam LiteRT-LM (por exemplo, o **Suriem AI**), na GPU ou na CPU. Use com o MTP desligado.

## Licença e origem

Derivado do Gemma 4 do Google DeepMind, sob a licença **Apache 2.0**. Conversão independente feita pela Suriem Apps; não é um produto oficial do Google.
