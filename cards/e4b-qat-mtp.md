---
license: apache-2.0
base_model: google/gemma-4-E4B-it-qat-q4_0-unquantized
library_name: litert-lm
pipeline_tag: text-generation
tags:
  - gemma4
  - litert-lm
  - qat
  - mtp
  - on-device
  - android
language:
  - pt
  - en
---

# Gemma 4 E4B QAT (int4) + MTP — LiteRT-LM

Versão do **Gemma 4 E4B** convertida para **`.litertlm`** (LiteRT-LM) a partir dos pesos de **treino com consciência de quantização (QAT)** do Google ([`google/gemma-4-E4B-it-qat-q4_0-unquantized`](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-unquantized)), **com o rascunhador MTP** ([`...-assistant`](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant)) incluído para a decodificação especulativa.

- **Arquivo:** `gemma-4-E4B-it-qat-int4-mtp.litertlm` (4.736.303.104 bytes, ~4,7 GB)
- **Compressão do modelo de texto:** int4 em blocos de 32 (`dynamic_wi4b32_afp32`), a mesma usada no treino QAT
- **MTP:** incluído. Ligue o MTP no app para acelerar; com ele desligado, o rascunhador não é carregado.
- **Observação técnica:** convertido com `--use_sdpa_composite=False` (o conversor atual falha na etapa do MTP com o composto de atenção para GPU). Pode ser um pouco mais lento na GPU que um arquivo oficial; compare com e sem MTP.
- **Visão e áudio:** incluídos (int8), carregados só quando usados

## Uso

Funciona em apps que usam LiteRT-LM (por exemplo, o **Suriem AI**), na GPU ou na CPU.

## Licença e origem

Derivado do Gemma 4 do Google DeepMind, sob a licença **Apache 2.0**. Conversão independente feita pela Suriem Apps; não é um produto oficial do Google.
