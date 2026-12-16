# gemma-litert-converter

Workflow do GitHub Actions que converte o Gemma 4 E4B QAT (`google/gemma-4-E4B-it-qat-q4_0-unquantized`) para o formato `.litertlm` do LiteRT-LM, com quantização int4 em blocos de 32 (`dynamic_wi4b32_afp32`), usando o `litert-torch export_hf`.

O arquivo convertido é publicado na aba Releases. Se vier em partes, junte em ordem (parte0, parte1, ...).

O modelo segue a licença do Gemma 4 (Apache 2.0).
