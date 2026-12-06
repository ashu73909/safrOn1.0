# Model setup

Place the GGUF files in this directory before starting safrOn1.0. Docker mounts the directory at `/app/models`. The local files and the following revision-pinned Hugging Face artifacts have matching SHA-256 values. This identifies byte-equivalent replacement files. It leaves the original download location unverified.

| Local filename | Verified architecture and format | Upstream and replacement sources |
| --- | --- | --- |
| `model.gguf` | Qwen3 1.7B, `qwen3`, Q4_K_M. The GGUF reports a 40,960-token training context. safrOn1.0 uses a 4,096-token physical context by default. | [Official Qwen model](https://huggingface.co/Qwen/Qwen3-1.7B) · [ggml-org Q4_K_M artifact](https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF/blob/daeb8e2d528a760970442092f6bf1e55c3b659eb/Qwen3-1.7B-Q4_K_M.gguf) |
| `embedding-model.gguf` | all-MiniLM-L6-v2, `bert`, Q4_K_M, 384-dimensional mean pooling. The embedding context is 512 tokens. | [Official Sentence Transformers model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [Second State Q4_K_M artifact](https://huggingface.co/second-state/All-MiniLM-L6-v2-Embedding-GGUF/blob/544f204f2eaa2d71361ffc74d6df7170285b286a/all-MiniLM-L6-v2-Q4_K_M.gguf) |

Both base model cards and the GGUF repositories identify the model license as Apache-2.0. Refer to the source repositories for model terms and attribution. The application code has its own [MIT license](../LICENSE).

For a fresh setup, download the linked Q4_K_M file from each artifact page and save it under the corresponding local filename above. Verify both files before startup. Existing installations with matching digests can use their current copies.

~~~powershell
Get-FileHash -Algorithm SHA256 -LiteralPath 'models/model.gguf','models/embedding-model.gguf'
~~~

| File | Expected SHA-256 |
| --- | --- |
| `model.gguf` | `d2387ca2dbfee2ffabce7120d3770dadca0b293052bc2f0e138fdc940d9bc7b5` |
| `embedding-model.gguf` | `2ec4cee28a27a9c973d5f5230930d6ef6e52694bd2bc71be26a9bef5b1d755e6` |

The verified runtime is llama-cpp-python 0.3.35 on CPU. An alternative chat GGUF should provide a usable chat template. An alternative embedding GGUF must support llama.cpp embedding inference. Set `SAFRON_MODEL_FILENAME` or `SAFRON_EMBEDDING_MODEL_FILENAME` to use a different filename. After an embedding model change, restart the application to backfill compatible vectors. Model identity and load status appear in System Diagnostics.
