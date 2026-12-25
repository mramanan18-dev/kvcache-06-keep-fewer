# edgelayer-k6-keep-fewer

Code for the EdgeLayer post **"Keep fewer pages: eviction works, until you ask a second question"** (part 6 of *Long context on a budget*).

The numbers in the post are cited or arithmetic. My own measurements for the whole series come in the last post (K7).

| File | What it does |
|---|---|
| `block_memory.py` | How much memory eviction really frees when the cache is stored in 16-token blocks: random, neighbours together, each head on its own, and packed |
| `make_figures.py` | Draws every figure and table in the post into `figures/` |
| `kvpress_snippet.py` | The KVzip snippet from the post on Qwen3-0.6B, with a small report to ask about |
| `ollama_shift_test.py` | Checks on your own machine that Ollama drops text when the context window is full, and that `truncate: false` and `shift: false` stop it |

## Run it

```bash
pip install numpy matplotlib pillow
python block_memory.py                           # 90% deleted, blocks of 16
python block_memory.py --keep 0.3 --heads 8
python make_figures.py

pip install kvpress                              # a GPU helps
python kvpress_snippet.py

ollama pull qwen3:0.6b                           # with Ollama running
python ollama_shift_test.py
```

On Python 3.13 or newer, kvpress 0.5.5 can't be imported until you run `pip install -U fire`. pip will warn about the version; that's expected.

The figures use the Inter font if it's installed, and DejaVu Sans otherwise.

## Figures and tables

| File | In the post |
|---|---|
| `f1_what_each_keeps.png` | The four rules on the same 40-page notebook (illustration) |
| `f2_snapkv_steps.gif` · `f2_snapkv_steps_still.png` | SnapKV step by step (GIF for web, still for email; made-up scores) |
| `f3_kvzip_steps.png` | How KVzip chooses pages (illustration) |
| `f4_second_question.png` | Accuracy as the cache shrinks, redrawn from KVzip 2025, Figure 2 |
| `f5_blocks.png` | Why deleted tokens don't free memory until they're packed |
| `t1_layer_budget.png` | PyramidKV vs SnapKV by budget (cited from PyramidKV 2024) |
| `t2_second_question.png` | The second-question table (read off KVzip 2025, Figure 2) |
| `t3_compare.png` | How the methods compare |

Licence: MIT for code, CC BY 4.0 for figures and tables.
