# BabyLM + MultiBLiMP: Romanian vs English

A small character-level GPT, trained on the same number of words (~1M) in Romanian and in English,
then tested on grammatical agreement with MultiBLiMP. Chance = 50%.

1. Romanian only: accept the conditions at https://huggingface.co/datasets/BabyLM-community/babylm-ron
   and run `uvx hf auth login`.
2. Data: `uv run --with huggingface_hub --with pyarrow python babylm/get_data.py`
3. Train and test: `uv run python babylm/train_eval.py --lang eng --steps 5000`, then with `--lang ron`
4. Plots: `uv run python babylm/plots.py` (saved in `babylm/results/`)
