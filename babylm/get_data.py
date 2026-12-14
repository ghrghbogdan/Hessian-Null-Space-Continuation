"""
Downloads the data into babylm/data/:
    ron_train.txt, ron_val.txt    the Romanian part of BabyBabelLM
    eng_train.txt, eng_val.txt    BabyLM 2026 Strict-Small, cut to the same number of words
    multiblimp_ron.tsv, multiblimp_eng.tsv

Run: uv run --with huggingface_hub --with pyarrow python babylm/get_data.py
"""
import shutil
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError

DATA = Path(__file__).parent / "data"
RON = "BabyLM-community/babylm-ron"
ENG = "BabyLM-community/BabyLM-2026-Strict-Small"
ENG_FILES = ["bnc_spoken", "childes", "gutenberg", "open_subtitles", "simple_wiki", "switchboard"]
RON_WORDS = 972_105      # size of the Romanian part, from its public dataset card


def download(repo, file):
    return hf_hub_download(repo, file, repo_type="dataset")


def count_words(lines):
    return sum(len(line.split()) for line in lines)


def take_words(lines, n_words):
    """The first lines that add up to n_words words."""
    out, total = [], 0
    for line in lines:
        if total >= n_words:
            break
        out.append(line)
        total += len(line.split())
    return out


def save(lang, lines):
    """Every 20th block of 50 lines goes to validation (5%)."""
    train, val = [], []
    for i in range(0, len(lines), 50):
        (val if i // 50 % 20 == 19 else train).extend(lines[i:i + 50])
    for name, part in [("train", train), ("val", val)]:
        path = DATA / f"{lang}_{name}.txt"
        path.write_text("\n".join(part) + "\n", encoding="utf-8")
        print(f"{path.name}: {count_words(part):,} words, {path.stat().st_size / 1e6:.1f} MB")


def get_romanian():
    """The corpus mixes the old ş/ţ with ș/ț; MultiBLiMP uses only ș/ț, so we convert them."""
    fix = str.maketrans("şţŞŢ", "șțȘȚ")
    table = pq.read_table(download(RON, "data/train-00000-of-00001.parquet"), columns=["text"])
    return [line for text in table["text"].to_pylist() for line in text.translate(fix).splitlines() if line.strip()]


def get_english(n_words):
    """The same fraction of every source, to keep the original mix."""
    sources = [[line for line in Path(download(ENG, f"{f}.train.txt")).read_text(encoding="utf-8").splitlines()
                if line.strip()] for f in ENG_FILES]
    fraction = n_words / sum(count_words(s) for s in sources)
    return [line for s in sources for line in take_words(s, fraction * count_words(s))]


def main():
    DATA.mkdir(exist_ok=True)
    for lang in ["ron", "eng"]:
        shutil.copy(download("jumelet/multiblimp", f"{lang}/data.tsv"), DATA / f"multiblimp_{lang}.tsv")
    try:
        romanian = get_romanian()
    except GatedRepoError:
        save("eng", get_english(RON_WORDS))
        sys.exit(f"\nRomanian was NOT downloaded: accept the conditions at https://huggingface.co/datasets/{RON}, "
                 f"then run 'uvx hf auth login' and this script again.\n"
                 f"English is already cut to {RON_WORDS:,} words, the size of the Romanian part.")
    save("ron", romanian)
    save("eng", get_english(count_words(romanian)))


if __name__ == "__main__":
    main()
