"""Training text for the Medusa heads: WikiText-2 and MIT-licensed Python code.

See docs/medusa_v1.md (decision D2). Every loader returns (training docs, validation docs).
"""

import re
import zlib

import torch

BLOCK_LENGTH = 256
MAX_DOC_TOKENS = 2048  # so a few very long files don't take all the space


def download_parquet(repo, filename, columns, filters=None):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo, filename, repo_type="dataset")
    return pq.read_table(path, columns=columns, filters=filters).to_pylist()


def clean_wikitext(text):
    """Undo WikiText's spacing, e.g. 'a well @-@ known man , he' -> 'a well-known man, he'."""
    text = re.sub(r" @([-,.])@ ", r"\1", text)
    text = re.sub(r" ([.,;:!?%)\]]|'s|n't)", r"\1", text)
    text = re.sub(r"([(\[]) ", r"\1", text)
    return re.sub(r'" (.*?) "', r'"\1"', text)


def wikitext_articles(lines):
    """Group WikiText lines into articles. A new one starts at a title like ' = Title = '."""
    articles = [[]]
    for line in lines:
        if re.match(r" = [^=]+ = \n", line):
            articles.append([])
        elif line.strip() and not line.startswith(" = "):
            articles[-1].append(clean_wikitext(line.strip()))
    return ["\n\n".join(a) for a in articles if a]


def load_text():
    def articles(split):
        rows = download_parquet("Salesforce/wikitext",
                                f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet", ["text"])
        return wikitext_articles(row["text"] for row in rows)
    return articles("train"), articles("validation")


def split_code(rows):
    """Drop Fibonacci files, then keep about 1 repository in 20 for validation."""
    train, validation = [], []
    for row in rows:
        if "fibonacci" in row["content"].lower():
            continue
        is_validation = zlib.crc32(row["repo_name"].encode()) % 20 == 0
        (validation if is_validation else train).append(row["content"])
    return train, validation


def load_code():
    import pyarrow.compute as pc

    # The file has no language column, so Python files are found by their extension.
    python_mit = (pc.field("license") == "mit") & pc.ends_with(pc.field("path"), ".py")
    rows = download_parquet("codeparrot/github-code", "data/train-00000-of-01126.parquet",
                            ["content", "repo_name"], filters=python_mit)
    return split_code(rows)


def make_blocks(docs, tokenizer, num_blocks):
    """Join the docs, separated by EOS, and cut them into blocks: [num_blocks, BLOCK_LENGTH]."""
    needed = num_blocks * BLOCK_LENGTH
    ids = []
    for doc in docs:
        ids += tokenizer(doc)["input_ids"][:MAX_DOC_TOKENS] + [tokenizer.eos_token_id]
        if len(ids) >= needed:
            return torch.tensor(ids[:needed]).view(num_blocks, BLOCK_LENGTH)
    raise ValueError(f"not enough text: {len(ids)} tokens, but {needed} are needed")
