"""Score (question, chunk) pairs with a cross-encoder, for reranking.

The embedder turns the question and each chunk into separate vectors and
compares them. A cross-encoder instead reads the question and one chunk
together and returns a single relevance score. That is slower (one model run
per chunk, at query time) but more accurate, so the node uses it only on the
few dozen best candidates, just before choosing the chunks the LLM sees.

Two kinds of model are supported; `make_reranker` picks one by name:

- ordinary cross-encoders (e.g. cross-encoder/ms-marco-MiniLM-L-6-v2,
  ncbi/MedCPT-Cross-Encoder), loaded with sentence-transformers;
- Qwen3 rerankers (e.g. Qwen/Qwen3-Reranker-0.6B), which are small chat
  models: they are asked whether the chunk answers the question, and the
  score is how much more they lean to "yes" than to "no".

A Qwen3 reranker can also take a LoRA adapter: a small set of extra weights
trained for one task (for example legal search), saved by the `peft` library
as a folder with adapter_config.json and adapter_model.safetensors. The
adapter is merged into the model once at load time, so scoring is exactly as
fast as without it.
"""

import os
import sys

import numpy as np

from .embedder import THREADS_ENV

# Question plus chunk, in tokens. Longer pairs are cut at the end.
MAX_LENGTH = 512
BATCH_SIZE = 16

# Qwen3-Reranker prompt, as published on its model card
# (https://huggingface.co/Qwen/Qwen3-Reranker-0.6B).
QWEN3_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
QWEN3_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the "
    'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
QWEN3_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
# The whole prompt, in tokens. Longer pairs lose the end of the chunk; the
# prompt's start and end are always kept.
QWEN3_MAX_LENGTH = 2048
QWEN3_BATCH_SIZE = 8


def make_reranker(model_name, adapter=None, instruction=None):
    """The right reranker class for `model_name`, loaded and ready to score.

    `adapter` (a LoRA adapter folder) and `instruction` (the task line of the
    prompt) work only with Qwen3 rerankers; None or "" means not used. With an
    adapter, prompts are built the way the adapter was trained
    (`qwen3_split_token_ids`); without one, as on the model card.
    """
    if is_qwen3_reranker(model_name):
        return Qwen3Reranker(model_name, instruction=instruction or QWEN3_INSTRUCTION, adapter=adapter or None,
                             split_prompt=bool(adapter))
    if adapter or instruction:
        raise ValueError(f"an adapter or instruction needs a Qwen3 reranker, not {model_name}")
    return Reranker(model_name)


def is_qwen3_reranker(model_name):
    return "qwen3-reranker" in model_name.lower()


def reranker_label(model_name, adapter=None):
    """How the reranker is named in /health and /rerank replies: the model, plus the adapter if any."""
    return f"{model_name} + {adapter}" if adapter else model_name


def _set_threads(torch):
    if os.environ.get(THREADS_ENV):
        torch.set_num_threads(int(os.environ[THREADS_ENV]))


class Reranker:
    def __init__(self, model_name):
        import torch
        from sentence_transformers import CrossEncoder

        _set_threads(torch)
        self.model_name = model_name
        self.model = CrossEncoder(model_name, device="cpu", max_length=MAX_LENGTH)

    def score(self, query, texts):
        """One relevance score per text, in the same order; higher is more relevant."""
        if not texts:
            return []
        scores = self.model.predict(
            [(query, text) for text in texts],
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
        )
        return [float(s) for s in np.asarray(scores, dtype=np.float64).reshape(-1)]


def qwen3_pair_text(instruction, query, text):
    """The part of the prompt that changes from pair to pair."""
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {text}"


def qwen3_token_ids(tokenizer, query, texts, instruction=QWEN3_INSTRUCTION, max_length=QWEN3_MAX_LENGTH):
    """Token ids of the full prompt for each text: prefix + pair (cut if too long) + suffix."""
    prefix = tokenizer.encode(QWEN3_PREFIX, add_special_tokens=False)
    suffix = tokenizer.encode(QWEN3_SUFFIX, add_special_tokens=False)
    budget = max_length - len(prefix) - len(suffix)
    if budget < 1:
        raise ValueError("max_length is too small for the Qwen3 reranker prompt")
    return [
        prefix + tokenizer.encode(qwen3_pair_text(instruction, query, text), add_special_tokens=False)[:budget] + suffix
        for text in texts
    ]


def qwen3_split_token_ids(tokenizer, query, texts, instruction=QWEN3_INSTRUCTION, max_length=QWEN3_MAX_LENGTH):
    """Like `qwen3_token_ids`, but each piece of the pair is turned into tokens on its own.

    The pieces are "<Instruct>: ...\\n<Query>: ", the query, "\\n<Document>: "
    and the text; their token ids are joined. This is how BharatGen built
    prompts when training their LoRA adapters for Qwen3-Reranker (Tapestry M1,
    IL-PCSR). It gives slightly different tokens from encoding the joined
    pair text at once: where two pieces meet, a token can't span both (for
    example "?" and "\\n" stay two tokens). So an adapter trained this way is
    scored this way too. Long pairs are cut as BharatGen cut them: the query
    to at most half of `max_length` tokens, the text to whatever room is left.
    """
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    head = encode(QWEN3_PREFIX) + encode(f"<Instruct>: {instruction}\n<Query>: ")
    middle = encode("\n<Document>: ")
    suffix = encode(QWEN3_SUFFIX)
    query_ids = encode(query)[:max_length // 2]
    room = max_length - len(head) - len(query_ids) - len(middle) - len(suffix)
    if room < 1:
        raise ValueError("max_length is too small for the Qwen3 reranker prompt")
    return [head + query_ids + middle + encode(text)[:room] + suffix for text in texts]


class Qwen3Reranker:
    """`adapter`: a LoRA adapter folder to merge in (see `merge_lora_adapter`).
    `split_prompt`: build prompts with `qwen3_split_token_ids` instead of
    `qwen3_token_ids`; `make_reranker` turns it on whenever an adapter is set,
    since the only adapters used so far (BharatGen's) were trained that way.
    """

    def __init__(self, model_name, instruction=QWEN3_INSTRUCTION, max_length=QWEN3_MAX_LENGTH,
                 batch_size=QWEN3_BATCH_SIZE, adapter=None, split_prompt=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        _set_threads(torch)
        self.torch = torch
        self.model_name = reranker_label(model_name, adapter)
        self.instruction = instruction
        self.max_length = max_length
        self.batch_size = batch_size
        self.token_ids = qwen3_split_token_ids if split_prompt else qwen3_token_ids
        # Padding goes on the left, so the last position of every row is the
        # end of its own prompt, where the yes/no answer would come next.
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
        if adapter:
            model = merge_lora_adapter(model, adapter)
        self.model = model.eval()
        self.yes_id = self._single_token("yes")
        self.no_id = self._single_token("no")

    def _single_token(self, word):
        ids = self.tokenizer.encode(word, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"'{word}' is not a single token for {self.model_name}")
        return ids[0]

    def score(self, query, texts):
        """One relevance score per text, in the same order; higher is more relevant.

        The score is logit("yes") - logit("no") for the token that would follow
        the prompt: positive when the model leans to "yes".
        """
        if not texts:
            return []
        ids = self.token_ids(self.tokenizer, query, texts, self.instruction, self.max_length)
        scores = []
        for start in range(0, len(ids), self.batch_size):
            batch = self.tokenizer.pad({"input_ids": ids[start:start + self.batch_size]},
                                       padding=True, return_tensors="pt")
            with self.torch.inference_mode():
                # logits_to_keep=1: only the last position's word scores are computed.
                logits = self.model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, :]
            scores.extend(yes_minus_no(logits, self.yes_id, self.no_id))
        return scores


def merge_lora_adapter(model, adapter):
    """`model` with the LoRA adapter in folder `adapter` added into its weights.

    Each pair of LoRA matrices (lora_A, lora_B) in the adapter changes one
    weight matrix of the model. This fails, rather than silently scoring with
    a partly or wholly unchanged model, if the folder is missing or the
    number of changed matrices differs from the number of pairs (for example
    because the adapter's weight names don't match this model).
    """
    import torch
    from peft import PeftModel
    from safetensors import safe_open

    weights = os.path.join(adapter, "adapter_model.safetensors")
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if not os.path.isfile(os.path.join(adapter, name)):
            raise FileNotFoundError(f"no LoRA adapter in {adapter} ({name} is missing)")
    with safe_open(weights, "pt") as f:
        pairs = sum(1 for key in f.keys() if ".lora_A." in key)
    # A copy of every weight, to count afterwards how many the adapter changed.
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    # peft keeps the adapter in float32 (its default), like the base model, so
    # the merged model stays float32: bfloat16 is very slow on CPUs without
    # support for it.
    merged = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    after = dict(merged.named_parameters())
    changed = sum(1 for name, p in before.items() if name in after and not torch.equal(p, after[name]))
    if pairs == 0 or changed != pairs:
        raise ValueError(f"the LoRA adapter in {adapter} has {pairs} matrix pairs but changed "
                         f"{changed} weight matrices of the model")
    print(f"Merged LoRA adapter {adapter} into {changed} weight matrices.", file=sys.stderr)
    return merged


def yes_minus_no(logits, yes_id, no_id):
    """logit("yes") - logit("no") for each row of `logits` (rows x vocabulary)."""
    if hasattr(logits, "detach"):  # a torch tensor
        logits = logits.detach().float().cpu().numpy()
    logits = np.asarray(logits, dtype=np.float64)
    values = logits[:, yes_id] - logits[:, no_id]
    if not np.all(np.isfinite(values)):
        raise ValueError("reranker produced a non-finite score")
    return [float(v) for v in values]
