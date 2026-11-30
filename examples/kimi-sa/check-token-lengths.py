# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Check AA-generated inputs with the tokenizer from the pinned serving image."""

import json
from pathlib import Path
import sys

MODEL = "/data/models/moonshotai/Kimi-K3.1-Pro"


def generate(path):
    from aiperf.common import random_generator as rng
    from aiperf.common.enums import PromptCorpus
    from aiperf.common.tokenizer import Tokenizer
    from aiperf.config.dataset.content import PrefixPromptConfig, PromptConfig
    from aiperf.dataset.generator.prompt import PromptGenerator

    tokenizer = Tokenizer.from_pretrained(MODEL, trust_remote_code=True, resolve_alias=False)
    prompts = []
    for seed in (0, 1):
        rng.reset()
        rng.init(seed)
        generator = PromptGenerator(prompts=PromptConfig(),
                                    prefix_prompts=PrefixPromptConfig(pool_size=1, length=112896),
                                    tokenizer=tokenizer, corpus=PromptCorpus.RANDOM)
        generator.initialize_prefix_pool()
        for _ in range(2):
            prompts.append({"seed": seed, "text": generator.generate(mean=29962, stddev=0, with_prefix=True)})
    path.write_text(json.dumps(prompts))


def check(path):
    try:
        from vllm.tokenizers import get_tokenizer
    except ImportError:
        from vllm.transformers_utils.tokenizer import get_tokenizer

    tokenizer = get_tokenizer(MODEL, tokenizer_mode="kimi_k3", trust_remote_code=True)
    lengths = [len(tokenizer.encode(item["text"])) for item in json.loads(path.read_text())]
    print(json.dumps({"served_tokenizer": type(tokenizer).__name__, "sample_input_lengths": lengths}), flush=True)
    if any(abs(length - 142858) > 1 for length in lengths):
        raise SystemExit("AA-generated samples do not match SA's target ISL; stopping before GPU load")


if __name__ == "__main__":
    action, filename = sys.argv[1:]
    {"generate": generate, "check": check}[action](Path(filename))
