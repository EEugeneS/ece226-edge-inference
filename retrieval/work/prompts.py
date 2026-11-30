"""Deterministic paired prompts for a synthetic locker-code retrieval task."""
from functools import lru_cache
from itertools import product
from random import Random

TOKENIZER_ID = "EleutherAI/gpt-neox-20b"
TOKENIZER_REVISION = "c292233c833e336628618a88a648727eb3dff0a7"

NAMES = ("Mira", "Clara", "Nina", "Julia", "Emma", "Alice", "Helen", "Grace",
         "Iris", "Nora", "Rose", "Eva", "Ben", "Adam", "Eric", "David",
         "Oscar", "Jack", "Victor", "Henry", "Sam", "Peter", "Felix", "Leo")
LOCATIONS = ("the loading dock", "the lobby", "the eastern wing", "the courtyard",
             "the archive room", "the main hall", "the meeting room", "the stairwell",
             "the workshop", "the tool shed", "the side entrance", "the library")
WORKERS = ("the caretaker", "the porter", "the attendant", "the supervisor",
           "the inspector", "the custodian", "the manager", "the coordinator")
ACTIONS = ("checked the cleaning schedule", "made a note about the new supplies",
           "put away the spare equipment", "updated the inventory list",
           "collected the empty boxes", "checked the light fixtures",
           "counted the delivery crates", "cleared the walkway",
           "sorted the loose paperwork", "looked over the repair requests",
           "set aside a damaged folder", "collected a fresh map")
TIMES = ("before opening", "after lunch", "during the afternoon",
         "in the early morning", "before closing", "during the evening rounds")
SHORT_NOTES = ("A spare lamp was available.", "The building was quiet.", "The doors were shut.",
               "The new signs were ready.", "The floor was dry.", "All supplies arrived.",
               "Work continued.", "The repair held.", "Rain stopped.", "No delays.",
               "Nothing changed.", "Delivery complete.", "Tools accounted for.", "No damage.",
               "Sorted.", "Ready.", "Checked.", "Resolved.", "Confirmed.", "Done.")


def get_tokenizer():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    path = hf_hub_download(TOKENIZER_ID, "tokenizer.json", revision=TOKENIZER_REVISION)
    tokenizer = Tokenizer.from_file(path)
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer


def cases(stage):
    if stage == "smoke":
        params = [(256, 50, 70_001), (8192, 50, 70_002)]
    elif stage == "pilot":
        params = [(256, 50, seed) for seed in range(60_000, 60_010)]
    elif stage == "formal":
        params = product((1024, 4096, 8192), (10, 50, 90), range(50_000, 50_020))
    else:
        raise ValueError(f"Unknown stage: {stage}")
    for length, depth, seed in params:
        yield dict(case_id=f"{stage}-{length}-{depth}-{seed}",
                   length=length, depth=depth, seed=seed)


@lru_cache(maxsize=32)
def _sentence_order(seed):
    count = len(LOCATIONS) * len(WORKERS) * len(ACTIONS) * len(TIMES)
    # 8192 tokens need fewer than 1000 sentences.
    return Random(seed).sample(range(count), 1000)


def _sentence(index):
    index, time = divmod(index, len(TIMES))
    index, action = divmod(index, len(ACTIONS))
    location, worker = divmod(index, len(WORKERS))
    return f"At {LOCATIONS[location]}, {WORKERS[worker]} {ACTIONS[action]} {TIMES[time]}.\n"


@lru_cache(maxsize=8192)
def _encode(tokenizer, text):
    return tuple(tokenizer.encode(text, add_special_tokens=False).ids)


def build_prompt(tokenizer, case):
    """Return exactly length token IDs plus gold. Depth locates the target name's first token."""
    length, depth, seed = case["length"], case["depth"], case["seed"]
    rng = Random(seed)
    target, first, second, example = rng.sample(NAMES, 4)
    gold, first_code, second_code, example_code = map(str, rng.sample(range(1000, 10000), 4))

    intro = (f"Example entry: {example}'s locker code is {example_code}.\n"
             f"Example lookup: {example}'s locker code is {example_code}.\n"
             "Today's building log:\n")
    prompt = list(_encode(tokenizer, intro))
    sentence_indices = iter(_sentence_order(seed))
    next_line = _encode(tokenizer, _sentence(next(sentence_indices)))
    blank = _encode(tokenizer, "\n")
    if len(blank) != 1:
        raise ValueError("The expected tokenizer represents a newline as one token")
    notes = rng.sample(SHORT_NOTES, len(SHORT_NOTES))
    endings = sorted((_encode(tokenizer, note + "\n") for note in notes),
                     key=len, reverse=True)
    used_endings = set()

    def fill_until(offset):
        nonlocal next_line
        if len(prompt) > offset:
            raise ValueError(f"Overlapping records for {case['case_id']}")
        while len(prompt) + len(next_line) <= offset:
            prompt.extend(next_line)
            next_line = _encode(tokenizer, _sentence(next(sentence_indices)))
        # Close short gaps with intact lines. Blank lines account for the last tokens.
        for ending in endings:
            if ending not in used_endings and len(prompt) + len(ending) <= offset:
                prompt.extend(ending)
                used_endings.add(ending)
        prompt.extend(blank * (offset - len(prompt)))

    for percent, name, code in sorted([(depth, target, gold), (30, first, first_code),
                                       (70, second, second_code)]):
        fill_until(round(length * percent / 100))
        prompt.extend(_encode(tokenizer, f"{name}'s locker code is {code}.\n"))
    query = _encode(tokenizer, f"Lookup: {target}'s locker code is")
    fill_until(length - len(query))
    prompt.extend(query)
    return prompt, gold
