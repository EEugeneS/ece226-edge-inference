"""Create paired PG-19 inputs using the published GPT-NeoX tokenizer."""
import argparse
import hashlib
import json
import random
import re
import struct
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from tokenizers import Tokenizer, __version__ as tokenizer_version

TOKENIZER = "EleutherAI/gpt-neox-20b"
REVISIONS = {
    "EleutherAI/gpt-neox-20b": "c292233c833e336628618a88a648727eb3dff0a7",
    "state-spaces/mamba2-2.7b": "99b226cc377d131cccc610ed4346db564f381f1e",
    "state-spaces/transformerpp-2.7b": "15a431b71c40c284138c379d07d4008a28fea397"
}
BUCKET = "https://storage.googleapis.com"
LENGTHS = (1024, 4096, 8192)


def fetch(url):
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "ece226-pg19-benchmark/1"})
            with urlopen(request, timeout=60) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = fetch(f"https://huggingface.co/{TOKENIZER}/resolve/{REVISIONS[TOKENIZER]}/tokenizer.json")
    tokenizer = Tokenizer.from_str(data.decode())
    tokenizer.no_truncation()
    tokenizer.no_padding()
    query = urlencode({"prefix": "test/", "fields": "items(name,generation),nextPageToken", "maxResults": 1000})
    listing = json.loads(fetch(f"{BUCKET}/storage/v1/b/deepmind-gutenberg/o?{query}"))
    if "nextPageToken" in listing:
        raise ValueError("Incomplete test split listing")
    items = [x for x in listing["items"] if re.fullmatch(r"test/\d+\.txt", x["name"])]
    if len(items) != 100:
        raise ValueError(f"Expected 100 official test books, got {len(items)}")

    def encode(item):
        raw = fetch(f"{BUCKET}/deepmind-gutenberg/{item['name']}?generation={item['generation']}")
        return (int(Path(item["name"]).stem), item["generation"], hashlib.sha256(raw).hexdigest(),
                tokenizer.encode(raw.decode("utf-8"), add_special_tokens=False).ids)

    # Keep the encoded full corpus in temporary files so peak RAM stays bounded.
    rng = random.Random(226)
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=4) as pool:
        eligible = []
        for book, generation, sha, ids in pool.map(encode, items):
            if len(ids) >= max(LENGTHS):
                path = Path(tmp) / f"{book}.bin"
                path.write_bytes(struct.pack(f"<{len(ids)}I", *ids))
                eligible.append((book, generation, sha, len(ids), path))
        samples = []
        for i, (book, generation, sha, count, path) in enumerate(rng.sample(sorted(eligible), 11)):
            start = rng.randrange(count - max(LENGTHS) + 1)
            with path.open("rb") as stream:
                stream.seek(start * 4)
                ids = list(struct.unpack("<8192I", stream.read(8192 * 4)))
            samples.append(dict(book=book, generation=generation, book_sha256=sha, book_tokens=count,
                                start=start, role="warmup" if i == 0 else "measure", ids=ids,
                                hashes={str(n): digest(ids[:n]) for n in LENGTHS}))
    output = dict(dataset="deepmind-gutenberg/test", seed=226, eligible_books=len(eligible),
                  tokenizer_version=tokenizer_version, revisions=REVISIONS,
                  tokenizer_sha256=hashlib.sha256(data).hexdigest(), samples=samples)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp")
    temp.write_text(json.dumps(output, separators=(",", ":")) + "\n")
    temp.replace(args.out)
    print(f"Prepared {len(samples)} books from {len(eligible)} eligible test books. {args.out}")


if __name__ == "__main__":
    main()
