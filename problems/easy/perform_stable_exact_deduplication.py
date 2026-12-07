import re
import hashlib
import unicodedata

def stable_exact_deduplication(
    documents: list, lowercase: bool = True,
    collapse_whitespace: bool = True, hash_bits: int = 64,
) -> dict:
    """
    Returns a dict: retained_ids (list of strings), removed_to_retained (dict of string IDs).
    """
    def normalize(text):
        t = unicodedata.normalize("NFKC", text)
        if lowercase:
            t = t.casefold()
        if collapse_whitespace:
            t = t.strip()
            t = re.sub(r"\s+", " ", t, flags=re.UNICODE)
        return t

    def bucket_key(norm_text):
        digest = hashlib.sha256(norm_text.encode("utf-8")).digest()
        value = int.from_bytes(digest, "big")
        return value & ((1 << hash_bits) - 1)

    buckets = {}
    retained_ids = []
    removed_to_retained = {}

    for doc in documents:
        doc_id = doc["id"]
        norm = normalize(doc["text"])
        key = bucket_key(norm)

        entries = buckets.setdefault(key, [])
        match = None
        for existing_norm, existing_id in entries:
            if existing_norm == norm:
                match = existing_id
                break

        if match is not None:
            removed_to_retained[doc_id] = match
        else:
            entries.append((norm, doc_id))
            retained_ids.append(doc_id)

    return {
        "retained_ids": retained_ids,
        "removed_to_retained": removed_to_retained,
    }
