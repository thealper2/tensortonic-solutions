import numpy as np

def bank_conflict_analysis(byte_addresses: np.ndarray, num_banks: int = 32, bank_width_bytes: int = 4) -> dict:
    """
    Returns a dict of int64 arrays: bank_ids and conflict_degree.
    """
    a = np.asarray(byte_addresses, dtype=np.int64)
    bank_ids = (a // bank_width_bytes) % num_banks

    conflict_degree = np.zeros(a.shape[0], dtype=np.int64)
    for bank in np.unique(bank_ids):
        mask = bank_ids == bank
        distinct_addresses = np.unique(a[mask])
        conflict_degree[mask] = distinct_addresses.shape[0]

    return {"bank_ids": bank_ids, "conflict_degree": conflict_degree}