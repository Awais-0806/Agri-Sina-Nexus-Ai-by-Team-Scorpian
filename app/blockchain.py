import hashlib
import time

def log_transaction(data: dict) -> str:
    # Simulate writing to a blockchain (e.g., Alibaba Cloud LedgerDB)
    tx_string = f"{data}{time.time()}"
    tx_hash = hashlib.sha256(tx_string.encode()).hexdigest()
    # In production: call actual blockchain API
    return tx_hash