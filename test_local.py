import sys
sys.path.append("src")

from batch_classifier import run_batch_classification

test_data = [
    {"id": "evt_001", "text": "Transfer of 500 AAPL tokens from wallet 0x123 to 0x456"},
    {"id": "evt_002", "text": "Issuance of 1000 new TSLA tokens to primary wallet"},
    {"id": "evt_003", "text": "DVP settlement for fixed income position completed"},
    {"id": "evt_004", "text": "Dividend distribution for MSFT token holders Q4 2024"},
    {"id": "evt_005", "text": "Transaction failed due to insufficient wallet balance"},
    {"id": "evt_006", "text": "Canton blockchain token transfer between custodian wallets"},
    {"id": "evt_007", "text": "New equity token minted for Nasdaq listed security"},
    {"id": "evt_008", "text": "Atomic swap settlement rejected by counterparty"},
]

results = run_batch_classification(
    input_data=test_data,
    experiment_name="transaction-classification",
    prompt_version="v1.0"
)

print("\nFull Results:")
print(results.to_string())