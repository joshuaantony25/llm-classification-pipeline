import os
import time
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

FEW_SHOT_EXAMPLES = [
    {"input": "Transfer of 500 AAPL tokens from wallet 0x123 to 0x456", "output": "TRANSFER"},
    {"input": "Issuance of 1000 new tokens for ticker TSLA", "output": "ISSUANCE"},
    {"input": "Settlement of DVP transaction for bond position", "output": "SETTLEMENT"},
    {"input": "Corporate action dividend distribution for MSFT holders", "output": "CORPORATE_ACTION"},
    {"input": "Failed transaction due to insufficient balance in wallet", "output": "FAILED_TRANSACTION"}
]

VALID_LABELS = ["TRANSFER", "ISSUANCE", "SETTLEMENT", "CORPORATE_ACTION", "FAILED_TRANSACTION", "UNKNOWN"]


def build_prompt(text: str) -> list:
    system_message = """You are a financial transaction classifier for a blockchain settlement system.

    Classify transactions into one of these categories:
    - TRANSFER: Movement of tokens between wallets
    - ISSUANCE: Creation of new tokens
    - SETTLEMENT: DVP or final settlement of a trade
    - CORPORATE_ACTION: Dividends, splits, mergers
    - FAILED_TRANSACTION: Any failed or rejected transaction
    - UNKNOWN: Cannot be determined

    Before giving your final answer, briefly reason through the transaction.
    Format your response exactly like this:
    Reasoning: [one sentence explaining your thinking]
    Label: [CATEGORY]"""

    messages = [{"role": "system", "content": system_message}]

    for example in FEW_SHOT_EXAMPLES:
        messages.append({"role": "user", "content": f"Classify: {example['input']}"})
        messages.append({"role": "assistant", "content": example["output"]})

    messages.append({"role": "user", "content": f"Classify: {text}"})
    return messages


def classify_with_gpt4(text: str, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4",
                messages=build_prompt(text),
                max_tokens=20,
                temperature=0
            )
            response_text = response.choices[0].message.content.strip()

            # Extract label from chain of thought response
            label = "UNKNOWN"
            for line in response_text.split("\n"):
                if line.startswith("Label:"):
                    label = line.replace("Label:", "").strip().upper()
                    break

            return label if label in VALID_LABELS else "UNKNOWN"
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            print(f"GPT-4 failed: {e}")
            return None


def fallback_classify(text: str) -> str:
    text_lower = text.lower()
    if any(w in text_lower for w in ["transfer", "sent", "moved"]):
        return "TRANSFER"
    elif any(w in text_lower for w in ["issuance", "issued", "mint"]):
        return "ISSUANCE"
    elif any(w in text_lower for w in ["settlement", "settled", "dvp"]):
        return "SETTLEMENT"
    elif any(w in text_lower for w in ["dividend", "split", "merger"]):
        return "CORPORATE_ACTION"
    elif any(w in text_lower for w in ["failed", "rejected", "insufficient"]):
        return "FAILED_TRANSACTION"
    return "UNKNOWN"


def classify(text: str) -> dict:
    label = classify_with_gpt4(text)
    source = "gpt4"
    if label is None:
        label = fallback_classify(text)
        source = "fallback"
    return {"text": text, "label": label, "source": source}