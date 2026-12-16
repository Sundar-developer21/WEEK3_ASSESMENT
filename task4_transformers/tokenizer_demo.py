
from transformers import AutoTokenizer


MODEL_NAME = "distilbert/distilbert-base-uncased"

print("=" * 55)
print("DISTILBERT TOKENIZER DEMONSTRATION")
print("=" * 55)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

sentences = [
    "I am unable to access my customer account.",
    "My payment was deducted twice from my bank account."
]

for index, sentence in enumerate(sentences, start=1):

    print(f"\nSENTENCE {index}")
    print("Original:", sentence)

    encoded = tokenizer(
        sentence,
        padding=True,
        truncation=True,
        return_tensors="pt"
    )

    tokens = tokenizer.convert_ids_to_tokens(
        encoded["input_ids"][0]
    )

    print("Tokens:")
    print(tokens)

    print("\nInput IDs:")
    print(encoded["input_ids"].tolist())

    print("\nAttention Mask:")
    print(encoded["attention_mask"].tolist())


print("\nTOKENIZER DEMONSTRATION COMPLETED")
