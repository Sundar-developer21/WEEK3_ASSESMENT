
from transformers import pipeline


print("=" * 60)
print("SENTIMENT ANALYSIS AND NER PIPELINES")
print("=" * 60)


# ---------------------------------
# 1. SENTIMENT ANALYSIS
# ---------------------------------

print("\n1. SENTIMENT ANALYSIS")

sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)

sentiment_sentences = [
    "I am very happy with the customer service.",
    "The application is terrible and keeps crashing.",
    "The payment process was quick and easy."
]

for sentence in sentiment_sentences:

    result = sentiment_analyzer(sentence)

    print("\nSentence:", sentence)
    print("Sentiment:", result[0]["label"])
    print("Confidence:", round(result[0]["score"], 4))


# ---------------------------------
# 2. NAMED ENTITY RECOGNITION
# ---------------------------------

print("\n\n2. NAMED ENTITY RECOGNITION")

ner_analyzer = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple"
)

ner_sentences = [
    "Sundar works at Google in Chennai.",
    "Microsoft opened a new office in London.",
    "Apple was founded by Steve Jobs in California."
]

for sentence in ner_sentences:

    results = ner_analyzer(sentence)

    print("\nSentence:", sentence)

    if results:

        for entity in results:

            print(
                "Entity:", entity["word"],
                "| Type:", entity["entity_group"],
                "| Score:", round(entity["score"], 4)
            )

    else:
        print("No entities detected.")


print("\n" + "=" * 60)
print("PIPELINE DEMONSTRATION COMPLETED")
print("=" * 60)
