
import pandas as pd
from pathlib import Path


# Output directory
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)


# 5 categories with 10 subjects and 10 descriptions each
templates = {
    "Billing": {
        "subjects": [
            "monthly invoice", "payment receipt",
            "credit card charge", "subscription fee",
            "billing statement", "tax amount",
            "duplicate payment", "refund amount",
            "monthly bill", "payment history"
        ],
        "details": [
            "shows an incorrect amount",
            "was charged twice",
            "is higher than expected",
            "has not been updated",
            "contains an unexpected fee",
            "needs immediate correction",
            "was not processed correctly",
            "is missing from my account",
            "has a calculation error",
            "needs a detailed explanation"
        ]
    },

    "Technical": {
        "subjects": [
            "mobile application", "website login",
            "software dashboard", "page loading",
            "server connection", "application update",
            "browser access", "system notification",
            "download feature", "database connection"
        ],
        "details": [
            "is not working properly",
            "keeps showing an error",
            "stops responding suddenly",
            "loads very slowly",
            "crashes during operation",
            "does not open correctly",
            "fails after the latest update",
            "shows an unexpected error message",
            "is unavailable right now",
            "needs technical support"
        ]
    },

    "Account": {
        "subjects": [
            "user profile", "account password",
            "registered email", "phone number",
            "account settings", "profile details",
            "account verification", "security settings",
            "username", "account access"
        ],
        "details": [
            "needs to be updated",
            "cannot be verified",
            "is showing incorrect information",
            "cannot be accessed",
            "needs a password reset",
            "has incorrect personal details",
            "is locked unexpectedly",
            "needs identity verification",
            "is not receiving the verification code",
            "requires account recovery"
        ]
    },

    "Delivery": {
        "subjects": [
            "package delivery", "order shipment",
            "delivery address", "courier service",
            "tracking number", "scheduled delivery",
            "parcel status", "shipping update",
            "delivery agent", "online order"
        ],
        "details": [
            "has not arrived yet",
            "is delayed unexpectedly",
            "shows an incorrect status",
            "was delivered to the wrong address",
            "has no tracking update",
            "needs a delivery confirmation",
            "is taking longer than expected",
            "was marked delivered incorrectly",
            "needs urgent delivery support",
            "has a missing package"
        ]
    },

    "Refund": {
        "subjects": [
            "cancelled order", "returned product",
            "refund request", "refund transaction",
            "returned payment", "refund status",
            "cancelled subscription", "refund confirmation",
            "reimbursement request", "refund balance"
        ],
        "details": [
            "has not received the refund",
            "is still waiting for reimbursement",
            "needs a refund confirmation",
            "shows a pending refund status",
            "has not been credited to my bank",
            "requires refund processing",
            "was approved but not paid",
            "needs an update on reimbursement",
            "has an incorrect refund amount",
            "is taking too long to process"
        ]
    }
}


# Generate 100 samples per category
records = []

for category, content in templates.items():

    subjects = content["subjects"]
    details = content["details"]

    for i in range(100):

        subject = subjects[i % len(subjects)]
        detail = details[(i // len(subjects) + i % len(details)) % len(details)]

        text = f"My {subject} {detail}."

        records.append({
            "text": text,
            "category": category
        })


# Create DataFrame
df = pd.DataFrame(records)

# Shuffle dataset
df = df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


# Save CSV
output_path = DATA_DIR / "customer_feedback.csv"

df.to_csv(output_path, index=False)


# Summary
print("=" * 55)
print("CUSTOMER FEEDBACK DATASET CREATED")
print("=" * 55)

print("Total samples:", len(df))
print("\nCategory distribution:")
print(df["category"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print("\nSample records:")
print(df.head(10).to_string(index=False))

print("\nDataset saved:", output_path)
print("\nDATA GENERATION COMPLETED")
