import random
import pandas as pd
from src.config import DATA_DIR, RAW_DATA_PATH

POSITIVE_TEMPLATES = [
    "I love this {brand} {topic}, it is amazing and very useful!",
    "Great experience with {brand}, the {topic} was excellent.",
    "Super happy with the service, {brand} really impressed me.",
    "The new {topic} from {brand} is smooth, fast and reliable.",
    "Customer support solved my issue quickly. Thank you {brand}!",
    "Best purchase this month. {brand} delivered outstanding quality.",
    "The campaign was creative and the offer felt valuable.",
    "I am satisfied with the product and would recommend it.",
    "Fast delivery, clean packaging, and a very good experience.",
    "The app update is fantastic and much easier to use."
]

NEGATIVE_TEMPLATES = [
    "Very disappointed with {brand}, the {topic} is terrible.",
    "Worst experience ever. The app crashed again and again.",
    "Delivery was late and customer support did not help.",
    "The product quality is poor and not worth the money.",
    "I am frustrated because {brand} ignored my complaint.",
    "The new {topic} is confusing, slow and full of bugs.",
    "Bad service. I will not recommend this brand to anyone.",
    "Refund process is painful and support keeps delaying.",
    "The offer looked fake and the final price was higher.",
    "My order arrived damaged and nobody responded properly."
]

NEUTRAL_TEMPLATES = [
    "I received the {topic} from {brand} today.",
    "The app has a new update with some changes.",
    "I will try the service this week and share feedback later.",
    "The product is available online and in selected stores.",
    "The brand announced a new campaign yesterday.",
    "My order status changed to shipped this morning.",
    "The price is similar to other options in the market.",
    "I saw the advertisement but have not used the product yet.",
    "The new feature is now visible in my account.",
    "The delivery estimate says it will arrive tomorrow."
]

BRANDS = ["Amazon", "Flipkart", "Zomato", "Swiggy", "Netflix", "Paytm", "Airtel", "Myntra", "Spotify", "Uber"]
TOPICS = ["app", "service", "product", "delivery", "support", "offer", "subscription", "payment", "campaign", "experience"]


def generate_dataset(rows_per_class: int = 120) -> pd.DataFrame:
    random.seed(42)
    records = []
    sources = ["Twitter/X", "Instagram", "YouTube", "Facebook", "App Review", "Product Review"]

    for sentiment, templates in {
        "positive": POSITIVE_TEMPLATES,
        "negative": NEGATIVE_TEMPLATES,
        "neutral": NEUTRAL_TEMPLATES,
    }.items():
        for _ in range(rows_per_class):
            template = random.choice(templates)
            brand = random.choice(BRANDS)
            topic = random.choice(TOPICS)
            records.append({
                "post_id": f"POST-{len(records)+1:04d}",
                "source": random.choice(sources),
                "brand": brand,
                "text": template.format(brand=brand, topic=topic),
                "sentiment": sentiment,
                "likes": random.randint(0, 3000),
                "shares": random.randint(0, 800),
                "comments": random.randint(0, 400),
            })
    random.shuffle(records)
    return pd.DataFrame(records)


def create_and_save_dataset() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_csv(RAW_DATA_PATH, index=False)
    return df


if __name__ == "__main__":
    df = create_and_save_dataset()
    print(f"Dataset created at: {RAW_DATA_PATH}")
    print(df.head())
