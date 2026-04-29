from src.train_model import train_model
from src.predict import predict_sentiment

if __name__ == "__main__":
    print("Training Social Media Sentiment Analysis model...")
    metrics = train_model()
    print("\nTraining completed successfully!")
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print("\nSample predictions:")
    sample_posts = [
        "The delivery was super fast and the product quality is amazing!",
        "App keeps crashing and support is not replying.",
        "The offer is okay, I may try it later."
    ]
    for post in sample_posts:
        result = predict_sentiment(post)
        print(f"- {post} => {result['sentiment']} ({result['confidence']:.2%})")
