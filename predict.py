"""
Predict the pattern of a fabric photo with a trained model.

    python predict.py my_fabric.jpg
    python predict.py my_fabric.jpg --model outputs/model.pt --save docs/prediction.png
"""
import argparse

import torch
from PIL import Image

from model import eval_transforms, load_checkpoint


def predict(image_path, model, classes, top_k=3):
    """Return the top_k (class, probability) pairs for one image."""
    image = Image.open(image_path).convert("RGB")
    batch = eval_transforms()(image).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(batch), dim=1)[0]
    top = probs.topk(min(top_k, len(classes)))
    return [(classes[i], p.item()) for p, i in zip(top.values, top.indices)]


def plot_prediction(image_path, results, save_path=None):
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5), gridspec_kw={"width_ratios": [1, 1.2]})
    ax1.imshow(Image.open(image_path))
    ax1.axis("off")
    ax1.set_title(f"Prediction: {results[0][0]}")
    names = [name for name, _ in results][::-1]
    probs = [p * 100 for _, p in results][::-1]
    ax2.barh(names, probs, color="#2a7f62")
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("confidence (%)")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100)
        print(f"Saved to {save_path}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Predict the pattern of a fabric photo.")
    parser.add_argument("image")
    parser.add_argument("--model", default="outputs/model.pt")
    parser.add_argument("--save", help="save a chart of the prediction")
    args = parser.parse_args()

    model, classes = load_checkpoint(args.model)
    results = predict(args.image, model, classes)
    for name, prob in results:
        print(f"{name:12s} {prob:.0%}")
    if args.save:
        plot_prediction(args.image, results, args.save)


if __name__ == "__main__":
    main()
