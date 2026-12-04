# 🧵 Fabric Pattern Classifier

**Train your own AI to recognise fabric patterns.** Give it a photo of a fabric and it tells you whether the pattern is **plain, striped, checked, floral or embroidered**, with a confidence score.

The model is trained on a dataset of fabric photos I collected and labelled myself, using **transfer learning** with PyTorch.

![Demo patterns](docs/demo_patterns.png)
*Computer-drawn demo images used to test the pipeline (columns: plain, striped, checked, floral, embroidered).*

## ✨ Features

- **Transfer learning** with MobileNetV3: fast to train, even on a free Colab GPU
- **Your own classes**: add a folder (e.g. `block_print`) and it becomes a new class
- **Data augmentation**: random crops, flips, rotation and light changes, so the model copes with different photos
- **Evaluation charts**: training curves and a confusion matrix are saved after every run
- **Demo data generator** to test everything before collecting photos
- **Automated tests** for the full train → predict pipeline

## 🧠 How it works

1. **Dataset**: photos sorted into one folder per pattern (`data/striped/`, `data/floral/`, ...).
2. **Split**: 80% of each class is used for training and 20% is held back for validation, so the model is tested on photos it has never seen.
3. **Transfer learning**: MobileNetV3 has already learned to see edges, lines and textures from 1 million ImageNet photos. Its layers are kept frozen and only a new final layer is trained to recognise fabric patterns. This needs far fewer photos than training from zero.
4. **Training**: the model guesses, measures how wrong it was (cross-entropy loss) and adjusts its weights, many times over. The best model on the validation set is saved.
5. **Prediction**: a new photo goes through the model, which gives a probability for each pattern.

## 📊 Results

> ⚠️ **Replace this section** with the results from your own photo dataset.

| | |
|---|---|
| Dataset | _N_ photos, 5 classes |
| Validation accuracy | _XX%_ |

![Training curve](docs/demo_training_curve.png)
![Confusion matrix](docs/demo_confusion_matrix.png)

*Current charts are from a test run on demo images, trained from scratch (no pretrained weights): 88% validation accuracy.* The confusion matrix shows which patterns get mixed up: each row is the true pattern, each column the prediction.

## 🚀 Try it

### Option 1: Google Colab (recommended, free GPU)

Open `notebooks/fabric_classifier_colab.ipynb` in [Google Colab](https://colab.research.google.com) and run the cells from top to bottom.

### Option 2: On your computer

```bash
git clone https://github.com/aliza-javed/Fabric-Pattern-Classifier-project.git
cd Fabric-Pattern-Classifier-project
pip install -r requirements.txt

# test with demo images
python make_demo_data.py --out data --per-class 40

# train (see data/README.md for how to add your own photos)
python train.py --data data --epochs 10

# predict a new photo
python predict.py docs/examples/striped.jpg --save prediction.png
```

**Useful options for `train.py`:**

| Option | What it does |
|---|---|
| `--epochs 20` | Train for longer |
| `--fine-tune` | Also train the pretrained layers (try with 100+ photos per class) |
| `--lr 0.0005` | Change the learning rate |
| `--no-pretrained` | Start from random weights (only for quick tests) |

### Run the tests

```bash
pip install pytest
pytest
```

## 📁 Project structure

```
fabric-pattern-classifier/
├── model.py                  # network + image transforms
├── train.py                  # training, evaluation, charts
├── predict.py                # predict a single photo
├── make_demo_data.py         # computer-drawn test images
├── requirements.txt
├── data/
│   └── README.md             # how to organise your photos
├── notebooks/
│   └── fabric_classifier_colab.ipynb
├── docs/                     # images used in this README
├── outputs/                  # trained model and charts (not uploaded to Git)
└── tests/
    └── test_pipeline.py
```

## 🔍 What I learned

> ✏️ Write 3 to 4 points of your own here, e.g. which patterns were hardest to tell apart and why, and what changed when you added more photos.

## 🛣️ Next steps

- [ ] Collect 100+ photos per class and try `--fine-tune`
- [ ] Add Pakistani patterns: block print, ajrak, chikankari
- [ ] Combine with [Rang Saathi](https://github.com/aliza-javed/rang-saathi): pattern **and** colour in one app
- [ ] Turn it into a web app with Gradio

## 🛠️ Built with

Python · PyTorch · torchvision (MobileNetV3) · scikit-learn · Matplotlib

## 📄 License

MIT
