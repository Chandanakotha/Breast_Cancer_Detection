# Breast Cancer Image Classification

A web app that classifies breast tissue (histopathology) images as **benign** or **malignant**, using image features and a Random Forest.

> **For learning only.** This is not a medical tool and must not be used for diagnosis.

## What it does

- Upload an image and see the predicted class with a confidence score
- Read about how the model works
- Ask general questions in a small chatbot (optional, uses the Groq API)

## How it works

1. **Prepare.** OpenCV resizes the image to 64 x 64 and turns it grey.
2. **Measure.** The image becomes 10 numbers:

| Type | Features |
| --- | --- |
| Brightness | mean, lowest, highest |
| Contrast | standard deviation, variance |
| Edges | mean and spread of the gradient, spread in each direction, edge density |

3. **Predict.** A Random Forest of 100 trees gives the class and its probability.

**Why a Random Forest and not a CNN?** The dataset is very small. A CNN learns its own features and would easily memorise so few images. A Random Forest on a few measured features trains in seconds and is easier to explain.

## Built with

Python, Scikit-learn, OpenCV, NumPy, Flask, HTML and CSS

## Run it

```bash
git clone https://github.com/Chandanakotha/Breast_Cancer_Detection.git
cd Breast_Cancer_Detection
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5001. For the chatbot, put `GROQ_API_KEY=your_key` in a `.env` file.

To train the model again, run `python simple_classifier.py`. It keeps 30% of the images for testing and prints the accuracy, precision and recall.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | The Flask web app |
| `simple_classifier.py` | Training and testing |
| `breast_cancer_simple_classifier.pkl` | The trained model |
| `data/` | 82 sample images: 47 benign, 35 malignant |
| `templates/` | The web pages |

## Limits

- **The dataset is small.** With 82 images that appear to come from one slide, the accuracy says little about other patients.
- **The labels need a review.** The training uses the folder names. For some images, the class in the file name is different.
- **The confidence score is limited** to between 60% and 99% on screen.

## Next steps

- Check every label against the original dataset
- Train on many patients, and keep each patient's images in only one of the training and test sets
- Report recall for malignant images, because a missed cancer is the most serious mistake
- Compare with a pre-trained CNN

## Author

**Chandana Kotha** | [Portfolio](https://chandanakotha.vercel.app)
