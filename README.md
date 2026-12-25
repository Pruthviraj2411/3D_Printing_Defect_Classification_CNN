# 3D Printing Defect Classification (VGG16 + Streamlit)

An end-to-end deep learning project that classifies 3D printing defects from images using transfer learning with **VGG16** in TensorFlow/Keras and serves real-time predictions through a **Streamlit** web application.

## Live Demo

- **Website:** [https://3d-printing-defect-classification-cnn.streamlit.app](https://3d-printing-defect-classification-cnn.streamlit.app)
- **Repository:** [https://github.com/Pruthviraj2411/3D_Printing_Defect_Classification_CNN](https://github.com/Pruthviraj2411/3D_Printing_Defect_Classification_CNN)

## Defect Classes

The model classifies images into **5 defect categories**:

- `Cracking`
- `Layer_shifting`
- `Off_platform`
- `Stringing`
- `Warping`

## Dataset Split

| Split | Images |
| --- | ---: |
| Train | 1,335 |
| Validation | 288 |
| Test | 289 |
| **Total** | **1,912** |

Images are resized to `224 × 224 × 3` RGB before being passed to the model.

## Model Architecture

Built with transfer learning using a frozen ImageNet-pretrained `VGG16` backbone (`3d.ipynb`), saved as `model.keras`:

- **Input:** `(224, 224, 3)` RGB (`float32`, raw pixel values in `[0, 255]`)
- **Preprocessing Layer:** `Lambda(vgg16.preprocess_input)` *(built into the model)*
- **Backbone:** `VGG16(weights="imagenet", include_top=False)` (frozen)
- **Classification Head:** `GlobalAveragePooling2D` → `Dense(256, activation="relu")` → `Dropout(0.4)` → `Dense(5, activation="softmax")`
- **Parameters:** `14,847,301` total (`132,613` trainable, `14,714,688` non-trainable)

> **Note:** Because `vgg16.preprocess_input` is already embedded as a `Lambda` layer inside `model.keras`, inference code passes raw RGB `float32` values in `[0, 255]` directly to `model.predict()` (do not call `preprocess_input()` beforehand).

## Training Configuration

- **Optimizer:** Adam (`learning_rate=0.0001`)
- **Loss:** `sparse_categorical_crossentropy`
- **Batch size:** `32`
- **Epochs:** `15` (best epoch: `15`)
- **Callback:** `EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)`

## Evaluation Results

| Metric | Accuracy | Loss |
| --- | ---: | ---: |
| Training (final epoch) | 96.48% | 0.1155 |
| Validation (best epoch) | 98.61% | 0.0587 |
| **Test** | **98.62%** | **0.0487** |

### Test Classification Report (289 images)

| Class | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| `Cracking` | 0.96 | 1.00 | 0.98 | 71 |
| `Layer_shifting` | 1.00 | 0.96 | 0.98 | 55 |
| `Off_platform` | 1.00 | 0.93 | 0.96 | 14 |
| `Stringing` | 1.00 | 0.99 | 0.99 | 68 |
| `Warping` | 0.99 | 1.00 | 0.99 | 81 |
| **Macro avg** | **0.99** | **0.98** | **0.98** | **289** |
| **Weighted avg** | **0.99** | **0.99** | **0.99** | **289** |

## Project Structure

```text
├── app.py                   # Streamlit web app for defect prediction
├── model.keras              # Trained VGG16 transfer-learning model
├── 3d.ipynb                 # Training, evaluation, and model export notebook
├── requirements.txt         # Python dependencies for deployment
├── defect.webp              # Sample defect image
├── defect1.webp             # Sample defect image
├── .devcontainer/           # Dev Container config (Python 3.11)
└── .gitignore               # Ignores cache and macOS metadata files
```

## Run Locally

**Prerequisites:** Python **3.11** (recommended; matches `requirements.txt` and `.devcontainer/devcontainer.json`).

1. Clone the repository:
   ```bash
   git clone https://github.com/Pruthviraj2411/3D_Printing_Defect_Classification_CNN.git
   cd 3D_Printing_Defect_Classification_CNN
   ```

2. Create and activate a virtual environment:
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```

5. Upload a 3D print image (`jpg`, `jpeg`, `png`, `bmp`, or `webp`)—for example, `defect1.webp`—to view the predicted defect class and confidence score.

## Deploy on Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
2. Select:
   - **Repository:** `Pruthviraj2411/3D_Printing_Defect_Classification_CNN`
   - **Branch:** `main`
   - **Main file path:** `app.py`
3. Open **Advanced settings…** and set **Python version** to **3.11** before deploying.
   - *Important:* `tensorflow-cpu==2.20.0` does not provide wheels for Python 3.14, and Streamlit Cloud cannot change the Python version after an app is created.
4. Click **Deploy**.

## Tech Stack

- **TensorFlow / Keras** (`tensorflow-cpu==2.20.0`, `keras>=3.10.0,<4`)
- **Streamlit** (`streamlit==1.55.0`)
- **NumPy** & **Pillow**
- **scikit-learn**, **Matplotlib**, **Seaborn** (evaluation & visualization in `3d.ipynb`)
