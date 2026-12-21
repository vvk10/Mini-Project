# Facial Emotion Recognition (Gradio)

MTCNN detects faces and the trained Keras CNN predicts facial-expression classes. Image, video and webcam inputs use the same inference pipeline.

## Reproducible setup
Python 3.11, CPU. From this directory:

```sh
python -m venv .venv
# Activate .venv (Windows: .venv\Scripts\activate; Linux/macOS: source .venv/bin/activate)
python -m pip install -r requirements.txt
python app.py
```

The bundled emModel_1.h5 checkpoint expects 48 x 48 x 1 inputs and returns 7 class scores; it was saved with Keras 3.8.0. It is not an eight-class model.

## Class order and preprocessing
The existing affectnet_7 preset is preserved for compatibility. The training notebook/class-index metadata is not present in the repository, so its label order cannot be independently verified from the H5 file. Supply the original training class order as a JSON array via FER_CLASS_LABELS in .env, or use FER_LABEL_PRESET for a documented preset. A label array or preset of the wrong length is rejected. FER_MODEL_PATH may select a different checkpoint. FER_IMG_SIZE may override preprocessing dimensions only when compatible with that checkpoint.

Experimental diagnostic configuration (not a verified class mapping; don't use as a production default):

```dotenv
FER_CLASS_LABELS=["Angry","Disgust","Fear","Happy","Neutral","Sad","Surprise"]
FER_EQUALIZE_GRAY=1
```

Applying this candidate order and grayscale histogram equalization to eight synthetic adult portraits improved several visibly posed expression predictions but still confused disgust and contempt. The bundled seven-class checkpoint cannot predict contempt. This diagnostic is not an accuracy benchmark; verify the true training class order and assess on held-out labeled images before accepting changes.

## Verification
Original checkpoint loaded with Python 3.11, TensorFlow 2.18 and Keras 3.8; image inference and annotations detected eight synthetic faces, and the Gradio UI configuration built. No live camera, video playback, generalization, or reported accuracy claim was independently validated. Expression predictions are model outputs, not evidence of a person's actual emotional state.
