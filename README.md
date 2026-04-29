# Live Camera Image Captioning (CNN + LSTM + Detection)

This project captures frames from a live camera feed, detects objects, and generates scene captions.

## Features

- Real-time camera capture with OpenCV
- Object detection using YOLOv8
- Caption generation using CNN encoder + LSTM decoder
- On-frame overlay for detected objects and generated captions

## Project Structure

- `requirements.txt` - Python dependencies
- `flask_app.py` - Flask website for live camera captioning
- `templates/index.html` - Flask web page for video and caption display
- `streamlit_app.py` - Streamlit web UI for live camera captioning
- `src/create_sample_dataset.py` - Create a sample image-caption dataset
- `src/train_caption.py` - Train CNN-LSTM caption model
- `src/live_caption_app.py` - Live webcam captioning + detection
- `src/models/caption_model.py` - Encoder/decoder model definitions
- `src/utils/text.py` - Vocabulary, tokenization, decoding utilities

## Setup

1. Create virtual environment:

```bash
python -m venv .venv
```

2. Activate environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Prepare Data

Use any caption dataset (Flickr8k, Flickr30k, COCO). Create a CSV file with:

- `image_path` : image file path
- `caption` : text caption

Example:

```csv
image_path,caption
data/images/1.jpg,a man riding a bicycle
data/images/2.jpg,two dogs playing in grass
```

Or generate a sample dataset in this project:

```bash
python src/create_sample_dataset.py --samples 120
```

This creates:

- `data/sample_images/*.png`
- `data/captions.csv`

## Train Caption Model

```bash
python src/train_caption.py --csv data/captions.csv --epochs 10 --batch-size 32
```

Model artifacts are saved in `artifacts/`.

## Run Live Camera App

```bash
python src/live_caption_app.py --weights artifacts/caption_model.pt --vocab artifacts/vocab.json
```

Press `q` to quit.

## Run Streamlit Website

```bash
streamlit run streamlit_app.py
```

Then open the shown local URL (usually `http://localhost:8501`) and click **Start Live Camera**.

## Run Flask Website

```bash
python flask_app.py --weights artifacts/caption_model.pt --vocab artifacts/vocab.json
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

## Notes

- This starter is designed for clarity and extensibility.
- For higher accuracy, train longer and tune vocabulary size, embedding size, and hidden dimensions.
- For higher FPS, use a lighter encoder backbone or run captioning every N frames.
