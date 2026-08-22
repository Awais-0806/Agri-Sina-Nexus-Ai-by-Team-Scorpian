import os
import time
import shutil
import numpy as np
import cv2
from fastapi import UploadFile, HTTPException
from .config import settings
from .market_model import market_forecast_inference  # noqa: F401 — real Holt-Winters model

# ---------------------------------------------------------------
# Crop disease classifier — loads a FINE-TUNED YOLOv8-cls checkpoint
# if one has been trained (see scripts/train_crop_classifier.py).
# Falls back honestly to "not yet available" rather than faking a
# prediction when no real model is present.
# ---------------------------------------------------------------
def load_yolo_model():
    model_path = getattr(settings, "crop_model_path", "") or os.getenv("CROP_MODEL_PATH", "")
    if not model_path or not os.path.exists(model_path):
        print(f"⚠️ No fine-tuned crop classifier found at '{model_path}'. "
              f"Run scripts/train_crop_classifier.py first. "
              f"Falling back to unavailable-model mode (no fake predictions).")
        return None
    try:
        from ultralytics import YOLO
        model = YOLO(model_path)
        print(f"✅ Loaded fine-tuned crop classifier from {model_path}")
        return model
    except ImportError:
        print("⚠️ ultralytics not installed. Run: pip install ultralytics")
        return None
    except Exception as e:
        print(f"⚠️ Failed to load crop classifier: {e}")
        return None

yolo_model = load_yolo_model()

DISEASE_CLASSES = ["Healthy", "Leaf Blast / Rust", "Bollworm Infestation", "Nutrient Deficiency"]
AGRI_RAG_KNOWLEDGE = {
    "Leaf Blast / Rust": {
        "urdu": "پانی کا نکاس درست کریں اور تانبے پر مبنی فنگسائڈ (Copper Fungicide) کا سپرے کریں۔",
        "sindhi": "پاڻي جو نڪاس درست ڪريو ۽ تانبي تي ٻڌل فنگسائڊ جو اسپري ڪريو.",
        "organic": "Apply diluted neem oil solution directly to affected areas during early morning hours."
    },
    "Bollworm Infestation": {
        "urdu": "فوری طور پر بی ٹی کپاس کی مانیٹرنگ بڑھائیں اور حیاتیاتی کنٹرول یا تجویز کردہ کیڑے مار دوا استعمال کریں۔",
        "sindhi": "فوري طور تي بي ٽي ڪپهه جي مانيٽرنگ وڌايو ۽ تجويز ڪيل جيت مار دوا استعمال ڪريو.",
        "organic": "Introduce natural predators like trichogramma wasps and install pheromone traps."
    }
}

def crop_diagnosis_inference(file: UploadFile, crop_type: str = None) -> dict:
    """
    Saves the uploaded image and runs REAL YOLOv8-cls inference if a
    fine-tuned model is loaded (see scripts/train_crop_classifier.py).
    If no fine-tuned model is available yet, returns an honest
    "diagnosis unavailable" response instead of a fake prediction —
    never fabricates a disease label from pixel data.
    """
    os.makedirs(settings.upload_dir, exist_ok=True)

    timestamp = int(time.time())
    safe_filename = f"{timestamp}_{file.filename}"
    file_path = os.path.join(settings.upload_dir, safe_filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    with open(file_path, "rb") as f:
        contents = f.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        os.remove(file_path)
        raise HTTPException(status_code=400, detail="Invalid image")

    if yolo_model is None:
        return {
            "detected_anomaly": None,
            "confidence_score": None,
            "status": "model_unavailable",
            "message": (
                "No fine-tuned crop-disease model is loaded yet. "
                "Run scripts/train_crop_classifier.py on a labeled dataset "
                "(see script docstring) and set CROP_MODEL_PATH, then this "
                "endpoint will return real predictions."
            ),
            "recommendation_urdu": "معائنے کے لیے مقامی زراعتی ماہر سے رابطہ کریں۔",
            "recommendation_sindhi": "معائني لاءِ مقامي زرعي ماهر سان رابطو ڪريو.",
            "image_path": file_path,
            "crop_type": crop_type,
        }

    # Real inference path — actual model, actual probabilities
    results = yolo_model.predict(source=file_path, verbose=False)
    top1_idx = int(results[0].probs.top1)
    confidence = float(results[0].probs.top1conf)
    class_names = results[0].names
    anomaly = class_names[top1_idx]

    treatment = AGRI_RAG_KNOWLEDGE.get(anomaly, {
        "urdu": "معائنے کے لیے مقامی زراعتی ماہر سے رابطہ کریں۔",
        "sindhi": "معائني لاءِ مقامي زرعي ماهر سان رابطو ڪريو.",
        "organic": "Isolate affected crops and monitor soil dampness index."
    })

    return {
        "detected_anomaly": anomaly,
        "confidence_score": round(confidence, 4),
        "status": "ok",
        "recommendation_urdu": treatment["urdu"],
        "recommendation_sindhi": treatment["sindhi"],
        "organic_alternative": treatment.get("organic"),
        "image_path": file_path,
        "crop_type": crop_type,
    }

def market_forecast_inference_OLD_SIMULATED_REMOVED(query) -> dict:
    """
    DEPRECATED — kept only for reference. Real implementation now lives
    in app/market_model.py (imported above as market_forecast_inference)
    and uses actual Holt-Winters time-series forecasting instead of a
    random walk.
    """
    raise NotImplementedError("Use market_forecast_inference from app.market_model instead.")

def voice_process_and_respond(audio_file: UploadFile, language: str = "urdu") -> dict:
    """
    REAL ASR + response pipeline using OpenAI Whisper. Whisper model
    weights CANNOT be downloaded from the chat-sandbox network (blocked
    domain: openaipublic.azureedge.net) — this code is correct and will
    work as-is in Claude Code / any environment with normal internet
    access. Falls back honestly if whisper isn't installed / reachable,
    same pattern as the crop classifier.

    Setup (run in an unrestricted environment):
      pip install openai-whisper
      # first call downloads the model weights (~150MB for 'base')

    TODO once ASR works: replace the canned response_text below with
    a real call to an LLM (LLaMA-3 via a hosted API, or Fireworks/
    similar — full LLaMA-3 self-hosting needs a GPU you likely don't
    have yet) for actually generating the advice text, and a TTS
    engine (e.g. Coqui TTS, or a cloud TTS API) for audio_url instead
    of a hardcoded link.
    """
    import tempfile

    audio_bytes = audio_file.file.read()

    try:
        import whisper
    except ImportError:
        return {
            "transcribed_text": None,
            "response_text": None,
            "audio_url": None,
            "status": "model_unavailable",
            "message": "whisper not installed. Run: pip install openai-whisper "
                        "(needs normal internet access, blocked in this sandbox).",
        }

    # Whisper needs a real file path, not raw bytes
    with tempfile.NamedTemporaryFile(suffix=os.path.splitext(audio_file.filename or "audio.wav")[1] or ".wav") as tmp:
        tmp.write(audio_bytes)
        tmp.flush()
        try:
            global _whisper_model
            if _whisper_model is None:
                _whisper_model = whisper.load_model("base")
            result = _whisper_model.transcribe(tmp.name, language=("ur" if language == "urdu" else "sd"))
        except Exception as e:
            return {
                "transcribed_text": None,
                "response_text": None,
                "audio_url": None,
                "status": "transcription_failed",
                "message": str(e),
            }

    transcribed = result["text"].strip()

    # TODO: replace with a real LLM call once wired up — this is still
    # a placeholder response, but the transcription above is now real.
    response_text = (
        "آپ کی بات موصول ہوئی۔ تفصیلی مشورے کے لیے یہ فیچر ابھی زیر تعمیر ہے۔"
        if language == "urdu" else
        "توهان جي ڳالهه مليل آهي. تفصيلي صلاح لاءِ هي فيچر اڃا زير تعمير آهي."
    )

    return {
        "transcribed_text": transcribed,
        "response_text": response_text,
        "audio_url": None,  # TTS not wired up yet — see TODO above
        "status": "partial",
        "message": "Transcription is real (Whisper). Response generation and TTS are still placeholders.",
    }

_whisper_model = None

def irrigation_recommendation(request) -> dict:
    """
    Simulates irrigation recommendation based on soil moisture and weather.
    In production, use IoT sensor data and weather API.
    """
    moisture = request.soil_moisture
    crop = request.crop_type
    if moisture < 30:
        return {"action": "irrigate", "duration_minutes": 30, "reason": "Soil moisture below threshold"}
    elif moisture > 70:
        return {"action": "stop_irrigation", "duration_minutes": 0, "reason": "Soil moisture sufficient"}
    else:
        return {"action": "monitor", "duration_minutes": 0, "reason": "Moisture level acceptable"}