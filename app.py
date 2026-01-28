# from flask import Flask, request, jsonify
# from flask_cors import CORS
# from gradio_client import Client, handle_file
# import tempfile, os

# app = Flask(__name__)

# # ✅ Allow Netlify frontend
# CORS(app, supports_credentials=True)

# # ✅ Load Hugging Face model
# client = Client("Gitanjaliyadav29/accento-ml-model")


# @app.route("/api/predict", methods=["POST", "OPTIONS"])
# def predict_accent():
#     # ✅ Handle CORS preflight
#     if request.method == "OPTIONS":
#         return "", 200

#     print("📥 Files received:", request.files.keys())

#     if "audio" not in request.files:
#         return jsonify({"error": "No audio file uploaded"}), 400

#     audio = request.files["audio"]
#     ext = os.path.splitext(audio.filename or "")[1].lower()

#     if ext not in [".wav", ".mp3"]:
#         return jsonify({"error": "Invalid file type"}), 400

#     # ✅ SAFE temp file handling
#     with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
#         temp_path = tmp.name
#         audio.save(temp_path)

#     try:
#         result = client.predict(
#             audio_file=handle_file(temp_path),
#             api_name="/predict"
#         )
#         return jsonify({"prediction": result})

#     except Exception as e:
#         print("❌ Prediction error:", str(e))
#         return jsonify({"error": str(e)}), 500

#     finally:
#         if os.path.exists(temp_path):
#             os.remove(temp_path)


# @app.route("/", methods=["GET"])
# def index():
#     return jsonify({"message": "Accento Flask API is live!", "status": "OK"})


# if __name__ == "__main__":
#     app.run(host="0.0.0.0", port=5000)


from flask import Flask, request, jsonify
from flask_cors import CORS
from gradio_client import Client, handle_file
import tempfile
import os
import traceback

# ---------------------------
# App setup
# ---------------------------
app = Flask(__name__)

# Prevent large uploads from killing the container
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB

# Netlify-safe CORS
CORS(
    app,
    resources={r"/api/*": {"origins": "*"}},
    supports_credentials=False,
)

# ---------------------------
# Lazy-loaded Hugging Face client
# ---------------------------
_client = None

def get_client():
    global _client
    if _client is None:
        print("🔄 Loading HuggingFace Accento model...")
        _client = Client("Gitanjaliyadav29/accento-ml-model")
        print("✅ HuggingFace model loaded")
    return _client


# ---------------------------
# Health check
# ---------------------------
@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "message": "Accento Flask API is live!",
        "status": "OK"
    })


# ---------------------------
# Prediction endpoint
# ---------------------------
@app.route("/api/predict", methods=["POST"])
def predict_accent():
    print("📥 Incoming request")

    if "audio" not in request.files:
        return jsonify({"error": "No audio file uploaded"}), 400

    audio = request.files["audio"]
    filename = audio.filename or ""
    ext = os.path.splitext(filename)[1].lower()

    if ext not in [".wav", ".mp3"]:
        return jsonify({"error": "Only .wav or .mp3 files are allowed"}), 400

    temp_path = None

    try:
        # Save audio safely
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            temp_path = tmp.name
            audio.save(temp_path)

        print(f"📂 Saved temp audio: {temp_path}")

        # Predict using HF model
        result = get_client().predict(
            audio_file=handle_file(temp_path),
            api_name="/predict"
        )

        print("✅ Prediction successful")

        return jsonify({"prediction": result})

    except Exception as e:
        print("❌ Prediction failed")
        traceback.print_exc()
        return jsonify({
            "error": "Prediction failed",
            "details": str(e)
        }), 500

    finally:
        # Always clean temp files
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
            print("🧹 Temp file cleaned")


# ---------------------------
# Entry point (Render-safe)
# ---------------------------
if __name__ == "__main__":
    # DO NOT set port here — gunicorn handles it
    app.run()
