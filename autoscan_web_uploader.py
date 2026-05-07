from flask import (
    Flask, request, render_template, send_from_directory,
    Response, stream_with_context, redirect, url_for
)
from werkzeug.utils import secure_filename
import os
import shutil
import time

from autoscan_pipeline import run_autoscan_pipeline

# App & folders
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.abspath('uploads')
app.config['PROCESSED_FOLDER'] = os.path.abspath('processed')
ALLOWED_EXTS = {'.jpg', '.jpeg', '.png'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['PROCESSED_FOLDER'], exist_ok=True)

# Shared progress state for SSE
progress_data = {"step": "Idle", "percent": 0}


# Helpers
def allowed_file(filename: str) -> bool:
    _, ext = os.path.splitext(filename.lower())
    return ext in ALLOWED_EXTS


def list_processed():
    files = [
        f for f in os.listdir(app.config['PROCESSED_FOLDER'])
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ]
    files.sort()
    return files


# Routes
@app.route("/")
def index():
    # Send users straight to the uploader
    return redirect(url_for("upload"))


@app.route("/upload", methods=["GET", "POST"])
def upload():
    global progress_data

    if request.method == "POST":
        input_path = app.config['UPLOAD_FOLDER']
        output_path = app.config['PROCESSED_FOLDER']

        # reset progress for this run
        progress_data = {"step": "Starting", "percent": 0}

        # clear previous files
        shutil.rmtree(input_path, ignore_errors=True)
        shutil.rmtree(output_path, ignore_errors=True)
        os.makedirs(input_path, exist_ok=True)
        os.makedirs(output_path, exist_ok=True)

        # save uploads
        files = request.files.getlist("images")
        saved_any = False
        for file in files:
            if not file or not file.filename:
                continue
            if not allowed_file(file.filename):
                continue
            filename = secure_filename(file.filename)
            file.save(os.path.join(input_path, filename))
            saved_any = True

        if not saved_any:
            # nothing uploaded; just re-render page
            return render_template("upload.html", images=list_processed(), logs=["No valid images uploaded."])

        # run pipeline (updates progress_data internally)
        logs = run_autoscan_pipeline(input_path, output_path, progress_data)

        return render_template("upload.html", images=list_processed(), logs=logs)

    # GET: show any existing results
    return render_template("upload.html", images=list_processed(), logs=None)


# Thumb/Download endpoint used by the template
@app.route("/results/<path:filename>")
def results_file(filename):
    return send_from_directory(app.config['PROCESSED_FOLDER'], filename)


# (Optional) keep a legacy alias if you previously referenced /processed/<filename>
@app.route("/processed/<path:filename>")
def processed_legacy(filename):
    return send_from_directory(app.config['PROCESSED_FOLDER'], filename)


# Server-Sent Events for progress bar
@app.route("/progress_stream")
def progress_stream():
    def event_stream():
        # poll the shared dict and push updates periodically
        last_payload = None
        while True:
            payload = f"{progress_data.get('step','')}" \
                      f"|{progress_data.get('percent',0)}"
            if payload != last_payload:
                yield f"data: {payload}\n\n"
                last_payload = payload
            if progress_data.get("percent", 0) >= 100:
                # send a final tick and end stream
                yield f"data: Done|100\n\n"
                break
            time.sleep(0.5)

    return Response(stream_with_context(event_stream()),
                    mimetype="text/event-stream")

# Main
if __name__ == "__main__":
    app.run(debug=True)
