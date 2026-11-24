import sys
from pathlib import Path

q5_directory = Path(__file__).resolve().parents[1] / "5_fix_mistakes"
if str(q5_directory) not in sys.path:
    sys.path.insert(0, str(q5_directory))

from digital_assistant import app
from q5_app import q5_chat, q5_download

app.add_api_route("/api/q5/chat", q5_chat, methods=["POST"])

app.add_api_route("/api/q5/download/{file_id}", q5_download, methods=["GET"])
