import os
import json
from dotenv import load_dotenv
from urllib.request import Request, urlopen


load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
url = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"gemini-1.5-flash:generateContent?key={api_key}"
)
payload = {
    "contents": [
        {
            "parts": [
                {
                    "text": "Explain the concept of a knowledge graph in simple terms.",
                }
            ]
        }
    ]
}
request = Request(
    url,
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)

with urlopen(request, timeout=60) as response:
    data = json.loads(response.read().decode("utf-8"))

print(data["candidates"][0]["content"]["parts"][0]["text"])
