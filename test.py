import base64
import os

from zai import ZaiClient
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

ZAI_API_KEY = os.environ.get("ZAI_API_KEY")

# Initialize client
client = ZaiClient(api_key=ZAI_API_KEY)

image_path = "/Users/trung/test-project/doc-layout-extraction/tests/images/processed/test_3_processed.png"

with open(image_path, "rb") as f:
    image_base64 = base64.b64encode(f.read()).decode("utf-8")

# Call layout parsing API
response = client.layout_parsing.create(
    model="glm-ocr",
    file=f"data:image/png;base64,{image_base64}"
)

# Output result
print(response)