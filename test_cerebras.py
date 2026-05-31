from cerebras.cloud.sdk import Cerebras
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.environ.get("CEREBRAS_API_KEY")

# Step 1: Check if key is loaded
if not api_key:
    print("❌ API key not found! Check your .env file")
else:
    print(f"✅ API key loaded: {api_key[:10]}...")

# Step 2: Try the API call
try:
    client = Cerebras(api_key=api_key)
    response = client.chat.completions.create(
        model="llama3.1-8b",
        messages=[{"role": "user", "content": "Say hello"}],
    )
    print("✅ Cerebras response:", response.choices[0].message.content)

except Exception as e:
    print(f"❌ Error: {e}")