from cerebras.cloud.sdk import Cerebras
import os
from dotenv import load_dotenv

load_dotenv()
client = Cerebras(api_key=os.environ.get("CEREBRAS_API_KEY"))
models = client.models.list()
print(models)
