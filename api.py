from fastapi import FastAPI
import subprocess

app = FastAPI()

@app.get("/run")
def run_script():
    result = subprocess.run(["python", "tft.py"], capture_output=True, text=True)
    return {
        "status": "completed",
        "output": result.stdout
    }