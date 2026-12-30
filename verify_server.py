"""Start the local Streamlit server briefly and check its health endpoint."""
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="2")
process = subprocess.Popen(
    [sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless=true",
     "--server.address=127.0.0.1", "--server.port=18501"],
    env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)
try:
    for _ in range(60):
        if process.poll() is not None:
            raise RuntimeError("Streamlit exited before becoming healthy")
        try:
            with urllib.request.urlopen("http://127.0.0.1:18501/_stcore/health", timeout=2) as response:
                if response.status == 200:
                    print("Streamlit server is healthy.")
                    break
        except (OSError, urllib.error.URLError):
            time.sleep(1)
    else:
        raise RuntimeError("Streamlit health check timed out")
finally:
    process.terminate()
    process.wait(timeout=15)
