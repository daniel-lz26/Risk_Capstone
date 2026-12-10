# SentinX: Supply-Chain Disruption Early Warning

CPSC 491 capstone (CSUF). Estimates each country's risk of an economic disruption one year ahead, for **168 countries**,
from public economic, governance, debt and food data. Outputs a **fragility score (0-100)**, a
**disruption alert** and **SHAP drivers**, served by FastAPI and shown on a dashboard.

**How the numbers are calculated, results and limitations: [docs/METHODS.md](docs/METHODS.md)**

## Install and run

Tested on Windows 10 with Python 3.13. The processed data and trained model are included, so no data
downloads are needed. You need Python and an internet connection (the dashboard loads its chart library from the internet).

1. Download the zip, extract it, open the folder in your IDE (ex: VS Code or PyCharm), and open a terminal in that folder.
2. Create a virtual environment and install the libraries:
   ```
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt 
   ```
3. Start the application:
   ```
   .venv\Scripts\python -m uvicorn api.main:app (Windows)
   .venv/bin/python -m uvicorn api.main:app (MacOS)
   ```
4. Open http://localhost:8000/dashboard/ in a web browser. The API documentation is at http://localhost:8000/docs.
5. To stop the application, press Ctrl+C in the terminal.

On macOS or Linux, use `python3` to create the environment and replace `.venv\Scripts\python` with `.venv/bin/python`.

### Troubleshooting

| Problem | Solution |
|---|---|
| "Could not reach the SentinX API" | Check that the terminal running the application is still open |
| The map and charts are blank | Check the internet connection, then reload the page |
| Port 8000 is already in use | Add `--port 8001` to the start command and open http://localhost:8001/dashboard/ |
| The first simulation is slow | This is normal; later ones are fast |