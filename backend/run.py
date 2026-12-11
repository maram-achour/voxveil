"""Lance le serveur local : python run.py  (http://127.0.0.1:8000/docs pour la documentation)."""

import uvicorn

from voxveil.api.app import create_app

app = create_app()

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
