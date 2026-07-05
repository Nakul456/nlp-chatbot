import os
import sys
import uvicorn

if __name__ == "__main__":
    # Add the project root to sys.path so 'backend' can be resolved properly
    project_root = os.path.dirname(os.path.abspath(__file__))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
        
    print("[Launcher] Starting Nova NLP Chatbot Server on http://127.0.0.1:8000")
    print("[Launcher] Press Ctrl+C to terminate.")
    
    # Run uvicorn server pointing to app instance inside backend/app.py
    uvicorn.run("backend.app:app", host="127.0.0.1", port=8000, reload=True)
