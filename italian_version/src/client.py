"""CLI client for the University Counselor API."""

import argparse
from typing import Any, Dict, Optional

import requests

DM_ENDPOINT = "http://127.0.0.1:8000"


class DMClient:
    def __init__(self, endpoint: Optional[str] = None):
        self.endpoint = (endpoint or DM_ENDPOINT).rstrip("/")

    def process(self, user_input: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        payload = {"user_input": user_input, "session_id": session_id or "default"}
        response = requests.post(f"{self.endpoint}/v1/chat/cnr_dm_ita", json=payload)
        if response.status_code == 200:
            return response.json()
        return {"response": "Error processing request", "error": response.text, "terminated": False}

    def get_welcome(self, session_id: str, timeout: int = 30) -> Dict[str, Any]:
        """
        Fetch the counselor's welcome message for a session.
        Creates the session on the server if it does not exist yet.
        """
        try:
            response = requests.get(f"{self.endpoint}/sessions/{session_id}/welcome", timeout=timeout)

        except requests.exceptions.RequestException as exc:
            return {"error": str(exc)}

        if response.status_code == 200:
            return response.json()
        return {"error": response.text}

    def get_state(self, session_id: str) -> Dict[str, Any]:
        response = requests.get(f"{self.endpoint}/state/{session_id}")
        if response.status_code == 200:
            return response.json()
        return {"error": response.text}

    def reset(self, session_id: str) -> bool:
        response = requests.post(f"{self.endpoint}/reset/{session_id}")
        return response.status_code == 200

    def end_session(self, session_id: str) -> Dict[str, Any]:
        response = requests.post(f"{self.endpoint}/end/{session_id}")
        if response.status_code == 200:
            return response.json()
        return {"error": response.text}

    def health(self) -> Dict[str, Any]:
        response = requests.get(f"{self.endpoint}/health")
        return response.json() if response.status_code == 200 else {"error": response.text}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CLI client for the University Counselor API")
    parser.add_argument("--url", default=DM_ENDPOINT, help="Base URL of the API server")
    parser.add_argument("--session-id", default="test_session", help="Session identifier")
    args = parser.parse_args()

    client = DMClient(endpoint=args.url)

    print(f"Endpoint: {client.endpoint}")

    health = client.health()
    if "error" in health:
        print(f"\n[ERROR] Cannot reach {client.endpoint}")
        print(f"        {health['error']}")
        print("Is the server running?")
        print("    docker compose ps")
        print(f"    curl {client.endpoint}/health")
        raise SystemExit(1)
    print(f"Health  : {health}")
    print("-" * 60)

    # ── Welcome message ────────────────────────────────────────────
    welcome = client.get_welcome(args.session_id)
    if "error" in welcome:
        print(f"[WARN] Could not fetch welcome message: {welcome['error']}")
    else:
        text = (welcome.get("welcome_message") or "").strip()
        if text:
            print("Counselor :", text)
            print("-" * 40)

    exit_commands = {"exit", "quit", "q", "ciao", "arrivederci", "addio", "bye"}

    while True:
        try:
            user_input = input("User: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_input:
            continue
        if user_input.lower() in exit_commands:
            break

        response = client.process(user_input=user_input, session_id=args.session_id)
        print(f"Counselor : {response.get('response', '')}")
        print(f"Entities  : {response.get('entities', {})}")
        print(f"Turn count: {response.get('turn_count', 0)}")
        print(f"Terminated: {response.get('terminated', False)}")
        print("-" * 40)

    print()
    print("Ending session...")
    print(client.end_session(args.session_id))
