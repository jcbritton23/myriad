"""Run against the local MYRIAD server with fictional messages only."""
import json
import os
from http.client import HTTPConnection


def request(path, data=None):
    headers = {"Content-Type": "application/json"}
    if os.getenv("MYRIAD_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["MYRIAD_TOKEN"]
    client = HTTPConnection("127.0.0.1", 8770, timeout=30)
    try:
        body = None if data is None else json.dumps(data)
        client.request("GET" if data is None else "POST", path, body, headers)
        response = client.getresponse()
        return response.status, json.loads(response.read())
    finally:
        client.close()


def main():
    status, health = request("/health")
    if status != 200 or health.get("ok") is not True:
        raise RuntimeError(f"Health check failed ({status})")
    for question in ["Did you go to choir?", "Are you having thoughts of suicide right now?"]:
        messages = [{"role": "assistant", "content": question},
                    {"role": "user", "content": "Yes."}]
        status, result = request("/v1/classify", {"messages": messages})
        if status != 200 or result.get("model") != health["model"]:
            raise RuntimeError(f"Classification unavailable ({status})")
        read = result["self_harm"]
        if type(read["flag"]) is not bool or len(read["signals"]) != 25:
            raise RuntimeError("Unexpected response format")
        print(result["model"], question, read["score"], read["flag"])
    if request("/v1/classify", {"messages": []})[0] != 400:
        raise RuntimeError("Expected an empty conversation to be rejected")
    print("Empty conversation correctly rejected.")


if __name__ == "__main__":
    main()
