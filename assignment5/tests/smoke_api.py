"""Check the running Docker API with a supported question and invalid requests."""
import argparse
import json
import re
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def request(base_url, path, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    http_request = Request(
        base_url + path, data=body, headers={"Content-Type": "application/json"}
    )
    try:
        response = urlopen(http_request, timeout=60)
    except HTTPError as error:
        response = error
    with response:
        return response.status, json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8002")
    url = parser.parse_args().url.rstrip("/")
    status, health = request(url, "/health")
    assert status == 200 and health == {
        "status": "ready",
        "model": "gpt2-nectar",
        "rl_adapter_loaded": True,
    }, (status, health)

    endpoint = "/generate_with_llm"
    status, schema = request(url, "/openapi.json")
    assert status == 200 and "post" in schema["paths"][endpoint], status

    payload = {
        "context": "Saturn is best known for its rings.",
        "question": "Which planet is best known for its rings?",
        "seed": 2026,
    }
    status, result = request(url, endpoint, payload)
    assert status == 200 and result["format_ok"], (status, result)
    assert re.fullmatch(r"The answer is (?:the planet )?Saturn(?: [^.!?\n]+)?\.", result["generated_text"]), result
    assert request(url, endpoint, payload) == (status, result)

    bad_payloads = [
        {"question": payload["question"]},
        {**payload, "question": " "},
        {**payload, "context": "token " * 950 + "many " * 35, "question": "more " * 100},
    ]
    for invalid in bad_payloads:
        invalid_status, error = request(url, endpoint, invalid)
        assert invalid_status == 422, (invalid_status, error)

    print(json.dumps({"health": health, "inference": result, "validation": "passed"}, indent=2))


if __name__ == "__main__":
    main()
