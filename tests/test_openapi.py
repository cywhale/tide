"""The published OpenAPI document: APIverse and Swagger UI depend on its
contract, and what it documents must match what the API does. The wording is
free, except where a value or a rule is checked against the behavior.
"""
import json
import re
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

import tide_app

# name: (required, default, example); None = absent.
PARAMS = {
    "/api/tide": {
        "lon0": (True, None, -157.86453), "lat0": (True, None, 21.303333),
        "lon1": (False, None, None), "lat1": (False, None, None),
        "start": (False, None, "2023-07-25T00:00:00"), "end": (False, None, "2023-07-26T00:00:00"),
        "sample": (False, None, None), "mode": (False, None, "truncate"), "tol": (False, None, None),
        "append": (False, None, "z"), "constituent": (False, None, None)},
    "/api/tide/const": {
        "lon": (False, None, "-157.86453,-70.9137"), "lat": (False, None, "21.303333,41.6212"),
        "mode": (False, None, "row"), "tol": (False, None, None), "append": (False, None, "z,u,v"),
        "constituent": (False, None, "m2,k1"), "complex": (False, None, "amp,ph"),
        "jsonsrc": (False, None, None)},
    "/api/tide/forecast": {
        "lon": (True, None, 123.442), "lat": (True, None, 25.086),
        "date": (False, None, "2025-01-11"), "tz": (False, "+00:00", "+08:00")},
}
OPERATION_IDS = {"/api/tide": "get_tide_api_tide_get",
                 "/api/tide/const": "get_tide_const_api_tide_const_get",
                 "/api/tide/forecast": "tide_forecast_api_tide_forecast_get"}


@pytest.fixture(scope="module")
def client():
    # Without the lifespan: no store is opened, so only replies that need none.
    return TestClient(tide_app.app)


@pytest.fixture(scope="module")
def schema(client):
    return client.get("/api/swagger/tide/openapi.json").json()


def test_the_contract_is_stable(schema):
    assert schema["info"]["version"] == "1.1.0"
    assert schema["servers"] == [{"url": "https://eco.odb.ntu.edu.tw"}]
    assert {path: item["get"]["operationId"] for path, item in schema["paths"].items()} == OPERATION_IDS
    for path, expected in PARAMS.items():
        operation = schema["paths"][path]["get"]
        assert set(operation["responses"]) == {"200", "400", "422"}
        found = {p["name"]: (p["required"], p["schema"].get("default"), p["schema"].get("example"))
                 for p in operation["parameters"]}
        assert found == expected
        # Swagger UI prefills from schema.example; the others gave dropdowns that did not work.
        assert not any(key in where for p in operation["parameters"]
                       for key, where in (("example", p), ("examples", p), ("examples", p["schema"])))


@pytest.mark.parametrize("path, params", [
    ("/api/tide", {"lon0": 361, "lat0": 0}),
    ("/api/tide/const", {"jsonsrc": "https://example.org/points.json"}),
    ("/api/tide/forecast", {"lon": 361, "lat": 0}),
])
def test_the_documented_400_example_is_the_real_reply(client, schema, path, params):
    documented = schema["paths"][path]["get"]["responses"]["400"]
    reply = client.get(path, params=params)
    assert reply.status_code == 400
    assert reply.json() == documented["content"]["application/json"]["example"]


def test_const_documents_both_error_shapes(client, schema):
    text = schema["paths"]["/api/tide/const"]["get"]["responses"]["400"]["description"]
    for params in ({"lon": "1,2", "lat": "1"}, {"lon": "361", "lat": "0"}):
        (key,) = client.get("/api/tide/const", params=params).json()
        assert f'"{key}"' in text


def test_the_inline_json_example_is_valid(schema):
    operation = schema["paths"]["/api/tide/const"]["get"]
    (example,) = re.findall(r'`(\{"longitude".*?\})`', operation["description"])
    lon, lat = tide_app.parse_jsonsrc(example)
    assert len(lon) == len(lat) == len(json.loads(example)["longitude"])
    for limit in (tide_app.JSONSRC_MAX_POINTS, tide_app.JSONSRC_MAX_BYTES):
        assert str(limit) in operation["description"]


@pytest.mark.parametrize("path", PARAMS)
def test_example_urls_use_known_parameters_and_are_encoded(schema, path):
    urls = re.findall(r"`(/api/tide[^`]*\?[^`]*)`", schema["paths"][path]["get"]["description"])
    assert urls
    for url in urls:
        parts = urlsplit(url)
        assert parts.path == path and "+" not in parts.query     # a bare + is a space
        query = parse_qs(parts.query, strict_parsing=True)
        assert set(query) <= set(PARAMS[path])
        assert query.get("tz", ["+08:00"]) == ["+08:00"]
