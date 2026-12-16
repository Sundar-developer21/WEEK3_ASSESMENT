
import httpx

BASE_URL = "http://127.0.0.1:8000"


def test_health():
    response = httpx.get(f"{BASE_URL}/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    print("PASS: Health check")


def test_valid_prediction():
    response = httpx.post(
        f"{BASE_URL}/predict",
        json={"text": "I cannot access my account"}
    )

    assert response.status_code == 200

    result = response.json()
    assert "predicted_label" in result
    assert "confidence" in result

    print("PASS: Valid prediction")
    print("Prediction:", result)


def test_empty_text():
    response = httpx.post(
        f"{BASE_URL}/predict",
        json={"text": ""}
    )

    assert response.status_code == 422
    print("PASS: Empty text validation (422)")


def test_whitespace_text():
    response = httpx.post(
        f"{BASE_URL}/predict",
        json={"text": "     "},
        timeout=120.0
    )

    assert response.status_code == 422

if __name__ == "__main__":
    test_health()
    test_valid_prediction()
    test_empty_text()
    test_whitespace_text()

    print("\nALL API TESTS PASSED")
