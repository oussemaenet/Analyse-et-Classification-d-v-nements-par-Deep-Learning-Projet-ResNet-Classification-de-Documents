"""Streamlit web UI for the document classification service.

Lets a user upload a scanned document, forwards the bytes to the FastAPI
inference endpoint, and displays the predicted document type.
"""

import os

import requests
import streamlit as st

API_URL = os.getenv("SERVING_API_URL", "http://serving-api:8080/predict")

DOCUMENT_TYPES = {
    "0": "letter",
    "1": "form",
    "2": "email",
    "3": "handwritten",
    "4": "advertisement",
    "5": "scientific report",
    "6": "scientific publication",
    "7": "specification",
    "8": "file folder",
    "9": "news article",
    "10": "budget",
    "11": "invoice",
    "12": "presentation",
    "13": "questionnaire",
    "14": "resume",
    "15": "memo",
}


def get_prediction(image_bytes: bytes) -> list[str]:
    """Send the uploaded image to the serving API and return its prediction.

    Args:
        image_bytes: Raw bytes of the uploaded document.

    Returns:
        A list containing the predicted class index as a string, or an empty
        list if the API did not return a prediction.
    """
    response = requests.post(API_URL, files={"file": ("test.png", image_bytes)}).json()
    return response.get("prediction", [])


def display_prediction(prediction: list[str]) -> None:
    """Render the human-readable label for a raw API prediction."""
    if not prediction:
        st.write("No prediction available.")
        return
    label = DOCUMENT_TYPES.get(prediction[0], "unknown")
    st.write(f"This document seems to be a {label}.")


def main() -> None:
    """Entry point — renders the upload form and triggers inference on click."""
    st.title("Document Type Detection App")
    st.markdown("Upload your document, the application will try to determine the type of document.")

    uploaded_file = st.file_uploader("Choose a file")
    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        if st.button("Predict"):
            display_prediction(get_prediction(image_bytes))


if __name__ == "__main__":
    main()
