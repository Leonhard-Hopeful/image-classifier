import streamlit as st
from transformers import pipeline
from PIL import Image
import io
import requests

# --- Configuration ---
# You can change the model here.
# For a more "African-context" friendly model, you might need to fine-tune one
# on relevant datasets, but for a general-purpose start, a robust model like ViT is good.
MODEL_NAME = "google/vit-base-patch16-224"

# --- Helper Functions ---
@st.cache_resource
def load_classifier():
    """Loads the pre-trained image classification pipeline."""
    # We use `return_all_scores=True` to get probabilities for all classes
    # and not just the top one, which is useful for displaying choices.
    classifier = pipeline("image-classification", model=MODEL_NAME, device=0 if st.session_state.get("cuda_available", False) else -1)
    return classifier

# --- Streamlit App ---
st.set_page_config(page_title="African Image Classifier", page_icon="🌍")

st.title("🌍Image Classifier")
st.write("Upload an image and let our AI classify it for you!")
st.write("Powered by a pre-trained model from Hugging Face.")

# Check for CUDA availability once and store in session state
if "cuda_available" not in st.session_state:
    try:
        import torch
        st.session_state.cuda_available = torch.cuda.is_available()
    except Exception:
        st.session_state.cuda_available = False

if st.session_state.cuda_available:
    st.info("⚡️ Using GPU for faster inference!")
else:
    st.info("🐢 Using CPU for inference. Consider a GPU for larger images or faster results.")

classifier = load_classifier()

# --- Image Upload Section ---
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)
    st.write("")
    st.write("Classifying...")

    # Perform classification
    # The pipeline expects a PIL Image object
    predictions = classifier(image)

    st.subheader("Classification Results:")
    # Display top 5 predictions for clarity
    for i, prediction in enumerate(predictions[:5]):
        label = prediction['label'].replace('_', ' ').title() # Make labels more readable
        score = f"{prediction['score'] * 100:.2f}%"
        st.write(f"**{i+1}. {label}**: {score}")

    st.success("Classification complete!")

st.markdown("---")
st.markdown("### How it works:")
st.markdown("""
This app uses a pre-trained **Vision Transformer (ViT)** model from Hugging Face.
The model has learned to recognize a wide variety of objects and scenes from a massive dataset.
When you upload an image, the model analyzes its visual features and predicts what it thinks is in the picture.

**Note on 'African Context':** While this model is general-purpose, for truly specific African context classifications (e.g., differentiating between specific regional flora/fauna, traditional attire, or unique landmarks),
the model would ideally need to be fine-tuned on a dataset rich with such images. This app serves as a powerful starting point!
""")

st.markdown("---")
st.markdown("Made with ❤️ for the African tech community.")