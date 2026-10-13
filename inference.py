import io
import os
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DICTIONARY_PATH = BASE_DIR / "data" / "data_dictionary.csv"
CLASS_NAMES = {
	0: "Mild",
	1: "Moderate-to-Very-Severe",
}
TARGET_COLUMNS = {"severity_level", "aphasia_type", "fluency_type"}


def find_default_model():
	candidates = sorted(
		(BASE_DIR / "portable_workspace").rglob("TabPFNClassifier.joblib"),
		key=os.path.getmtime,
		reverse=True,
	)
	return str(candidates[0]) if candidates else ""


@st.cache_resource
def load_model(model_path):
	return joblib.load(model_path)


@st.cache_data
def load_dictionary(dictionary_path):
	return pd.read_csv(dictionary_path)


def read_csv_upload(uploaded_file):
	data = uploaded_file.getvalue()
	for encoding in ("cp1251", "utf-8-sig", "utf-8"):
		try:
			return pd.read_csv(io.BytesIO(data), sep=None, engine="python", encoding=encoding)
		except UnicodeDecodeError:
			continue
	raise ValueError("Could not decode the CSV. Use UTF-8 or CP1251 encoding.")


def harmonize_headers(frame, dictionary):
	header_to_canonical = {}
	for row in dictionary.itertuples(index=False):
		for header in (row.train_header, row.validation_header):
			if isinstance(header, str) and header:
				header_to_canonical[header] = row.canonical_name
	frame = frame.rename(columns={column: header_to_canonical.get(column, column) for column in frame.columns})
	return frame.rename(columns={"Gender": "sex"})


def drop_target_columns(frame):
	dropped_columns = [column for column in frame.columns if column in TARGET_COLUMNS]
	return frame.drop(columns=dropped_columns), dropped_columns


def predict_rows(model, frame):
	if not hasattr(model, "predict_proba"):
		raise ValueError("The selected joblib artifact does not expose predict_proba().")

	required_features = list(model.named_steps["preprocessor"].feature_names_in_)
	missing_features = [feature for feature in required_features if feature not in frame.columns]
	if missing_features:
		raise ValueError(f"Input CSV is missing required features: {', '.join(missing_features)}")

	probabilities = model.predict_proba(frame)
	classes = list(model.named_steps["model"].classes_)
	predictions = model.predict(frame)
	result = pd.DataFrame({"row_number": range(1, len(frame) + 1)})
	if "id" in frame.columns:
		result.insert(1, "id", frame["id"].to_numpy())
	result["predicted_class"] = [CLASS_NAMES.get(int(value), str(value)) for value in predictions]
	for class_index, class_value in enumerate(classes):
		class_name = CLASS_NAMES.get(int(class_value), str(class_value))
		column_name = f"probability_{class_name.lower().replace('-', '_').replace(' ', '_')}"
		result[column_name] = probabilities[:, class_index]
	return result


st.set_page_config(page_title="Aphasia Severity Inference", page_icon="MRI", layout="wide")
st.title("Aphasia Severity Inference")
st.caption("TabPFN binary classification: Mild vs Moderate-to-Very-Severe")

default_model = find_default_model()
model_path = st.text_input("Model path", value=default_model, help="Path to TabPFNClassifier.joblib")
model_upload = st.file_uploader("Or upload a trained joblib model", type=["joblib"])
csv_upload = st.file_uploader("Upload input CSV", type=["csv"])

if csv_upload is not None and (model_upload is not None or model_path):
	if st.button("Run inference", type="primary"):
		try:
			with st.spinner("Loading model and generating predictions..."):
				model_source = model_upload if model_upload is not None else model_path
				model = load_model(model_source) if model_upload is None else joblib.load(model_upload)
				dictionary = load_dictionary(str(DEFAULT_DICTIONARY_PATH))
				raw_frame = read_csv_upload(csv_upload)
				frame = harmonize_headers(raw_frame, dictionary)
				frame, dropped_columns = drop_target_columns(frame)
				results = predict_rows(model, frame)
			st.success(f"Generated predictions for {len(results):,} rows.")
			if dropped_columns:
				st.info(f"Dropped target columns before inference: {', '.join(dropped_columns)}")
			else:
				st.info("No target columns were present in the input CSV.")
			st.dataframe(results, use_container_width=True, hide_index=True)
			st.download_button(
				"Download predictions CSV",
				results.to_csv(index=False).encode("utf-8"),
				file_name="aphasia_predictions.csv",
				mime="text/csv",
			)
		except Exception as error:
			st.error(str(error))